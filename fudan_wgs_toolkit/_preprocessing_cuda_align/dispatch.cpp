// Bulk mode accumulates independent chain candidates and reuses worker threads.
// The coroutine mode parks the current read at each extension until requests
// from this lane can be launched together. No read is re-seeded, replayed or
// resumed on a different OS thread. Pairing and all final output stay in BWA.
#include "extend.hpp"
#include "seed.hpp"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <string>
#include <mutex>
#include <memory>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>
#include <ucontext.h>

extern "C" int ksw_extend2(int,const uint8_t*,int,const uint8_t*,int,
                          const int8_t*,int,int,int,int,int,int,int,int,
                          int*,int*,int*,int*,int*);

extern "C" void kt_for(int,void(*)(void*,int,int),void*,int);
namespace {
using namespace fw_align;
using Task = void (*)(void*,int,int);
struct Work {
    Task task;
    void* data;
    int count, minimum;
    std::atomic<int> next{0};
};
struct alignas(64) Stats {uint64_t gpu=0,unsupported=0,tail=0,launch=0,native=0,dependent=0,candidates=0; Arena* arena=nullptr; int capacity=0;};
struct Saved {
    ucontext_t ctx;
    bool complete=false;
};
struct Lane {
    Work* work;
    int tid;
    Stats& stats;
    ucontext_t dispatch;
    Saved* active=nullptr;
    Arena& arena;
    int pending=0;
    size_t bases=0;
    bool draining=false;
};
thread_local Lane* current=nullptr;
thread_local Stats* native_lane=nullptr;
thread_local bool cpu_finalize=false;
std::atomic<uint64_t> native_count{0};

void ensure(bool value,const char* message) {
    if(!value) {
        fprintf(stderr,"[native CUDA BWA] %s\n",message);
        std::abort();
    }
}

extern "C" void fw_drain_plans();
struct Bulk {
    Arena *arena=nullptr;
    int limit=0, count=0, selected=-1;
    size_t bytes=0;
    void clear(){count=0;selected=-1;bytes=0;}
};
thread_local Bulk bulk, prior;
extern "C" int fw_bulk_enabled(){return bulk.arena!=nullptr;}
extern "C" int fw_bulk_limit(){return bulk.limit;}
extern "C" void fw_slot(int index){bulk.selected=index;}
extern "C" void fw_batch_reset(){bulk.clear();}
// Wait for the older bank, then publish the new one before BWA consumes
// the old results. The other bank is never touched by the CPU during DMA.
extern "C" void fw_batch_rotate(){
    if(prior.count)fw_align::wait(*prior.arena);
    if(bulk.count) {
        enqueue(*bulk.arena,bulk.count,bulk.bytes);
        ++native_lane->launch;
        native_lane->candidates+=bulk.count;
    }
    std::swap(bulk,prior);
}
struct BatchStorage {
    std::vector<Arena> arenas;
    int depth=0;
    std::string device;
    size_t bytes=0;
    void clear(){for(auto& a:arenas)release(a);arenas.clear();bytes=0;}
    ~BatchStorage(){clear();}
    void prepare(const char* uuid, int n, int limit){
        if(!arenas.empty() && n==int(arenas.size()) && depth==limit && device==uuid)return;
        clear();device=uuid; depth=limit;
        arenas.resize(n);
        for(auto& a:arenas){a=allocate(uuid,depth,true);bytes+=a.capacity_bytes;}
    }
};

// The original -K chunk is still the unit of insert-size estimation and
// finalization. Reuse CPU workers across both phases and successive chunks
// instead of starting and destroying two full teams for every chunk.
class CpuTeam {
    const int width;
    std::vector<std::thread> team;
    std::mutex gate;
    std::condition_variable start, done;
    bool stopping=false;
    uint64_t generation=0;
    int remaining=0;
    Task task=nullptr;
    void* data=nullptr;
    int count=0;
    Stats* stats=nullptr;
    const int* order=nullptr;
    alignas(64) std::atomic<int64_t> next{0};
    void loop(int tid) {
        uint64_t seen=0;
        std::unique_lock<std::mutex> lock(gate);
        for(;;) {
            start.wait(lock,[&]{return stopping || generation!=seen;});
            if(stopping)return;
            seen=generation;
            lock.unlock();
            native_lane=stats ? stats+tid : nullptr;
            Arena other{};
            if(native_lane && native_lane->arena) {
                other=alternate(*native_lane->arena);
                bulk=Bulk{native_lane->arena,native_lane->capacity};
                prior=Bulk{&other,native_lane->capacity};
            }
            for(;;) {
                const int64_t i=next.fetch_add(1,std::memory_order_relaxed);
                if(i>=count)break;
                task(data,order?order[i]:int(i),tid);
            }
            if(bulk.arena) {
                fw_drain_plans();
                ensure(!bulk.count && !prior.count,"Incomplete BWA extension pipeline");
                bulk.arena=nullptr;
                prior.arena=nullptr;
            }
            native_lane=nullptr;
            lock.lock();
            if(--remaining==0)done.notify_one();
        }
    }
public:
    explicit CpuTeam(int workers):width(workers) {
        team.reserve(width);
        for(int i=0;i<width;++i)team.emplace_back(&CpuTeam::loop,this,i);
    }
    ~CpuTeam() {
        {
            std::lock_guard<std::mutex> lock(gate);
            stopping=true;
        }
        start.notify_all();
        for(auto& t:team)t.join();
    }
    int size() const {return width;}
    void run(Task fn,void* context,int tasks,Stats* counters,const int* permutation) {
        std::unique_lock<std::mutex> lock(gate);
        ensure(!remaining,"Concurrent BWA worker phases are unsupported");
        task=fn;data=context;count=tasks;stats=counters;order=permutation;
        next.store(0,std::memory_order_relaxed);
        remaining=width;
        ++generation;
        start.notify_all();
        done.wait(lock,[&]{return !remaining;});
    }
};

void cpu_for(int workers,Task fn,void* context,int count,Stats* stats,const int* order) {
    static std::mutex entry;
    static std::unique_ptr<CpuTeam> pool;
    std::lock_guard<std::mutex> lock(entry);
    if(!pool || pool->size()!=workers) {
        pool.reset();
        pool.reset(new CpuTeam(workers));
    }
    pool->run(fn,context,count,stats,order);
}

void worker() {
    Lane& lane=*current;
    Work& pool=*lane.work;
    for(;;) {
        int index=pool.next.fetch_add(1,std::memory_order_relaxed);
        if(index>=pool.count)break;
        pool.task(pool.data,index,lane.tid);
    }
    lane.active->complete=true;
}

// Reuse pinned host storage, device workspaces and guarded stacks through
// successive -K input chunks. A single pipeline stage produces worker1 calls.
// Keep the lock as a guard against accidental concurrent external entry.
struct Cached {
    std::vector<Arena> gpu;
    int capacity=0;
    uint8_t* stack=nullptr;
    size_t workspace=0, bytes=0;
    const size_t page=static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const size_t size=((128*1024+page-1)/page)*page;
    const std::string device;
    Cached(const char* uuid,int workers,int depth):device(uuid) {
        reserve(uuid,workers,depth);
    }
    ~Cached(){clear();}
    void clear() {
        for(auto& b:gpu)release(b);
        gpu.clear();
        if(stack) ensure(!munmap(stack,bytes),"Cannot free extension stacks");
        stack=nullptr;
        workspace=bytes=0;
    }
    void reserve(const char* uuid,int workers,int depth) {
        ensure(device==uuid,"Alignment device changed during execution");
        if(capacity>=depth && gpu.size()>=size_t(workers))return;
        clear();
        capacity=depth;
        bytes=(size+page)*depth*workers;
        stack=static_cast<uint8_t*>(mmap(nullptr,bytes,PROT_NONE,
                                        MAP_PRIVATE|MAP_ANONYMOUS|MAP_STACK,-1,0));
        ensure(stack!=MAP_FAILED,"Cannot reserve extension stacks");
        for(size_t base=0;base<bytes;base+=size+page)
            ensure(!mprotect(stack+base+page,size,PROT_READ|PROT_WRITE),"Cannot install stack guard");
        gpu.resize(workers);
        for(auto& b:gpu) {
            b=allocate(uuid,depth);
            workspace+=b.capacity_bytes;
        }
    }
};

void process(Work* pool,int tid,Stats* stats,Cached* cache,int depth) {
    Lane lane{pool,tid,*stats,{},nullptr,cache->gpu[tid]};
    current=&lane;
    const size_t size=cache->size, page=cache->page;
    auto mem=cache->stack+tid*cache->capacity*(size+page);
    std::vector<Saved> tasks(depth);
    int used=0;
    for(int k=0;k<depth && pool->next.load(std::memory_order_relaxed)<pool->count;++k) {
        auto base=mem+k*(size+page);
        auto& s=tasks[k];
        ensure(!getcontext(&s.ctx),"getcontext failed");
        s.ctx.uc_link=&lane.dispatch;
        s.ctx.uc_stack.ss_sp=base+page;
        s.ctx.uc_stack.ss_size=size;
        s.ctx.uc_stack.ss_flags=0;
        makecontext(&s.ctx,worker,0);
        lane.active=&s;
        ++used;
        ensure(!swapcontext(&lane.dispatch,&s.ctx),"Failed to start alignment");
    }
    while(lane.pending) {
        // A worker has no new reads left once any coroutine retires. During
        // this drain the batch can only shrink. Do not repeatedly dispatch a
        // handful of dependent extensions from the last repetitive reads.
        lane.draining=lane.pending<pool->minimum && lane.stats.launch!=0;
        if(!lane.draining) {
            evaluate(lane.arena,lane.pending,lane.bases);
            lane.stats.gpu+=lane.pending;
            ++lane.stats.launch;
        }
        lane.pending=0;lane.bases=0;
        for(int k=0;k<used;++k) {
            auto& s=tasks[k];
            if(!s.complete) {
                lane.active=&s;
                ensure(!swapcontext(&lane.dispatch,&s.ctx),"Failed to resume alignment");
            }
        }
    }
    current=nullptr;
}

bool supported(int q,int t,int alphabet, int od,int ed,int oi,int ei,
               int width,int bonus,int drop,int seed) {
    return q>0 && q<=MaxQ && t>=0 && t<=MaxT && alphabet==5 &&
        od>=0 && od<65536 && ed>0 && ed<65536 && oi>=0 && oi<65536 &&
        ei>0 && ei<65536 && width>=0 && width<65536 &&
        bonus>=0 && bonus<65536 && drop>=0 && seed>0 && seed<(1<<20);
}
}

extern "C" void fw_plan_pair(int n,const uint8_t *q,int m,const uint8_t *t,
                             int qb,int tb,int len,const int8_t *matrix,
                             int od,int ed,int oi,int ei,int width,int clip5,int clip3,
                             int drop,int* left,int* right) {
    ensure(qb>=0 && qb+len<=n && tb>=0 && tb+len<=m,"Invalid chain span");
    // Precompute only the first attempt for the top seed. The right side starts
    // from the left's best score, so one warp handles the two in order.
    int start=matrix[0]*len;
    auto plan=[&](int nq,int nt,const uint8_t* query,const uint8_t* target,int bonus,bool reverse)->int{
        if (!supported(nq,nt,5,od,ed,oi,ei,width,bonus,drop,start))return -1;
        int k=bulk.count++;
        ensure(k<bulk.limit,"BWA bulk queue overflow");
        auto& arena=*bulk.arena;
        Extension& x=arena.requests[k];
        x=Extension{nq,nt,int(bulk.bytes),od,ed,oi,ei,width,bonus,drop,
                    (!reverse && *left>=0)?-1:start,{}};
        memcpy(x.matrix,matrix,sizeof(x.matrix));
        auto dst=arena.seq+bulk.bytes;
        if(reverse) {
            std::reverse_copy(query,query+nq,dst);
            std::reverse_copy(target,target+nt,dst+nq);
        }else{
            memcpy(dst,query,nq);
            if(nt)memcpy(dst+nq,target,nt);
        }
        bulk.bytes+=nq+nt;
        return k;
    };
    if(qb)*left=plan(qb,tb,q,t,clip5,true);
    if(qb+len<n && (!qb || *left>=0))
        *right=plan(n-qb-len,m-tb-len,q+qb+len,t+tb+len,clip3,false);
}

// Installed only in the BWA-MEM extension translation unit. Standalone callers
// and events outside the bounded 5-letter, short-read contract keep the original.
extern "C" int fudan_extend(int n,const uint8_t* q,int m,const uint8_t* t,int letters,
                            const int8_t* matrix,int od,int ed,int oi,int ei,int width,
                            int bonus,int drop,int seed,int* qend,int* tend,int* gend,
                            int* gscore,int* off) {
    using namespace fw_align;
    auto original=[&]() -> int {
        return ksw_extend2(n,q,m,t,letters,matrix,od,ed,oi,ei,width,bonus,drop,
                           seed,qend,tend,gend,gscore,off);
    };
if(bulk.arena) {
        const int k=bulk.selected;
        bulk.selected=-1;
        if(k>=0) {
            ensure(k<bulk.count,"Extension result outside of the current batch");
            const auto& a=*bulk.arena;
            const auto& x=a.requests[k];
            const int h=x.seed<0?a.responses[k-1].score:x.seed;
            // Validate even the initial score. A wider left retry may have
            // changed it, which makes the prefetched right result unusable.
            if(h==seed && n==x.qlen && m==x.tlen && letters==5 &&
               width==x.width && od==x.del_open && oi==x.ins_open &&
               ed==x.del_cost && ei==x.ins_cost && bonus==x.bonus && drop==x.drop &&
               !memcmp(x.matrix,matrix,25) && !memcmp(a.seq+x.bytes_at,q,n) &&
               (!m || !memcmp(a.seq+x.bytes_at+n,t,m))) {
                const auto& hit=a.responses[k];
                if(qend)*qend=hit.query;
                if(tend)*tend=hit.target;
                if(gend)*gend=hit.global_target;
                if(gscore)*gscore=hit.global_score;
                if(off)*off=hit.max_offset;
                ++native_lane->gpu;
                return hit.score;
            }
        }
        ++native_lane->dependent;
        return original();
    }

    if(!current) {
        if(native_lane)++native_lane->native;
        else native_count.fetch_add(1,std::memory_order_relaxed);
        return original();
    }
    auto& lane=*current;
    if(!supported(n,m,letters,od,ed,oi,ei,width,bonus,drop,seed)) {
        ++lane.stats.unsupported;
        return original();
    }
    if(lane.draining) {
        ++lane.stats.tail;
        return original();
    }
    const int k=lane.pending++;
    Extension& x=lane.arena.requests[k];
    x=Extension{n,m,static_cast<int>(lane.bases),od,ed,oi,ei,width,bonus,drop,seed,{}};
    memcpy(x.matrix,matrix,sizeof(x.matrix));
    auto dest=lane.arena.seq+lane.bases;
    for(int i=0;i<n;++i)ensure(q[i]<5,"Invalid query symbol");
    for(int i=0;i<m;++i)ensure(t[i]<5,"Invalid target symbol");
    memcpy(dest,q,n);
    if(m)memcpy(dest+n,t,m);
    lane.bases+=n+m;
    ensure(!swapcontext(&lane.active->ctx,&lane.dispatch),"Failed to park extension");
    if(lane.draining) {
        ++lane.stats.tail;
        return original();
    }
    const Result& r=lane.arena.responses[k];
    if(qend)*qend=r.query;
    if(tend)*tend=r.target;
    if(gend)*gend=r.global_target;
    if(gscore)*gscore=r.global_score;
    if(off)*off=r.max_offset;
    return r.score;
}

extern "C" void fudan_cuda_for(int workers,Task task,void* data,int count) {
    using namespace fw_align;
    ensure(workers>0 && workers<=256 && count>=0,"Unsupported thread count or workload");
    if(!count)return;
    const char* uuid=getenv("FUDAN_ALIGN_GPU_UUID");
    const char* path=getenv("FUDAN_ALIGN_AUDIT");
    ensure(uuid && path && *path,"Set FUDAN_ALIGN_GPU_UUID and FUDAN_ALIGN_AUDIT");
    const char* flag=getenv("FUDAN_ALIGN_BULK");
    const bool batched=flag && !strcmp(flag,"1");
    int minimum=batched?0:32;
    if(const char* value=getenv("FUDAN_ALIGN_MIN_BATCH")) {
        char* end=nullptr;
        const long x=strtol(value,&end,10);
        ensure(*value && end && !*end && x>=0 && x<=Capacity,"Invalid FUDAN_ALIGN_MIN_BATCH");
        minimum=static_cast<int>(x);
    }
    Work pool{task,data,count,minimum};
    workers=std::min(workers,count);
    ensure(!batched || !minimum,"Bulk mode does not support coroutine tail cutoffs");
    const int depth=batched?std::min(BulkMax,131072/workers):std::max(1,std::min({Capacity,8192/workers,std::max(256,count/workers/4),(count+workers-1)/workers}));
    std::vector<Stats> stats(workers);
    pool.minimum=std::min(pool.minimum,depth);
    static std::mutex entry;
    std::lock_guard<std::mutex> lock(entry);
    static size_t reserved=0;
    const size_t capacity=size_t(workers)*depth*(sizeof(Result)+sizeof(Extension)+MaxQ+MaxT);
    reserved=std::max(reserved,capacity);
    auto seeds=prepare_seeds(uuid,reserved);
    const auto began=std::chrono::steady_clock::now();
    size_t workspace=seeds.bytes;
    native_count.store(0,std::memory_order_relaxed);
    cpu_finalize=seeds.cpu || batched;
    if(batched){
        ensure(!seeds.cpu && seeds.bytes,"Bulk extension needs GPU seeding");
        static BatchStorage store;
        store.prepare(uuid,workers,depth);
        workspace+=store.bytes;
        for(int i=0;i<workers;++i){
            stats[i].arena=&store.arenas[i];
            stats[i].capacity=depth;
        }
    }
    if(cpu_finalize) {
        cpu_for(workers,task,data,count,stats.data(),seed_order(count));
    } else {
        static Cached cache(uuid,workers,depth);
        cache.reserve(uuid,workers,depth);
        workspace+=cache.workspace;
        std::vector<std::thread> threads;
        for(int i=0;i<workers;++i)
            threads.emplace_back(process,&pool,i,&stats[i],&cache,depth);
        for(auto& thread:threads)thread.join();
    }
    finish_seeds();
    const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count();
    auto native=static_cast<unsigned long long>(native_count.load(std::memory_order_relaxed));
    Stats total;
    for(auto& s:stats){
        total.gpu+=s.gpu;total.unsupported+=s.unsupported;total.launch+=s.launch;
        total.tail+=s.tail;
        native+=s.native;
        total.candidates+=s.candidates;
        total.dependent+=s.dependent;
    }
    FILE* audit=fopen(path,"a");
    ensure(audit!=nullptr,"Cannot open private alignment audit");
    int n=fprintf(audit,"{\"gpu_uuid\":\"%s\",\"gpu_extensions\":%llu,\"cpu_extensions\":%llu,"
                "\"cpu_tail_extensions\":%llu,\"cpu_unsupported_extensions\":%llu,"
                "\"min_batch\":%d,\"kernel_launches\":%llu,\"device_workspace_bytes\":%zu,"
                "\"threads\":%d,\"batch_depth\":%d,\"input_tasks\":%d,"
                "\"seed_reads\":%llu,\"seed_fallback_reads\":%llu,\"seed_intervals\":%llu,"
                "\"seed_suffixes\":%llu,\"seed_kernel_launches\":%llu,\"seed_device_bytes\":%zu,"
                "\"seed_retry_reads\":%llu,\"seed_recovered_reads\":%llu,"
                "\"seed_length_fallback\":%llu,\"seed_interval_fallback\":%llu,\"seed_hit_fallback\":%llu,"
                "\"seed_seconds\":%.6f,\"cpu_native_extensions\":%llu,"
                "\"bulk_candidates\":%llu,\"cpu_dependent_extensions\":%llu,\"seed_prefetched\":%d,\"worker1_seconds\":%.6f,\"first_read\":%lld}\n",
                uuid,(unsigned long long)total.gpu,(unsigned long long)(total.unsupported+total.tail+total.dependent+native),
                (unsigned long long)total.tail,(unsigned long long)total.unsupported,minimum,
                (unsigned long long)total.launch,workspace,workers,depth,count,
                seeds.reads,seeds.fallback,seeds.intervals,seeds.suffixes,seeds.launches,
                seeds.bytes,seeds.retried,seeds.recovered,seeds.length,seeds.frontier,seeds.dense,
                seeds.seconds,native,(unsigned long long)total.candidates,(unsigned long long)total.dependent,int(seeds.prefetched),elapsed,static_cast<long long>(seeds.first_read));
    ensure(n>0 && fclose(audit)==0,"Cannot commit private alignment audit");
}

extern "C" void fudan_finalize_for(int workers,Task task,void* data,int count,const int* order) {
    if(cpu_finalize && count>0)cpu_for(std::min(workers,count),task,data,count,nullptr,order);
    else kt_for(workers,task,data,count);
    cpu_finalize=false;
}
