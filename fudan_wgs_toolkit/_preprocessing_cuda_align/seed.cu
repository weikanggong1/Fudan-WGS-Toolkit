// Bidirectional FM search on the indexed forward+reverse human reference.
// No extra reference format or regenerated index is required. Input intervals
// use the native BWA 0.7.17 bwtintv_t ABI. All coordinates are 64-bit.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
extern "C" {
#include "bwamem.h"
}
#include "seed.hpp"

namespace {
using U=uint64_t;
using I=bwtintv_t;
constexpr int MaxLength=512, MaxIntervals=48, Chunk=65536;
constexpr int MaxCoordinates=4194304, MaxPerRead=16384;
constexpr int RetryChunk=4096, RetryCoordinates=196608;
// Nodes of the complete four-way tree, root 0, children 4*k+1 .. 4*k+4.
// Keep all shorter prefixes: the pivot needs every change in interval
// width, including those before the minimum reported seed length.
constexpr int PrefixLength=9;
constexpr int PrefixNodes=((1<<(2*(PrefixLength+1)))-1)/3;
static_assert(MaxIntervals*Chunk/RetryChunk>=MaxLength);
static_assert(uint64_t(RetryChunk)*RetryCoordinates<INT_MAX);
static_assert(uint64_t(Chunk)*MaxPerRead<INT_MAX);
struct Index {
    U primary, total[5], sample_mask;
    const uint32_t* packed;
    const U* suffix;
    const I* prefix;
};
struct Params {
    int minimum, split, width, rare, limit;
};
struct Read {
    int start, length, first, size, hit, used;
};
struct Size {
    int intervals, coordinates;
};
struct Rank {
    U same, higher;
};

// A 64-symbol block fits in a single 32-byte sector when the cumulative
// count of each base fits UINT32_MAX. Coordinates and final ranks stay 64-bit.
struct alignas(32) Block {
    uint4 count,bits;
};
__device__ __forceinline__ U offset(const Index& f,int i) {
    return !i ? U(0) : i==1 ? f.total[1] : i==2 ? f.total[2] : i==3 ? f.total[3] : f.total[4];
}
__device__ __forceinline__ unsigned pick(uint4 v,int i) {
    return !i?v.x:i==1?v.y:i==2?v.z:v.w;
}
__device__ __forceinline__ unsigned count_word(uint32_t a,int c) {
    unsigned x=a^(c*0x55555555u);
    return __popc(~(x|(x>>1))&0x55555555u);
}
__global__ void convert(Block* output,U parts) {
    U id=U(blockIdx.x)*blockDim.x+threadIdx.x;
    if(id>=parts)return;
    // Exclusive ownership of one 64-byte BWA checkpoint and its 128 bases.
    Block left=output[id*2],right=output[id*2+1];
    uint4 a=make_uint4(left.count.x,left.count.z,left.bits.x,left.bits.z);
    uint4 b;
    auto word=right.count;
    #pragma unroll
    for(int c=0;c<4;++c) {
        unsigned k=pick(a,c)+count_word(word.x,c)+count_word(word.y,c)
                         +count_word(word.z,c)+count_word(word.w,c);
        if(!c)b.x=k;else if(c==1)b.y=k;else if(c==2)b.z=k;else b.w=k;
    }
    output[id*2]=Block{a,word};
    output[id*2+1]=Block{b,right.bits};
}

__device__ __forceinline__ Block fetch(Index f,U pos) {
    const uint4* entry=reinterpret_cast<const uint4*>(f.packed)+2*(pos>>6);
    return {__ldg(entry),__ldg(entry+1)};
}
__device__ __forceinline__ unsigned select_bits(uint4 bits,int pos) {
    unsigned word=pick(bits,(pos>>4)&3);
    return (word>>(30-2*(pos&15)))&3;
}

template<bool Both>
__device__ __forceinline__ Rank rank64(Block block,int n,int c) {
    uint4 head=block.count;
    Rank r={pick(head,c),0};
    if(Both) r.higher=(c<3?U(head.w):0)+(c<2?U(head.z):0)+(c<1?U(head.y):0);
    unsigned same=0,greater=0;
    unsigned high=(c&2)?~0u:0u,low=(c&1)?~0u:0u;
    #pragma unroll
    for(int j=0;j<4;++j) {
        unsigned bits=pick(block.bits,j);
        int shift=max(0,32*(j+1)-2*n);
        unsigned mask=__funnelshift_lc(0,0x55555555u,shift);
        unsigned matched=mask&~((bits>>1)^high);
        same+=__popc(matched&~(bits^low));
        if(Both)greater+=__popc((mask&(bits>>1)&~high)|(matched&bits&~low));
    }
    r.same+=same;
    if(Both)r.higher+=greater;
    return r;
}
__device__ __forceinline__ Rank prefix64(Index f,U end,int c) {
    U used=end-U(end>f.primary);
    if(!used)return {0,0};
    return rank64<true>(fetch(f,used-1),int((used-1)&63)+1,c);
}
__device__ __forceinline__ U lf(Index f,U row,int required=-1) {
    U pos=row-U(row>f.primary);
    Block data=fetch(f,pos);
    int base=select_bits(data.bits,int(pos));
    if(required>=0 && base!=required)return 0;
    return offset(f,base)+rank64<false>(data,int(pos&63)+1,base).same;
}

__device__ __forceinline__ I single(Index f,int c) {
    return {{1+offset(f,c),1+offset(f,3-c),offset(f,c+1)-offset(f,c)},0};
}

template<bool Left>
__device__ __forceinline__ I extend(Index f,I in,int nt) {
    constexpr int dir=Left?0:1;
    int base=Left?nt:3-nt;
    U begin=in.x[dir], end=begin+in.x[2];
    if(in.x[2]==1) {
        U next=begin==f.primary?0:lf(f,begin,base);
        if(next)in.x[dir]=next;
        else in.x[2]=0;
    } else if(in.x[2]) {
        Rank before=prefix64(f,begin,base);
        Rank after=prefix64(f,end,base);
        in.x[dir]=1+offset(f,base)+before.same;
        in.x[1-dir]+=after.higher-before.higher+U(begin<=f.primary && f.primary<end);
        in.x[2]=after.same-before.same;
    }
    return in;
}

// Each level reads only a fully completed parent level on the same stream.
// Use the regular right extension, including its primary-row handling and
// the zero/singleton rules. No new or sampled reference index is required.
__global__ void make_prefix(Index f,I* table,int first,int size) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=size)return;
    int parent=(first+i-1)>>2, base=i&3;
    table[first+i]=parent?extend<false>(f,table[parent],base):single(f,base);
}

// Interleave scratch entries across reads to keep a warp's frontier together.
struct List {
    I* data;
    int size,stride;
    __device__ I& operator[](int i){return data[stride*i];}
    __device__ bool put(I value) {
        if(size*stride>=MaxIntervals*Chunk)return false;
        (*this)[size++]=value;
        return true;
    }
};

// Expand around one pivot, keeping the farthest right endpoint for each
// distinct width. The reverse sweep only emits a candidate when the longest
// remaining interval cannot extend to the previous base. The surviving
// frontier is compacted in place and equal widths coalesce.
__device__ int pivot(Index f,Params p,const uint8_t* q,int n,int x,U floor,
                     List stack,List& out) {
    I candidate=single(f,q[x]);
    if(!candidate.x[2])return -1;
    int end=x+1,key=q[x]+1;
    for(;end<n && q[end]<4;++end) {
        I next;
        if(end-x<PrefixLength) {
            key=4*key+1+q[end];
            next=f.prefix[key];
        } else next=extend<false>(f,candidate,q[end]);
        if(next.x[2]==candidate.x[2]) {
            candidate=next;
            continue;
        }
        if(next.x[2]<floor)break;
        // At the left boundary the reverse sweep stops on its very first
        // item. Only the furthest interval can be emitted there. Do not
        // spill all shorter widths into the global-memory frontier.
        if(x) {
            candidate.info=end;
            if(!stack.put(candidate))return -1;
        }
        candidate=next;
    }
    candidate.info=end;
    if(!x) {
        if(end>=p.minimum && !out.put(candidate))return -1;
        return end;
    }
    if(!stack.put(candidate))return -1;
    int mark=out.size;
    int lo=0;
    for(int start=x;lo<stack.size;--start) {
        bool stop=!start || q[start-1]>=4;
        int next=stack.size;
        U last_width=0;
        for(int j=stack.size-1;j>=lo;--j) {
            I item=stack[j];
            if(!stop) {
                I earlier=extend<true>(f,item,q[start-1]);
                if(earlier.x[2]>=floor) {
                    if(earlier.x[2]!=last_width)stack[--next]=earlier;
                    last_width=earlier.x[2];
                    continue;
                }
            }
            if(j==stack.size-1 && int(item.info)-start>=p.minimum) {
                item.info|=U(start)<<32;
                if(!out.put(item))return -1;
            }
            if(stop)break;
        }
        lo=next;
    }
    // Split candidates are visited in the original increasing start order.
    for(int i=mark,j=out.size-1;i<j;++i,--j) {
        I tmp=out[i];out[i]=out[j];out[j]=tmp;
    }
    return end;
}

__device__ bool collect(Index f,Params p,const uint8_t* q,int n,List temp,List& out) {
    for(int x=0;x<n;) {
        if(q[x]>=4){++x;continue;}
        x=pivot(f,p,q,n,x,1,temp,out);
        if(x<0)return false;
    }
    const int initial=out.size;
    for(int i=0;i<initial;++i) {
        I item=out[i];
        int x=int(item.info>>32),y=int(uint32_t(item.info));
        if(y-x>=p.split && item.x[2]<=U(p.width) &&
           pivot(f,p,q,n,(x+y)/2,item.x[2]+1,temp,out)<0)return false;
    }
    if(p.rare>0) {
        int x=0;
        while(n-x>p.minimum) {
            int start=x++;
            if(q[start]>=4)continue;
            I state;
            if(p.minimum>=PrefixLength) {
                // No interval can be emitted before p.minimum+1 bases.
                // As in the original loop, consume the first ambiguous
                // base and restart immediately after it.
                int key=q[start]+1;
                while(x<start+PrefixLength && q[x]<4)key=4*key+1+q[x++];
                if(x<start+PrefixLength){++x;continue;}
                state=f.prefix[key];
            } else state=single(f,q[start]);
            while(x<n) {
                int base=q[x++];
                if(base>=4)break;
                state=extend<false>(f,state,base);
                if(x-start>p.minimum && state.x[2]<U(p.rare)) {
                    if(state.x[2]) {
                        state.info=(U(start)<<32)|U(x);
                        if(!out.put(state))return false;
                    }
                    break;
                }
            }
        }
    }
    return true;
}

__global__ void discover(Index f,Params p,const uint8_t* query,Read* reads,int count,
                         I* frontier,I* buffer,I* matches,U* positions,Size* totals,bool retry) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=count)return;
    Read& read=reads[row];
    read.size=-1;
    if(read.length<=0 || read.length>MaxLength)return;
    // A dense read can be retried in a narrower slice. It receives 768
    // frontier and output slots instead of 48 in the same allocation.
    read.size=-2;
    int stride=retry?RetryChunk:Chunk;
    List tmp{frontier+row,0,stride},out{buffer+row,0,stride};
    if(read.length>=p.minimum && !collect(f,p,query+read.start,read.length,tmp,out))return;
    read.size=-3;
    const int max_hits=retry?RetryCoordinates:MaxPerRead;
    int coordinates=0;
    for(int i=0;i<out.size;++i) {
        I m=out[i];
        U nc=m.x[2]<U(p.limit)?m.x[2]:U(p.limit);
        if(nc>U(max_hits-coordinates) || m.x[2]/p.limit>0x7fffffffULL)return;
        coordinates+=int(nc);
        // All intervals with identical query endpoints are identical. Keep
        // duplicates, since chaining consumes every occurrence of a seed.
        int j=i;
        while(j && out[j-1].info>m.info){out[j]=out[j-1];--j;}
        out[j]=m;
    }
    int pos=coordinates?atomicAdd(&totals->coordinates,coordinates):0;
    int dest=out.size?atomicAdd(&totals->intervals,out.size):0;
    read.first=dest;read.size=out.size;read.hit=pos;read.used=coordinates;
    for(int i=0;i<out.size;++i) {
        I item=out[i];
        matches[dest+i]=item;
        U stride=item.x[2]>U(p.limit)?item.x[2]/p.limit:1;
        int limit=item.x[2]>U(p.limit)?p.limit:int(item.x[2]);
        for(int j=0;j<limit;++j,++pos)
            if(pos<MaxCoordinates)positions[pos]=item.x[0]+j*stride;
    }
}

// Parallel LF walks from all selected interval rows to the nearest sampled
// suffix. The sampled zero row uses UINT64_MAX, as in BWA's restored index.
__global__ void locate(Index f,U* rows,int n) {
    int index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=n)return;
    U row=rows[index],steps=0;
    while(row&f.sample_mask) {
        if(row==f.primary)row=0;
        else row=lf(f,row);
        ++steps;
    }
    rows[index]=f.suffix[row/(1+f.sample_mask)]+steps;
}

void require(bool success,const char* what) {
    if(!success) {
        fprintf(stderr,"[native CUDA BWA seed search] %s\n",what);
        fflush(stderr);std::_Exit(EXIT_FAILURE);
    }
}
void check(cudaError_t status) {require(status==cudaSuccess,cudaGetErrorString(status));}
bool flag(const char* key,bool default_value) {
    auto v=getenv(key);
    require(!v || !strcmp(v,"0") || !strcmp(v,"1"),"Expected a binary alignment flag");
    return v ? *v=='1' : default_value;
}
void check_budget(size_t bytes) {
    if(auto v=getenv("FUDAN_ALIGN_MAX_BYTES")) {
        char* end=nullptr;
        errno=0;
        auto limit=strtoull(v,&end,10);
        require(!errno && v[0]>='0' && v[0]<='9' && end && !*end && limit>0,
                "Invalid FUDAN_ALIGN_MAX_BYTES");
        if(bytes>limit) {
            fprintf(stderr,"CUDA alignment requires %zu device bytes, allowed %llu\n",bytes,limit);
            fflush(stderr);std::_Exit(EXIT_FAILURE);
        }
    }
}

struct Inputs {
    const bwt_t* index;
    const mem_opt_t* options;
    const bseq1_t* sequences;
    int count;
    int64_t first;
};
thread_local Inputs request{};
struct Match {
    int first,size,hit,used;
};
struct Results {
    bool enabled=false;
    const bseq1_t* sequences=nullptr;
    std::vector<Match> records;
    std::vector<int> order;
    std::unordered_map<const uint8_t*,Match> table;
    std::vector<I> intervals;
    std::vector<U> locations;
};
// BWA retains a whole chunk on the same pipeline thread for input, analysis
// and output. Only worker1 publishes its immutable result buffers to workers.
thread_local Results staging;
thread_local Inputs prefetched{};
thread_local fw_align::SeedStats prefetched_stats{};
const Results* published=nullptr;
thread_local int selected=-1;
thread_local const U *cursor=nullptr,*stop=nullptr;

struct Plan {
    size_t index_bytes,sa_bytes;
    static constexpr size_t workspace=
        sizeof(I)*Chunk*MaxIntervals*3+sizeof(U)*MaxCoordinates+
        MaxLength*Chunk+sizeof(Read)*Chunk+sizeof(Size)+sizeof(I)*PrefixNodes;
    size_t bytes()const{return index_bytes+sa_bytes+workspace;}
};

template<class T> T* device(size_t n) {
    T* ptr;
    check(cudaMalloc(&ptr,sizeof(T)*n));
    return ptr;
}

struct Engine {
    const bwt_t* origin;
    const std::string uuid;
    const Plan sizes;
    bool conversion_counted=false;
    Index fm{};
    uint32_t* packed;
    U *samples,*positions;
    uint8_t* query;
    I *frontier,*buffer,*matches,*prefix;
    Read* reads;
    Size* totals;
    std::vector<Read> host;
    std::vector<uint8_t> encoded;
    cudaStream_t stream;
    template<class T> void copy(T* to,const T* from,size_t length,cudaMemcpyKind kind) {
        if(length)check(cudaMemcpyAsync(to,from,length*sizeof(T),kind,stream));
    }
    Engine(const bwt_t* bwt,const char* gpu,Plan plan):
        origin(bwt),uuid(gpu),sizes(plan),host(Chunk),encoded(Chunk*MaxLength) {
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        packed=device<uint32_t>(sizes.index_bytes/sizeof(uint32_t));
        samples=device<U>(bwt->n_sa);
        fm.primary=bwt->primary;
        fm.sample_mask=bwt->sa_intv-1;
        std::copy_n(bwt->L2,5,fm.total);
        fm.packed=packed;
        fm.suffix=samples;
        // Prefix queries vectorize the last, possibly partial, 128-base block.
        check(cudaMemsetAsync(packed+bwt->bwt_size,0,16*sizeof(uint32_t),stream));
        copy(packed,bwt->bwt,bwt->bwt_size,cudaMemcpyHostToDevice);
        copy(samples,bwt->sa,bwt->n_sa,cudaMemcpyHostToDevice);
        U blocks=(bwt->seq_len+127)/128;
        convert<<<(blocks+127)/128,128,0,stream>>>(reinterpret_cast<Block*>(packed),blocks);
        check(cudaGetLastError());
        prefix=device<I>(PrefixNodes);
        fm.prefix=prefix;
        for(int first=1,size=4;first<PrefixNodes;first+=size,size*=4) {
            make_prefix<<<(size+127)/128,128,0,stream>>>(fm,prefix,first,size);
            check(cudaGetLastError());
        }
        positions=device<U>(MaxCoordinates);
        frontier=device<I>(Chunk*MaxIntervals);
        buffer=device<I>(Chunk*MaxIntervals);
        matches=device<I>(Chunk*MaxIntervals);
        query=device<uint8_t>(Chunk*MaxLength);
        reads=device<Read>(Chunk);
        totals=device<Size>(1);
        check(cudaStreamSynchronize(stream));
    }
    ~Engine() {
        for(void* p:{(void*)packed,(void*)samples,(void*)positions,(void*)frontier,
                     (void*)buffer,(void*)matches,(void*)prefix,(void*)query,(void*)reads,(void*)totals})
            cudaFree(p);
        cudaStreamDestroy(stream);
    }
    void chunk(Results& results,const bseq1_t* seq,int n,Params p,fw_align::SeedStats& stats,
               bool retry,bool can_retry) {
        require(n>0 && n<=(retry?RetryChunk:Chunk),"Invalid seeding slice");
        int bases=0;
        for(int i=0;i<n;++i) {
            int len=seq[i].l_seq;
            host[i]={bases,len,0,-1,0,0};
            if(len>MaxLength || len<p.minimum)continue;
            auto src=reinterpret_cast<const uint8_t*>(seq[i].seq);
            for(int j=0;j<len;++j) {
                uint8_t c=src[j];
                encoded[bases++]=c<4?c:nst_nt4_table[c];
            }
        }
        copy(query,encoded.data(),bases,cudaMemcpyHostToDevice);
        copy(reads,host.data(),n,cudaMemcpyHostToDevice);
        check(cudaMemsetAsync(totals,0,sizeof(Size),stream));
        discover<<<(n+127)/128,128,0,stream>>>(fm,p,query,reads,n,frontier,buffer,
                                                 matches,positions,totals,retry);
        check(cudaGetLastError());
        ++stats.launches;
        Size counts{};
        copy(&counts,totals,1,cudaMemcpyDeviceToHost);
        check(cudaStreamSynchronize(stream));
        // Retry a dense slice at half-size. A single read has its own hard
        // bound, so this cannot discard hits or overflow the device queue.
        if(counts.coordinates>MaxCoordinates) {
            require(n>1,"Invalid coordinate count");
            chunk(results,seq,n/2,p,stats,retry,can_retry);
            chunk(results,seq+n/2,n-n/2,p,stats,retry,can_retry);
            return;
        }
        if(counts.coordinates) {
            locate<<<(counts.coordinates+127)/128,128,0,stream>>>(fm,positions,counts.coordinates);
            check(cudaGetLastError());
            ++stats.launches;
        }
        auto n0=results.intervals.size(),h0=results.locations.size();
        require(n0+counts.intervals<INT_MAX && h0+counts.coordinates<INT_MAX,
                "Reduce BWA -K to bound host seed offsets");
        results.intervals.resize(n0+counts.intervals);
        results.locations.resize(h0+counts.coordinates);
        copy(host.data(),reads,n,cudaMemcpyDeviceToHost);
        if(counts.intervals)copy(results.intervals.data()+n0,matches,counts.intervals,cudaMemcpyDeviceToHost);
        if(counts.coordinates)copy(results.locations.data()+h0,positions,counts.coordinates,cudaMemcpyDeviceToHost);
        check(cudaStreamSynchronize(stream));
        std::vector<bseq1_t> pending;
        for(int i=0;i<n;++i) {
            auto r=host[i];
            if(r.size<0) {
                if(can_retry && r.size!=-1) {
                    pending.push_back(seq[i]);
                    ++stats.retried;
                } else {
                    ++stats.fallback;
                    if(r.size==-1)++stats.length;
                    else if(r.size==-2)++stats.frontier;
                    else ++stats.dense;
                }
                continue;
            }
            require(r.first>=0 && r.first<=counts.intervals &&
                    r.size<=counts.intervals-r.first && r.hit>=0 &&
                    r.hit<=counts.coordinates && r.used>=0 && r.used<=counts.coordinates-r.hit,
                    "Invalid seed or suffix output offsets");
            ++stats.reads;
            if(retry)++stats.recovered;
            if(seq[i].l_seq<p.minimum)continue;
            Match m{int(n0)+r.first,r.size,int(h0)+r.hit,r.used};
            if(!results.records.empty()) {
                const int id=seq[i].id;
                require(id>=0 && size_t(id)<results.records.size() &&
                        seq[i].seq==results.sequences[id].seq && results.records[id].size<0,
                        "Duplicate or inconsistent read in CUDA seed batch");
                results.records[id]=m;
            } else {
                require(results.table.emplace(reinterpret_cast<const uint8_t*>(seq[i].seq),m).second,
                        "Duplicate read buffer");
            }
        }
        stats.intervals+=counts.intervals;
        stats.suffixes+=counts.coordinates;
        // Only borrowed bseq1_t descriptors are kept here. The parent BWA
        // batch still owns all the read strings until both worker phases end.
        for(int j=0,m=int(pending.size());j<m;j+=RetryChunk)
            chunk(results,pending.data()+j,std::min(RetryChunk,m-j),p,stats,true,false);
    }
};

// Let reads with many possible suffix coordinates start first, so the last
// few repetitive reads do not leave the remaining CPU workers idle. This
// permutation only controls worker1 scheduling. Every record is written to
// its original slot before BWA estimates insert sizes from the complete batch.
void schedule(Results& results, int ends) {
    const int n=int(results.records.size())/ends;
    results.order.resize(n);
    // Logarithmic buckets keep exceptionally repetitive pairs at the
    // front even when thousands of other pairs exceed 1024 suffixes.
    // Preserve locality for the low-cost majority.
    constexpr int buckets=18;
    size_t positions[buckets]={};
    auto group=[&](int task) {
        int hits=0;
        for(int j=task*ends;j<(task+1)*ends;++j) {
            const auto& m=results.records[j];
            if(m.size<0)return 0;
            hits+=m.used;
        }
        if(hits<16)return buckets-1;
        const int power=31-__builtin_clz(unsigned(hits));
        return std::max(1,buckets-2-(power-4));
    };
    for(int i=0;i<n;++i)++positions[group(i)];
    size_t first=0;
    for(size_t& k:positions) {size_t count=k;k=first;first+=count;}
    for(int i=0;i<n;++i)results.order[positions[group(i)]++]=i;
}

fw_align::SeedStats compute_seeds(const Inputs& batch,const char* uuid,size_t extension_capacity) {
    static std::mutex producer;
    std::lock_guard<std::mutex> lock(producer);
    fw_align::SeedStats stats;
    auto& results=staging;
    results.order.clear();
    results.records.clear();
    results.table.clear();
    results.sequences=batch.sequences;
    auto t0=std::chrono::steady_clock::now();
    results.enabled=flag("FUDAN_ALIGN_SEEDS",false);
    stats.cpu=!flag("FUDAN_ALIGN_EXTEND",true);
    require(!stats.cpu || results.enabled,"Enable at least one CUDA alignment stage");
    if(!results.enabled) {
        check_budget(extension_capacity);
        return stats;
    }
    const bwt_t* b=batch.index;
    const mem_opt_t* opt=batch.options;
    require(b && b->bwt && b->sa && b->sa_intv>0 && !(b->sa_intv&(b->sa_intv-1))
            && b->n_sa==b->seq_len/b->sa_intv+1 && b->primary<=b->seq_len
            && b->L2[4]==b->seq_len && b->seq_len>0 && b->seq_len<(U(1)<<40)
            && b->bwt_size==(b->seq_len+15)/16+8*((b->seq_len+127)/128+1),
            "Invalid FM index or suffix sampling");
    require(opt && opt->min_seed_len>0 && opt->max_occ>0 && opt->split_width>=0
            && opt->max_mem_intv<=INT_MAX,
            "Unsupported seed settings");
    for(int i=0;i<4;++i)
        require(b->L2[i+1]>=b->L2[i] && b->L2[i+1]-b->L2[i]<=UINT32_MAX,
                "An FM base count exceeds the 32-bit compact checkpoint range");
    Plan plan{(b->bwt_size+16)*sizeof(uint32_t),b->n_sa*sizeof(U)};
    stats.bytes=plan.bytes();
    check_budget(stats.bytes+(stats.cpu?0:extension_capacity));
    cudaDeviceProp d{};
    check(cudaGetDeviceProperties(&d,0));
    char id[41]="GPU-";
    for(int j=0,k=4;j<16;++j,k+=2) {
        if(j==4 || j==6 || j==8 || j==10)id[k++]='-';
        snprintf(id+k,3,"%02x",(unsigned char)d.uuid.bytes[j]);
    }
    require(uuid && !strcmp(id,uuid),"Wrong seed search device");
    static Engine cache(b,uuid,plan);
    if(!cache.conversion_counted){stats.launches+=1+PrefixLength;cache.conversion_counted=true;}
    require(cache.origin==b && cache.uuid==uuid && cache.sizes.bytes()==stats.bytes,
            "Changing the CUDA FM index in a running process is unsupported");
    bool dense=true;
    for(int i=0;i<batch.count;++i)if(batch.sequences[i].id!=i){dense=false;break;}
    if(dense) results.records.assign(batch.count,Match{0,-1,0,0});
    else results.table.reserve(batch.count);
    results.intervals.clear(); results.locations.clear();
    Params p{opt->min_seed_len,int(opt->min_seed_len*opt->split_factor+0.499),
             opt->split_width,int(opt->max_mem_intv),opt->max_occ};
    bool retry=flag("FUDAN_ALIGN_SEED_RETRY",false);
    for(int i=0;i<batch.count;i+=Chunk)
        cache.chunk(results,batch.sequences+i,std::min(Chunk,batch.count-i),p,stats,false,retry);
    if(dense && (stats.cpu || flag("FUDAN_ALIGN_BULK",false))) schedule(results,(opt->flag & MEM_F_PE) ? 2 : 1);
    stats.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
    return stats;
}
} // namespace

extern "C" int64_t fw_first_read(const mem_opt_t* p,int bases,int paired_files) {
    const char* enabled=getenv("FUDAN_ALIGN_ALLOW_OFFSET");
    const char* value=getenv("FUDAN_ALIGN_FIRST_READ");
    if(!value && !enabled)return 0;
    require(enabled && !strcmp(enabled,"1") && value && *value && bases>0 &&
            paired_files && (p->flag & MEM_F_PE) && !(p->flag & MEM_F_SMARTPE) &&
            flag("FUDAN_ALIGN_SEEDS",false) && (!flag("FUDAN_ALIGN_EXTEND",true) || flag("FUDAN_ALIGN_BULK",false)),
            "First-read offset requires explicit opt-in, paired files, fixed -K and GPU seeding with CPU or bulk extension");
    char* end=nullptr;
    errno=0;
    unsigned long long offset=strtoull(value,&end,10);
    require(value[0]>='0' && value[0]<='9' && end && !*end && !errno &&
            offset<=INT64_MAX && !(offset&1),"Invalid first-read offset");
    return static_cast<int64_t>(offset);
}

extern "C" int fw_prefetch_enabled(const mem_opt_t* opt) {
    return !(opt->flag & MEM_F_SMARTPE) && flag("FUDAN_ALIGN_SEEDS",false)
           && (!flag("FUDAN_ALIGN_EXTEND",true) || flag("FUDAN_ALIGN_BULK",false)) && flag("FUDAN_ALIGN_PREFETCH",true);
}

extern "C" void fw_prefetch(const bwt_t* b,const mem_opt_t* opt,const bseq1_t* q,int n) {
    if(n<=0)return;
    require(!prefetched.sequences,"Unconsumed seed prefetch");
    prefetched={b,opt,q,n,0};
    prefetched_stats=compute_seeds(prefetched,getenv("FUDAN_ALIGN_GPU_UUID"),0);
    prefetched_stats.prefetched=true;
}

extern "C" void fw_seed_input(const bwt_t* b,const mem_opt_t* opt,
                              const bseq1_t* q,int n,int64_t first) {
    request={b,opt,q,n,first};
}

fw_align::SeedStats fw_align::prepare_seeds(const char* uuid,size_t extension_capacity) {
    require(!published,"Overlapping alignment workers");
    SeedStats stats;
    if(prefetched.sequences) {
        require(prefetched.index==request.index && prefetched.options==request.options &&
                prefetched.sequences==request.sequences && prefetched.count==request.count,
                "Prefetched seeds belong to another BWA batch");
        stats=prefetched_stats;
        check_budget(stats.bytes+(stats.cpu?0:extension_capacity));
        prefetched={};
    } else stats=compute_seeds(request,uuid,extension_capacity);
    stats.first_read=request.first;
    published=&staging;
    return stats;
}

const int* fw_align::seed_order(int count) {
    if(published->order.empty())return nullptr;
    require(size_t(count)==published->order.size(),"Unexpected batch task count");
    return published->order.data();
}

void fw_align::finish_seeds() {
    published=nullptr;
    request={};
}

// Original chaining consumes sorted seeds, then their sampled hits in order.
// Chaining ends before a worker can park for dynamic programming, so a thread
// owns its cursor exclusively for one complete query.
extern "C" void fw_select_read(int row) {selected=row;}
extern "C" int fw_collect(const uint8_t* query,bwtintv_v* mem) {
    cursor=stop=nullptr;
    if(!published || !published->enabled)return 0;
    const auto& results=*published;
    Match m;
    if(!results.records.empty()) {
        require(selected>=0 && size_t(selected)<results.records.size() &&
                results.sequences[selected].seq==reinterpret_cast<const char*>(query),
                "CUDA seed query differs from the selected read");
        m=results.records[selected];
        if(m.size<0)return 0;
    } else {
        auto found=results.table.find(query);
        if(found==results.table.end())return 0;
        m=found->second;
    }
    mem->n=m.size;
    if(!m.size)return 1;
    if(mem->m<mem->n) {
        mem->a=static_cast<I*>(realloc(mem->a,sizeof(I)*mem->n));
        require(mem->a,"Host interval allocation failed");
        mem->m=mem->n;
    }
    std::copy_n(results.intervals.data()+m.first,m.size,mem->a);
    require(m.used>0,"Empty coordinates for nonempty seeds");
    cursor=results.locations.data()+m.hit;
    stop=cursor+m.used;
    return 1;
}
extern "C" U fw_suffix(const bwt_t* index,U row) {
    if(!cursor)return bwt_sa(index,row);
    require(cursor<stop,"Too many suffix requests during chaining");
    return *cursor++;
}
extern "C" void fw_done_chaining() {
    require(cursor==stop,"Unconsumed suffix coordinates during chaining");
    cursor=stop=nullptr;
}
