// Warp-synchronous integer extension with a parallel insertion-gap scan.
// Each warp owns one seed. The lane tie-break uses the largest query column
// in a row, but the earliest target row wins a tie in the global maximum.
// See the BWA 0.7.17 ksw_extend2 interface for the six reported quantities.
#include "extend.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace fw_align {
namespace {
constexpr unsigned Full = 0xffffffffu;
constexpr int Warps = 4;
void checked(cudaError_t rc) {
    if (rc != cudaSuccess) {
        fprintf(stderr, "BWA CUDA extension: %s\n", cudaGetErrorString(rc));
        std::abort();
    }
}
__device__ inline int maximum(int x) {
    return __reduce_max_sync(Full,x);
}

// The bounded path gives each lane 1..4 *adjacent* query columns.
// This keeps the previous row and the query-specific substitution table
// in registers. There is one warp insertion prefix per target row, even
// when that row spans several 32-column tiles in the original layout.
template<int Width>
__device__ __forceinline__ Result short_seed(const Extension& s, int seed, const uint8_t* query,
                                              const uint8_t* target, int lane, int band) {
    const int n = s.qlen;
    const int de = s.del_cost, ie = s.ins_cost;
    const int d1 = s.del_open + de, i1 = s.ins_open + ie;
    const int base = lane*Width;
    int diag[Width], gap_d[Width];
    unsigned table[Width], fifth[Width];
    const unsigned cell = lane < 25 ? unsigned(uint8_t(s.matrix[lane])) : 0u;
    #pragma unroll
    for(int j=0;j<Width;++j) {
        const int q = base+j;
        const int symbol = q<n ? query[q] : 0;
        table[j] = __shfl_sync(Full,cell,symbol) |
                  (__shfl_sync(Full,cell,symbol+5)<<8) |
                  (__shfl_sync(Full,cell,symbol+10)<<16) |
                  (__shfl_sync(Full,cell,symbol+15)<<24);
        fifth[j] = __shfl_sync(Full,cell,symbol+20);
        diag[j] = q ? max(0,seed-s.ins_open-q*ie) : seed;
        gap_d[j] = 0;
    }
    Result out{seed,0,0,0,-1,0};
    int left=0, right=n;
    unsigned bases=0;
    for(int t=0;t<s.tlen;++t) {
        if(!(t&31)) bases = t+lane<s.tlen ? target[t+lane] : 0;
        const unsigned sym = __shfl_sync(Full,bases,t&31);
        left=max(left,t-band);
        right=min(right,min(n,t+1+band));
        int match[Width], value[Width];
        int local=0;
        #pragma unroll
        for(int j=0;j<Width;++j) {
            int q=base+j;
            // The selector picks one of five signed matrix bytes. Upper
            // bytes from PRMT do not contribute to the sign-extended score.
            int sub=int(int8_t(__byte_perm(table[j],fifth[j],sym)));
            int m=q>=left && q<right && diag[j] ? diag[j]+sub : 0;
            match[j]=m;
            local=max(local-ie,m);
        }
        // local is the maximal match in this lane decayed to its last
        // column. The transformed maximum carries all earlier gap openings,
        // since the insertion penalty has a constant slope. Negative gaps
        // never beat zero (gap_d is nonnegative).
        int running=local+base*ie;
        #pragma unroll
        for(int hop=1;hop<=16;hop<<=1) {
            int other=__shfl_up_sync(Full,running,hop);
            if(lane>=hop)running=max(running,other);
        }
        int prior=__shfl_up_sync(Full,running,1);
        int gap_i=lane ? prior-(base-Width)*ie-i1 : 0;
        int rank=0, end_h=0;
        #pragma unroll
        for(int j=0;j<Width;++j) {
            int q=base+j;
            bool valid=q>=left && q<right;
            int h=valid ? max(gap_d[j],max(match[j],gap_i)) : 0;
            value[j]=h;
            if(valid)rank=max(rank,(h<<10)|q);
            if(q==right-1)end_h=h;
            gap_i=max(match[j]-i1,gap_i-ie);
        }
        int boundary=__shfl_up_sync(Full,value[Width-1],1);
        if(!lane) boundary=left?0:max(0,seed-s.del_open-(t+1)*de);
        int first=right, last=-1;
        #pragma unroll
        for(int j=0;j<Width;++j) {
            int q=base+j;
            int next=j ? value[j-1] : boundary;
            int below=max(0,max(match[j]-d1,gap_d[j]-de));
            if(q>=left && q<right) {
                diag[j]=next;
                gap_d[j]=below;
                if(next || below) {
                    first=min(first,q);
                    last=max(last,q);
                }
            } else if(q==right) {
                diag[j]=next;
                gap_d[j]=0;
            }
        }
        rank=__reduce_max_sync(Full,rank);
        end_h=__reduce_max_sync(Full,end_h);
        first=__reduce_min_sync(Full,first);
        last=__reduce_max_sync(Full,last);
        if(max(left,right)==n && end_h>=out.global_score) {
            out.global_score=end_h;
            out.global_target=t+1;
        }
        const int peak=rank>>10, column=rank&1023;
        if(!peak)break;
        if(peak>out.score) {
            out.score=peak;
            out.query=column+1;
            out.target=t+1;
            out.max_offset=max(out.max_offset,abs(column-t));
        } else if(s.drop>0) {
            int shift=t-column+out.query-out.target;
            if(out.score-peak-abs(shift)*(shift>0?de:ie)>s.drop)break;
        }
        left=first;
        right=min(n,(end_h?right:last)+2);
    }
    return out;
}


__global__ void align_seeds(const Extension* work, const uint8_t* sequences,
                            Result* scores, int count) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int job = blockIdx.x*Warps+warp;
    if (job>=count || work[job].seed<0) return;
    int seed=work[job].seed;
    // Paired requests are consecutive. The second warp exits above.
    // Reuse the first warp's best score without a host round trip.
    for(;;) {
        const Extension& s = work[job];
        const uint8_t* query = sequences + s.bytes_at;
        const uint8_t* target = query + s.qlen;
        __shared__ int2 scratch[Warps][MaxQ+1];
        int2* row = scratch[warp];
        const int n=s.qlen;
        const int de=s.del_cost, ie=s.ins_cost;
        const int d1=s.del_open+de, i1=s.ins_open+ie;
        int best_match = maximum(lane<25? max(0,int(s.matrix[lane])):0);
        // With the lower bound of one this is exactly the original integer
        // bandwidth for nonnegative end bonuses and positive extension costs.
        int ceiling = n*best_match + s.bonus;
        int band = min(s.width,min(1+max(0,ceiling-s.del_open)/de,
                                   1+max(0,ceiling-s.ins_open)/ie));
        if(n<=128) {
            Result hit;
            if(n<=32) hit=short_seed<1>(s,seed,query,target,lane,band);
            else if(n<=64) hit=short_seed<2>(s,seed,query,target,lane,band);
            else if(n<=96) hit=short_seed<3>(s,seed,query,target,lane,band);
            else hit=short_seed<4>(s,seed,query,target,lane,band);
            if(!lane)scores[job]=hit;
            if(++job>=count || work[job].seed>=0) return;
            seed=hit.score;
            continue;
        }
        for (int j=lane;j<=n;j+=32)
            row[j]=make_int2(j==0?seed:max(0,seed-s.ins_open-j*ie),0);
        __syncwarp();
        int left=0, right=n;
        Result out{seed,0,0,0,-1,0};
        for(int t=0;t<s.tlen;++t) {
            left=max(left,t-band);
            right=min(right,min(n,t+1+band));
            int prior_h=left?0:max(0,seed-s.del_open-(t+1)*de);
            int prior_f=0;
            int first=right, last=-1, rank=0;
            const int8_t* subst=s.matrix+5*target[t];
            // Deletion and match candidates are independent across a row.
            // Prefix max of (insertion-open + column * extension) accounts for
            // horizontal dependencies, including the carry from the prior tile.
            for(int base=left;base<right;base+=32) {
                int q=base+lane;
                bool valid=q<right;
                int2 prev=valid?row[q]:make_int2(0,0);
                int match=valid && prev.x ? prev.x+subst[query[q]] : 0;
                int running=match-i1+lane*ie;
                #pragma unroll
                for(int hop=1;hop<=16;hop<<=1) {
                    int other=__shfl_up_sync(Full,running,hop);
                    if(lane>=hop) running=max(other,running);
                }
                int after=max(0,max(running-lane*ie,prior_f-(lane+1)*ie));
                int carry=__shfl_up_sync(Full,after,1);
                int value=max(max(match,prev.y),lane?carry:prior_f);
                int diag=__shfl_up_sync(Full,value,1);
                if(!lane) diag=prior_h;
                int below=max(0,max(match-d1,prev.y-de));
                if(valid) {
                    row[q]=make_int2(diag,below);
                    // score, then rightmost column. MaxQ and validated seed
                    // bounds ensure this ranking fits in 31 bits.
                    rank=max(rank,(value<<10)|q);
                }
                unsigned live=__ballot_sync(Full,valid && (diag!=0 || below!=0));
                if(live) {
                    first=min(first,base+__ffs(live)-1);
                    last=base+31-__clz(live);
                }
                int end=min(31,right-base-1);
                prior_h=__shfl_sync(Full,value,end);
                prior_f=__shfl_sync(Full,after,end);
            }
            if(!lane) row[right]=make_int2(prior_h,0);
            __syncwarp();
            if(max(left,right)==n && prior_h>=out.global_score) {
                out.global_score=prior_h;
                out.global_target=t+1;
            }
            rank=maximum(rank);
            const int peak=rank>>10, column=rank&1023;
            if(!peak)break;
            if(peak>out.score) {
                out.score=peak;
                out.query=column+1;
                out.target=t+1;
                out.max_offset=max(out.max_offset,abs(column-t));
            } else if(s.drop>0) {
                int shift=t-column+out.query-out.target;
                if(out.score-peak-abs(shift)*(shift>0?de:ie)>s.drop)break;
            }
            left=first;
            right=min(n,(prior_h?right:last)+2);
        }
        if(!lane) scores[job]=out;
        if(++job>=count || work[job].seed>=0) return;
        seed=out.score;
    }
}

struct Buffers {
    cudaStream_t stream;
    void *host, *device;
    Extension* d_work;
    uint8_t* d_seq;
    Result* d_scores;
    int capacity;
    bool pipeline;
};
}
Arena allocate(const char* uuid,int capacity,bool pipeline) {
    cudaDeviceProp device{};
    checked(cudaGetDeviceProperties(&device,0));
    char id[41]="GPU-";
    int pos=4;
    for(int j=0;j<16;++j) {
        if(j==4||j==6||j==8||j==10) id[pos++]='-';
        snprintf(id+pos,3,"%02x",(unsigned char)device.uuid.bytes[j]);
        pos+=2;
    }
    if(!uuid || strcmp(id,uuid)!=0 || capacity<1 || capacity>BulkMax){
        fprintf(stderr,"Incorrect CUDA alignment device or batch bound\n");
        std::abort();
    }
    size_t scores=capacity*sizeof(Result), tasks=capacity*sizeof(Extension);
    size_t total=scores+tasks+capacity*(MaxQ+MaxT);
    auto b=new Buffers;
    checked(cudaStreamCreateWithFlags(&b->stream,cudaStreamNonBlocking));
    checked(cudaMalloc(&b->device,total));
    // Use two independent pinned host banks. Only one batch at a time is
    // in flight per stream, so device allocations remain single-buffered.
    checked(cudaMallocHost(&b->host,pipeline ? 2*total : total));
    b->capacity=capacity;
    b->pipeline=pipeline;
    b->d_scores=(Result*)b->device;
    b->d_work=(Extension*)((uint8_t*)b->device+scores);
    b->d_seq=(uint8_t*)b->device+scores+tasks;
    return Arena{(Extension*)((uint8_t*)b->host+scores),
                 (uint8_t*)b->host+scores+tasks, (Result*)b->host, b, total};
}

Arena alternate(const Arena& a) {
    const auto& b=*(Buffers*)a.state;
    if(!b.pipeline)std::abort();
    uint8_t* host=static_cast<uint8_t*>(b.host)+a.capacity_bytes;
    size_t scores=b.capacity*sizeof(Result), tasks=b.capacity*sizeof(Extension);
    return Arena{reinterpret_cast<Extension*>(host+scores),host+scores+tasks,
                 reinterpret_cast<Result*>(host),a.state,a.capacity_bytes};
}

void enqueue(Arena& a,int count,size_t bases) {
    Buffers& b=*(Buffers*)a.state;
    if(count<=0 || count>b.capacity || bases>size_t(count)*(MaxQ+MaxT))std::abort();
    checked(cudaMemcpyAsync(b.d_work,a.requests,count*sizeof(Extension),cudaMemcpyHostToDevice,b.stream));
    checked(cudaMemcpyAsync(b.d_seq,a.seq,bases,cudaMemcpyHostToDevice,b.stream));
    align_seeds<<<(count+Warps-1)/Warps,Warps*32,0,b.stream>>>(b.d_work,b.d_seq,b.d_scores,count);
    checked(cudaGetLastError());
    checked(cudaMemcpyAsync(a.responses,b.d_scores,count*sizeof(Result),cudaMemcpyDeviceToHost,b.stream));
}

void wait(Arena& a) {
    checked(cudaStreamSynchronize(static_cast<Buffers*>(a.state)->stream));
}

void evaluate(Arena& a,int count,size_t bases) {
    enqueue(a,count,bases);
    wait(a);
}

void release(Arena& a) {
    Buffers* b=(Buffers*)a.state;
    checked(cudaFreeHost(b->host));
    checked(cudaFree(b->device));
    checked(cudaStreamDestroy(b->stream));
    delete b;
    a={};
}
}
