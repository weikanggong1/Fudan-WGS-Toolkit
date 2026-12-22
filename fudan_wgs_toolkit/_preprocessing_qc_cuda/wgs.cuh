#pragma once
// Full-reference Picard 2.25.0 default WGS metrics. The BAM reader provides
// coordinate-ordered batches. No per-base counters or read IDs reach the CPU.
#include <cub/device/device_radix_sort.cuh>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace wgs11 {
using U64 = unsigned long long;
constexpr int TILE = 64, LIMIT = 250, BINS = 251;
constexpr int Q = 2*BINS, EX = Q+127, TERRITORY = EX+7, NCOUNTS = TERRITORY+1;
constexpr int STRIPES = 2048, HASH_SIZE = 1<<22;
constexpr int MAX_PARTS = 3<<20, MAX_TAIL = 1<<20;
struct State { int count, error, tiles, pending; unsigned cutoff; };
struct Slice { int read, query, begin, len; };
struct Part {
    U64 high;
    unsigned hash;
    int next;
    uint8_t q[TILE];
    char id[256];
};

__device__ inline bool no_call(char c) { return c == 'N' || c == 'n' || c == '.'; }
__device__ inline unsigned tile(U64 key) { return unsigned(key >> 32); }
__device__ inline U64* stripe(U64* h, unsigned i) { return h+(i%STRIPES)*NCOUNTS; }

// Include uncovered sites. Non-N reference lengths can exceed signed int.
__global__ void territory(const char* ref, int64_t len, U64* h) {
    int n=0;
    for (int64_t i=blockIdx.x*blockDim.x+threadIdx.x; i<len; i+=gridDim.x*blockDim.x)
        n += !no_call(ref[i]);
    atomicAdd(stripe(h,blockIdx.x)+TERRITORY, U64(n));
}

// One fragment for every intersection of a CIGAR alignment block with a
// 64-base tile. A key orders fragments by tile, then by original BAM order.
// Filtered alignment blocks count even when they cross reference Ns.
__global__ void split(const Read* reads, int n, const uint8_t* data, const int64_t* offsets,
                      int nref, int carry, State* st, Slice* pieces, U64* keys, U64* h) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const Read& r=reads[i];
    if (r.flag & (BAM_FUNMAP | BAM_FSECONDARY)) return;
    if (r.tid<0 || r.tid>=nref || r.pos<0 || r.len<0) { atomicExch(&st->error,1); return; }
    int64_t pos=offsets[r.tid]+r.pos;
    atomicMax(&st->cutoff, unsigned(pos/TILE));
    int excluded=-1;
    if (r.mapq==0 && multi11::is_adapter(r,data,(r.flag&BAM_FREVERSE)!=0)) excluded=0;
    else if (r.mapq<20) excluded=1;
    else if (r.flag & BAM_FDUP) excluded=2;
    else if (!(r.flag & BAM_FPAIRED) || (r.flag & BAM_FMUNMAP)) excluded=3;
    else if (r.flag & BAM_FQCFAIL) return;
    const uint32_t* c=cigar(r,data);
    int query=0, filtered=0;
    for (unsigned j=0; j<r.n_cigar; ++j) {
        int len=bam_cigar_oplen(c[j]), op=bam_cigar_op(c[j]);
        if (op==BAM_CMATCH || op==BAM_CEQUAL || op==BAM_CDIFF) {
            if (len>r.len-query || pos+len>offsets[r.tid+1]) { atomicExch(&st->error,2); return; }
            if (excluded>=0) { filtered+=len; pos+=len; query+=len; continue; }
            while (len) {
                int begin=int(pos%TILE), width=min(len,TILE-begin);
                int k=atomicAdd(&st->count,1);
                if (k>=MAX_PARTS) { atomicExch(&st->error,3); return; }
                pieces[k]={i,query,begin,width};
                keys[k]=(U64(pos/TILE)<<32) | unsigned(carry+i);
                pos+=width; query+=width; len-=width;
            }
        } else if (op==BAM_CDEL || op==BAM_CREF_SKIP) pos+=len;
        else if (op==BAM_CINS || op==BAM_CSOFT_CLIP) query+=len;
        else if (op!=BAM_CHARD_CLIP && op!=BAM_CPAD) { atomicExch(&st->error,4); return; }
    }
    if (query!=r.len || pos>offsets[r.tid+1]) { atomicExch(&st->error,5); return; }
    if (excluded>=0) atomicAdd(stripe(h,blockIdx.x)+EX+excluded,U64(filtered));
}

// A warp materializes the two groups of 32 qualities and a high-quality
// bit mask. Preserve the full query name to resolve hash collisions exactly.
__global__ void materialize(const Read* reads, const uint8_t* data, int count, int carry,
                            const Slice* pieces, const U64* keys, Part* parts, State* st) {
    int k=carry+(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (k>=count) return;
    int lane=threadIdx.x&31;
    Slice p=pieces[k];
    const Read& r=reads[p.read];
    Part& out=parts[k];
    const char* id=name(r,data);
    int size=0;
    unsigned hash=tile(keys[k]) ^ 2166136261u;
    if (!lane) {
        while (size<255 && id[size]) { hash=(hash^unsigned(id[size]))*16777619u; ++size; }
        if (size==255 && id[size]) atomicExch(&st->error,6);
        out.hash=hash;
    }
    size=__shfl_sync(0xffffffffu,size,0);
    for (int j=lane; j<=size; j+=32) out.id[j]=(j==size ? '\0' : id[j]);
    U64 mask=0;
    #pragma unroll
    for (int b=0; b<TILE; b+=32) {
        int at=lane+b-p.begin;
        bool good=false;
        int q=255;
        if (at>=0 && at<p.len) {
            q=qual(r,data,p.query+at);
            if (q<0 || q>=127) { atomicExch(&st->error,7); q=0; }
            good=q>=20 && !no_call(base(r,data,p.query+at));
        }
        out.q[b+lane]=uint8_t(q);
        mask |= U64(__ballot_sync(0xffffffffu,good))<<b;
    }
    if (!lane) out.high=mask;
}

__global__ void group(int n, int* buckets, Part* parts, int* ids) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    ids[i]=i;
    parts[i].next=atomicExch(buckets+(parts[i].hash&(HASH_SIZE-1)),i);
}
__device__ inline bool same_name(const char* a, const char* b) {
    for (int i=0; i<256; ++i) {
        if (a[i]!=b[i]) return false;
        if (!a[i]) return true;
    }
    return false;
}

// Every high-quality locus is counted once per query name. Matching by
// template length or flags alone fails for supplementary alignments, indels
// and mates on opposite sides of a batch boundary.
__global__ void masks(int n, const int* buckets, const Part* parts, const U64* keys, U64* dup) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    const Part& a=parts[i];
    U64 seen=0;
    for (int j=buckets[a.hash&(HASH_SIZE-1)]; j>=0; j=parts[j].next) {
        if (keys[j]>=keys[i] || tile(keys[j])!=tile(keys[i]) || parts[j].hash!=a.hash) continue;
        U64 overlap=a.high & parts[j].high;
        if (overlap && same_name(a.id,parts[j].id)) seen|=overlap;
    }
    dup[i]=seen;
}

// The tile containing the last start and any later fragments cannot be
// finalized until later batches have arrived. Carry only those fragments.
__global__ void partition(int n, const U64* sorted, int* starts, State* st) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    unsigned t=tile(sorted[i]);
    if (t>=st->cutoff) {
        if (!i || tile(sorted[i-1])<st->cutoff) st->pending=n-i;
    } else if (!i || tile(sorted[i-1])!=t) starts[atomicAdd(&st->tiles,1)]=i;
}

__global__ void save(int n, const State* st, const U64* sorted, const int* ids,
                     const Part* parts, U64* pending_keys, Part* pending_parts) {
    if (st->pending>MAX_TAIL) return;
    for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<st->pending; i+=blockDim.x*gridDim.x) {
        int k=n-st->pending+i;
        pending_keys[i]=(U64(tile(sorted[k]))<<32) | unsigned(i);
        pending_parts[i]=parts[ids[k]];
    }
}

// One lane per reference locus. Keep the first 250 Q>2 observations in BAM
// order for the unfiltered BQ histogram. High quality, overlapping and
// capped observations are separate populations and use independent counters.
__global__ void count_tiles(int n, const State* st, const U64* sorted, const int* ids,
                            const Part* parts, const U64* dup, const int* starts,
                            const char* ref, int64_t size, U64* h, int* overflow) {
    int lane=threadIdx.x;
    U64* out=stripe(h,blockIdx.x);
    __shared__ unsigned hist[127];
    for (int j=lane; j<127; j+=TILE) hist[j]=0;
    __syncthreads();
    for (int k=blockIdx.x; k<st->tiles; k+=gridDim.x) {
        int i=starts[k];
        unsigned t=tile(sorted[i]);
        int64_t x=int64_t(t)*TILE+lane;
        if (x>=size || no_call(ref[x])) continue;
        int raw=0, hq=0, low=0, overlap=0, total=0;
        for (; i<n && tile(sorted[i])==t; ++i) {
            int idx=ids[i];
            const Part& a=parts[idx];
            unsigned bq=a.q[lane];
            if (bq==255) continue;
            if (++total>100000) { atomicExch(overflow,8); break; }
            if (bq>2 && raw<LIMIT) { ++raw; atomicAdd(hist+bq,1u); }
            if (!(a.high & (1ull<<lane))) ++low;
            else if (dup[idx] & (1ull<<lane)) ++overlap;
            else ++hq;
        }
        if (raw) atomicAdd(out+BINS+raw,1ull);
        if (hq) atomicAdd(out+min(hq,LIMIT),1ull);
        if (low) atomicAdd(out+EX+4,U64(low));
        if (overlap) atomicAdd(out+EX+5,U64(overlap));
        if (hq>LIMIT) atomicAdd(out+EX+6,U64(hq-LIMIT));
    }
    __syncthreads();
    for (int j=lane; j<127; j+=TILE) if (hist[j]) atomicAdd(out+Q+j,U64(hist[j]));
}

template<class T> struct Buffer {
    T* p=nullptr;
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    explicit Buffer(size_t n) { CUDA_OK(cudaMalloc(&p,n*sizeof(T))); }
    ~Buffer() { cudaFree(p); }
};

class Engine {
    const char* ref;
    int64_t length;
    int nref;
    int carry=0;
    Buffer<State> state{1};
    Buffer<int> overflow{1}, buckets{HASH_SIZE}, ids{MAX_PARTS}, order{MAX_PARTS}, starts{MAX_PARTS};
    Buffer<U64> counts{STRIPES*NCOUNTS}, keys{MAX_PARTS}, sorted{MAX_PARTS}, dup{MAX_PARTS},
                pending_keys{MAX_TAIL};
    Buffer<Part> parts{MAX_PARTS}, pending_parts{MAX_TAIL};
    Buffer<Slice> pieces{MAX_PARTS};
    size_t scratch_size=0;
    uint8_t* scratch=nullptr;

    State snapshot(cudaStream_t stream) {
        State s;
        CUDA_OK(cudaMemcpyAsync(&s,state.p,sizeof(s),cudaMemcpyDeviceToHost,stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        if (s.error) throw std::runtime_error("WGS input or fragment limit error "+std::to_string(s.error));
        if (s.pending>MAX_TAIL) throw std::runtime_error("WGS pending tile limit exceeded");
        return s;
    }
    void batch(const Read* reads, int n, const uint8_t* data, const int64_t* offsets,
               cudaStream_t stream, bool final) {
        State s{carry,0,0,0,final ? 0xffffffffu : 0u};
        CUDA_OK(cudaMemcpyAsync(state.p,&s,sizeof(s),cudaMemcpyHostToDevice,stream));
        if (carry) {
            CUDA_OK(cudaMemcpyAsync(parts.p,pending_parts.p,carry*sizeof(Part),cudaMemcpyDeviceToDevice,stream));
            CUDA_OK(cudaMemcpyAsync(keys.p,pending_keys.p,carry*sizeof(U64),cudaMemcpyDeviceToDevice,stream));
        }
        if (n) {
            split<<<(n+255)/256,256,0,stream>>>(reads,n,data,offsets,nref,carry,state.p,pieces.p,keys.p,counts.p);
            s=snapshot(stream);
        }
        int m=s.count;
        if (!m) return;
        if (m>carry)
            materialize<<<(m-carry+7)/8,256,0,stream>>>(reads,data,m,carry,pieces.p,keys.p,parts.p,state.p);
        CUDA_OK(cudaMemsetAsync(buckets.p,255,HASH_SIZE*sizeof(int),stream));
        int blocks=(m+255)/256;
        group<<<blocks,256,0,stream>>>(m,buckets.p,parts.p,ids.p);
        masks<<<blocks,256,0,stream>>>(m,buckets.p,parts.p,keys.p,dup.p);
        size_t bytes=scratch_size;
        CUDA_OK(cub::DeviceRadixSort::SortPairs(scratch,bytes,keys.p,sorted.p,ids.p,order.p,m,0,64,stream));
        partition<<<blocks,256,0,stream>>>(m,sorted.p,starts.p,state.p);
        save<<<128,128,0,stream>>>(m,state.p,sorted.p,order.p,parts.p,pending_keys.p,pending_parts.p);
        s=snapshot(stream);
        carry=s.pending;
        if (s.tiles)
            count_tiles<<<std::min(s.tiles,4096),TILE,0,stream>>>(m,state.p,sorted.p,order.p,parts.p,
                dup.p,starts.p,ref,length,counts.p,overflow.p);
        CUDA_OK(cudaGetLastError());
    }
public:
    Engine(const std::vector<int64_t>& lengths, const char* d_ref, const int64_t*)
        : ref(d_ref), length(std::accumulate(lengths.begin(),lengths.end(),int64_t(0))),
          nref(int(lengths.size())) {
        if (length<=0 || length/TILE>=0xffffffffll)
            throw std::runtime_error("Reference outside WGS tile key range");
        CUDA_OK(cub::DeviceRadixSort::SortPairs(nullptr,scratch_size,keys.p,sorted.p,ids.p,order.p,MAX_PARTS));
        CUDA_OK(cudaMalloc(&scratch,scratch_size));
        CUDA_OK(cudaMemset(counts.p,0,STRIPES*NCOUNTS*sizeof(U64)));
        CUDA_OK(cudaMemset(overflow.p,0,sizeof(int)));
        territory<<<4096,256>>>(ref,length,counts.p);
        CUDA_OK(cudaGetLastError());
    }
    ~Engine() { cudaFree(scratch); }
    void process(const Read* reads, int n, const uint8_t* data, const char*,
                 const int64_t* offsets, cudaStream_t stream) {
        batch(reads,n,data,offsets,stream,false);
    }
    void finish(const std::string& prefix) {
        if (carry) batch(nullptr,0,nullptr,nullptr,nullptr,true);
        int excess;
        CUDA_OK(cudaMemcpy(&excess,overflow.p,sizeof(excess),cudaMemcpyDeviceToHost));
        if (excess) throw std::runtime_error("Picard locus accumulation cap of 100000 exceeded");
        std::vector<U64> all(STRIPES*NCOUNTS), sum(NCOUNTS);
        CUDA_OK(cudaMemcpy(all.data(),counts.p,all.size()*sizeof(U64),cudaMemcpyDeviceToHost));
        for (size_t j=0; j<all.size(); ++j) sum[j%NCOUNTS]+=all[j];
        for (int i : {0,BINS}) {
            U64 covered=std::accumulate(sum.begin()+i+1,sum.begin()+i+BINS,0ull);
            if (covered>sum[TERRITORY]) throw std::runtime_error("WGS territory mismatch");
            sum[i]=sum[TERRITORY]-covered;
        }
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(prefix+".wgs.counts");
        for (int i=0; i<TERRITORY; ++i) out<<sum[i]<<'\n';
        out.close();
    }
};
} // namespace wgs11
using Wgs = wgs11::Engine;
