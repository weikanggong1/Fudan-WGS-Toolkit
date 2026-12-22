// One coordinate-sorted BAM pass for WGS, alignment and insert metrics.
#include <cuda_runtime.h>
#include <htslib/sam.h>
#include <htslib/faidx.h>
#include <htslib/bgzf.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <iomanip>
#include <cmath>
static void check(bool ok,const char *message) {
    if (!ok) throw std::runtime_error(message);
}
static void cuda_check(cudaError_t e, const char* where) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(where)+": "+cudaGetErrorString(e));
}
#define CUDA_OK(expr) cuda_check((expr),#expr)
struct Read {
    int32_t tid,pos,mtid,mpos,isize,len;
    uint32_t flag,mapq,n_cigar,off,end,name_off,ordinal;
};
__device__ inline const uint32_t *cigar(const Read& r,const uint8_t *data) {
    return reinterpret_cast<const uint32_t*>(data+r.off);
}
__device__ inline char base(const Read& r,const uint8_t *data,int i) {
    const uint8_t x=data[r.off+4*r.n_cigar+(i>>1)];
    return "=ACMGRSVTWYHKDBN"[(i&1) ? x&15 : x>>4];
}
__device__ inline int qual(const Read& r,const uint8_t *data,int i) {
    return data[r.off+4*r.n_cigar+((r.len+1)>>1)+i];
}
__device__ inline const char *name(const Read& r,const uint8_t *data) {
    return reinterpret_cast<const char*>(data+r.name_off);
}
#include "multi.cuh"
#include "wgs.cuh"
namespace reader11 {
constexpr int capacity=262144;
constexpr size_t data_bytes=192U<<20;
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}
struct Slot {
    Read *reads;
    uint8_t *data;
    cudaEvent_t reusable;
    Slot() {
        CUDA_OK(cudaMallocHost(&reads,sizeof(Read)*capacity));
        CUDA_OK(cudaMallocHost(&data,data_bytes));
        CUDA_OK(cudaEventCreateWithFlags(&reusable,cudaEventDisableTiming));
    }
    ~Slot() {
        cudaEventDestroy(reusable);
        cudaFreeHost(data);
        cudaFreeHost(reads);
    }
};

int dispatch(const char *path,const char* fasta,const std::string& prefix,int threads,size_t limit) {
    auto start=Clock::now();
    int count=0;
    CUDA_OK(cudaGetDeviceCount(&count));
    check(count==1,"QC requires one visible CUDA device");
    CUDA_OK(cudaSetDevice(0));
    cudaDeviceProp device;
    CUDA_OK(cudaGetDeviceProperties(&device,0));
    size_t initial=0,total=0;
    CUDA_OK(cudaMemGetInfo(&initial,&total));
    std::unique_ptr<samFile,decltype(&hts_close)> input(sam_open(path,"rb"),hts_close);
    check(input && hts_get_format(input.get())->format==bam,"expected BAM");
    check(bgzf_check_EOF(input->fp.bgzf)==1,"missing BAM EOF");
    if (threads>2)
        check(hts_set_threads(input.get(),std::min(32,threads-2))==0,"BAM decoder threads");
    std::unique_ptr<sam_hdr_t,decltype(&sam_hdr_destroy)> hdr(sam_hdr_read(input.get()),sam_hdr_destroy);
    check(hdr && hdr->n_targets>0,"missing BAM sequence dictionary");
    std::unique_ptr<faidx_t,decltype(&fai_destroy)> fai(fai_load3(fasta,nullptr,nullptr,0),fai_destroy);
    check(fai && faidx_nseq(fai.get())==hdr->n_targets,"BAM and indexed reference dictionaries differ");
    std::vector<int64_t> lengths, offsets(1,0);
    for (int i=0;i<hdr->n_targets;++i) {
        const char* seq=hdr->target_name[i];
        const int64_t len=hdr->target_len[i];
        check(len>0 && len<=INT32_MAX && faidx_seq_len(fai.get(),seq)==len &&
              !std::strcmp(faidx_iseq(fai.get(),i),seq),"BAM/reference order or length mismatch");
        lengths.push_back(len);
        offsets.push_back(offsets.back()+len);
    }
    check(size_t(offsets.back())+(4ULL<<30)<=limit && initial>=limit,"insufficient GPU budget for QC");
    char* ref=nullptr;
    int64_t* starts=nullptr;
    CUDA_OK(cudaMalloc(&ref,offsets.back()));
    CUDA_OK(cudaMalloc(&starts,offsets.size()*sizeof(int64_t)));
    CUDA_OK(cudaMemcpy(starts,offsets.data(),offsets.size()*sizeof(int64_t),cudaMemcpyHostToDevice));
    for (int i=0;i<hdr->n_targets;++i) {
        int n=0;
        std::unique_ptr<char,decltype(&free)> bases(
            faidx_fetch_seq(fai.get(),hdr->target_name[i],0,int(lengths[i]-1),&n),free);
        check(bases && n==lengths[i],"truncated reference");
        for (int j=0;j<n;++j) {
            char &b=bases.get()[j];
            if (b>='a' && b<='z') b-=32;
        }
        CUDA_OK(cudaMemcpy(ref+offsets[i],bases.get(),n,cudaMemcpyHostToDevice));
    }
    fai.reset();
    cudaStream_t stream;
    CUDA_OK(cudaStreamCreate(&stream));
    Read *d_reads;
    uint8_t *d_data;
    CUDA_OK(cudaMalloc(&d_reads,sizeof(Read)*capacity));
    CUDA_OK(cudaMalloc(&d_data,data_bytes));
    Slot slots[2];
    Multi multi(lengths);
    Wgs wgs(lengths,ref,starts);
    CUDA_OK(cudaDeviceSynchronize());
    double setup=elapsed(start);
    std::unique_ptr<bam1_t,decltype(&bam_destroy1)> rec(bam_init1(),bam_destroy1);
    check(bool(rec),"BAM allocation failed");
    int32_t tid=-1,pos=-1;
    bool pending=false,eof=false,tail=false;
    uint64_t rows=0,batches=0,peak=0;
    while (!eof) {
        auto& slot=slots[batches%2];
        CUDA_OK(cudaEventSynchronize(slot.reusable));
        int n=0;
        size_t used=0;
        while (n<capacity) {
            if (!pending) {
                int rc=sam_read1(input.get(),hdr.get(),rec.get());
                if (rc==-1) {eof=true; break;}
                check(rc>=0,"BAM decode failure");
            }
            auto& c=rec->core;
            check(rec->l_data>0 && size_t(rec->l_data)<=data_bytes,"oversized or empty BAM record");
            if (used+rec->l_data>data_bytes) {pending=true;break;}
            pending=false;
            check(c.l_qseq>=0 && c.l_qname && !(c.l_qname%4) &&
                  c.l_qname+4ULL*c.n_cigar+(c.l_qseq+1ULL)/2+c.l_qseq<=size_t(rec->l_data) &&
                  !rec->data[c.l_qname-1],"invalid BAM record layout");
            check(c.tid>=-1 && c.tid<hdr->n_targets && c.mtid>=-1 && c.mtid<hdr->n_targets &&
                  c.isize>INT32_MIN && c.isize<=INT32_MAX,"invalid BAM coordinates");
            if (c.tid<0) tail=true;
            else {
                check(!tail && (c.tid>tid || (c.tid==tid && c.pos>=pos)) &&
                      c.pos>=0 && c.pos<lengths[c.tid],"expected coordinate-sorted BAM");
                tid=c.tid; pos=c.pos;
            }
            check((c.flag&BAM_FUNMAP) || (c.tid>=0 && c.n_cigar>0 &&
                  bam_endpos(rec.get())<=lengths[c.tid] && bam_cigar2qlen(c.n_cigar,bam_get_cigar(rec.get()))==c.l_qseq),
                  "invalid mapped CIGAR or reference overrun");
            uint32_t off=uint32_t(used),end=off+rec->l_data;
            slot.reads[n]={c.tid,int32_t(c.pos),c.mtid,int32_t(c.mpos),int32_t(c.isize),c.l_qseq,
                c.flag,c.qual,c.n_cigar,off+c.l_qname,end,off,uint32_t(n)};
            std::memcpy(slot.data+used,rec->data,rec->l_data);
            used=(end+3U)&~3U;
            ++n;
        }
        if (!n) break;
        CUDA_OK(cudaMemcpyAsync(d_reads,slot.reads,n*sizeof(Read),cudaMemcpyHostToDevice,stream));
        CUDA_OK(cudaMemcpyAsync(d_data,slot.data,used,cudaMemcpyHostToDevice,stream));
        CUDA_OK(cudaEventRecord(slot.reusable,stream));
        multi.process(d_reads,n,d_data,ref,starts,stream);
        wgs.process(d_reads,n,d_data,ref,starts,stream);
        CUDA_OK(cudaGetLastError());
        rows+=n; ++batches;
        if (batches==1 || batches%128==0) {
            size_t remaining;
            CUDA_OK(cudaMemGetInfo(&remaining,&total));
            peak=std::max(peak,uint64_t(initial>remaining ? initial-remaining : 0));
            std::cerr<<"qc records "<<rows<<" batches "<<batches<<" seconds "<<elapsed(start)<<std::endl;
        }
    }
    CUDA_OK(cudaStreamSynchronize(stream));
    check(rows>0 && hts_close(input.release())==0,"empty BAM or decoder close failure");
    double scan=elapsed(start)-setup;
    multi.finish(prefix);
    wgs.finish(prefix);
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaFree(d_data)); CUDA_OK(cudaFree(d_reads));
    CUDA_OK(cudaFree(starts)); CUDA_OK(cudaFree(ref));
    CUDA_OK(cudaStreamDestroy(stream));
    std::ofstream report(prefix+".reader.json");
    report<<"{\"bam_records\":"<<rows<<",\"cuda_batches\":"<<batches
          <<",\"reference_bases\":"<<offsets.back()<<",\"observed_free_bytes_delta\":"<<peak
          <<",\"setup_s\":"<<setup<<",\"scan_s\":"<<scan<<",\"native_s\":"<<elapsed(start)
          <<",\"gpu_uuid\":\"GPU-"<<std::hex<<std::setfill('0');
    for(int i=0;i<16;++i) {
        if(i==4||i==6||i==8||i==10) report<<"-";
        report<<std::setw(2)<<(int)(unsigned char)device.uuid.bytes[i];
    }
    report<<"\"}\n";
    report.close();
    check(bool(report),"cannot write QC receipt");
    return 0;
}
}

int main(int argc,char** argv) try {
    check(argc==6,"usage: reader bam reference raw-prefix threads limit-bytes");
    return reader11::dispatch(argv[1],argv[2],argv[3],std::stoi(argv[4]),std::stoull(argv[5]));
} catch(const std::exception& e) {
    std::cerr<<"QC failed: "<<e.what()<<std::endl;
    return 1;
}
