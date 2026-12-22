// Single-sample HC GVCF. Never filter on QUAL, GT alone, intervals or depth.
// The only records omitted are isolated, canonical, non-polymorphic blocks.
// All rows with a real alternate allele keep their complete original bytes.
#include <cuda_runtime.h>
#include <htslib/bgzf.h>
#include <htslib/kstring.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using u32 = std::uint32_t;
using u64 = std::uint64_t;
constexpr u32 batch = 32u << 20, max_rows = batch / 16;
enum Class : unsigned char { KEEP, REF, TIED_REF, CALL0, CALL1, CALL2, ERROR };
struct Call {
    u32 pos, last; // 'last' is END only for skipped reference blocks.
    unsigned short chrom_len;
    unsigned char code, gq;
    // Allele strings remain in the input buffer. Only the dosage and GQ
    // cross the device boundary, including for variable-length indels.
};
void check(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}
void gpu(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}
__device__ bool integer(const char *b, const char *e, u32 &x) {
    if (e <= b || e-b>10) return false;
    x=0;
    for (; b<e; ++b) {
        unsigned d=unsigned(*b-'0');
        if (d>9 || x>(2147483647u-d)/10) return false;
        x=x*10+d;
    }
    return true;
}
template<int n> __device__ bool eq(const char *b, const char *e, const char (&v)[n]) {
    if (e-b != n-1) return false;
    #pragma unroll
    for (int i=0; i<n-1; ++i) if (b[i]!=v[i]) return false;
    return true;
}
__device__ bool base(char v) { return v=='A'||v=='C'||v=='G'||v=='T'; }
__device__ bool pl(const char *p, const char *end, int need, u32 *x) {
    for (int i=0; i<need; ++i) {
        const char *q=p;
        while (q<end && *q!=',') ++q;
        u32 v;
        if (!integer(p,q,v) || ((q==end)!=(i==need-1))) return false;
        if (i<3) x[i]=v;
        if(q==end) return true;
        p=q+1;
    }
    return false;
}
__device__ bool field(const char *f, const char *fe, const char *&v, const char *&ve) {
    // Optional PGT, PID, PS, SB etc. can precede or follow PL.
    while (f<fe && v<ve) {
        const char *q=f, *w=v;
        while (q<fe && *q!=':') ++q;
        while (w<ve && *w!=':') ++w;
        if (eq(f,q,"PL")) { ve=w; return true; }
        if (q==fe || w==ve) return false;
        f=q+1; v=w+1;
    }
    return false;
}
__global__ void classify(const char *data, const u32 *off, u32 n, Call *out) {
    const u32 i=blockIdx.x*blockDim.x + threadIdx.x;
    if (i>=n) return;
    const char *s=data+off[i], *z=data+off[i+1]-1;
    Call &c=out[i];
    c.code=ERROR;
    if (z<=s || *z!='\n') return;
    if (z[-1]=='\r') --z;
    const char *b[10];
    int cols=1;
    b[0]=s;
    for (auto p=s; p<z; ++p) {
        if (!*p || *p=='\r') return;
        if (*p=='\t') {
            if (cols==10 || p==b[cols-1]) return;
            b[cols++]=p+1;
        }
    }
    if (cols!=10 || b[9]>=z || b[1]-s>65536 || *s=='#') return;
    u32 pos;
    if (!integer(b[1],b[2]-1,pos) || !pos) return;
    c.chrom_len=static_cast<unsigned short>(b[1]-s-1);
    c.pos=c.last=pos;
    c.code=KEEP;
    auto v=b[9], ve=z;
    u32 x[3];
    if (eq(b[4],b[5]-1,"<NON_REF>")) {
        const char *info=b[7], *end=b[8]-1;
        if (b[4]-b[3]!=2 || !(base(*b[3]) || *b[3]=='N') ||
            !eq(b[2],b[3]-1,".") || !eq(b[5],b[6]-1,".") || !eq(b[6],b[7]-1,".") ||
            end-info<5 || !eq(info,info+4,"END=") ||
            !eq(b[8],b[9]-1,"GT:DP:GQ:MIN_DP:PL") ||
            ve-v<4 || !eq(v,v+4,"0/0:")) return;
        u32 last;
        if (!integer(info+4,end,last) || last<pos) { c.code=ERROR; return; }
        v+=4;
        for(int k=0; k<3; ++k) {
            auto w=v;
            while (w<ve && *w!=':') ++w;
            u32 r;
            if (w==ve || !integer(v,w,r)) return;
            v=w+1;
        }
        if (!pl(v,ve,3,x) || x[0]!=0) return;
        c.last=last;
        c.code=(x[1] && x[2]) ? REF : TIED_REF;
        return;
    }
    // One concrete ALT followed by <NON_REF>. Leave symbolic, spanning,
    // multi-allelic and ambiguous sequence alleles with the original engine.
    if (b[5]-b[4]<12 || !eq(b[5]-11,b[5]-1,",<NON_REF>")) return;
    for (auto p=b[3]; p<b[4]-1; ++p) if (!base(*p)) return;
    for (auto p=b[4]; p<b[5]-11; ++p) if (!base(*p)) return;
    if (b[4]-b[3]==2 && b[5]-b[4]==12 && *b[3]==*b[4]) return;
    if (!field(b[8],b[9]-1,v,ve) || !pl(v,ve,6,x)) return;
    // Drop the three likelihoods involving <NON_REF> in PL order.
    // For an untied diploid call the two real alleles produce 00, 01, 11.
    const unsigned best=x[0]<x[1] ? (x[0]<x[2] ? 0:2) : (x[1]<x[2] ? 1:2);
    const u32 second=min(x[(best+1)%3],x[(best+2)%3]);
    if (second==x[best]) return;
    c.code=static_cast<unsigned char>(CALL0+best);
    c.gq=static_cast<unsigned char>(min(99u,second-x[best]));
}

struct Entry { u32 rank, length, shard; };
struct Device {
    char *raw=nullptr;
    u32 *starts=nullptr;
    Call *calls=nullptr;
    Device() {
        gpu(cudaMalloc(&raw,batch));
        gpu(cudaMalloc(&starts,sizeof(u32)*(max_rows+1)));
        gpu(cudaMalloc(&calls,sizeof(Call)*max_rows));
    }
    ~Device() { cudaFree(raw); cudaFree(starts); cudaFree(calls); }
};
struct Sink {
    std::ofstream vcf, guesses;
    u64 rows=0;
    void open(const std::string &prefix, const std::string &header) {
        vcf.exceptions(std::ios::badbit|std::ios::failbit);
        guesses.exceptions(std::ios::badbit|std::ios::failbit);
        vcf.open(prefix+".g.vcf"); guesses.open(prefix+".calls");
        vcf << header;
    }
};
std::string header(BGZF *g) {
    kstring_t line=KS_INITIALIZE;
    std::string h;
    bool gt=false, nonref=false;
    while (bgzf_getline(g,'\n',&line)>=0) {
        std::string v(line.s,line.l);
        check(!v.empty() && v[0]=='#',"Invalid GVCF header");
        h+=v; h+='\n';
        if (v.find("##FORMAT=<ID=GT,")==0) gt=true;
        if (v.find("##ALT=<ID=NON_REF,")==0) nonref=true;
        if (v.find("#CHROM")==0) {
            free(line.s);
            check(gt && nonref && std::count(v.begin(),v.end(),'\t')==9 &&
                  v.find("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t")==0,
                  "Expected a single-sample HC GVCF");
            return h;
        }
        check(h.size()<(64u<<20),"GVCF header exceeds limit");
    }
    throw std::runtime_error("Missing GVCF sample header");
}

void run(const char *input, const char *plan, const std::string &directory, int threads, const char *uuid) {
    int devices;
    gpu(cudaGetDeviceCount(&devices));
    check(devices==1,"Require one visible CUDA device");
    cudaDeviceProp prop{};
    gpu(cudaGetDeviceProperties(&prop,0));
    std::string observed="GPU-";
    for (int i=0;i<16;++i) {
        char token[3];
        std::snprintf(token,sizeof(token),"%02x",static_cast<unsigned char>(prop.uuid.bytes[i]));
        if(i==4 || i==6 || i==8 || i==10) observed+='-';
        observed+=token;
    }
    check(observed==uuid,"Unexpected visible GPU");
    Device device;
    std::ifstream config(plan);
    std::unordered_map<std::string,Entry> dict;
    std::string key;
    u32 len, group, groups=0;
    while (config >> key >> len >> group) {
        check(len && group<=groups && group<32,"Invalid dictionary");
        check(dict.emplace(key,Entry{static_cast<u32>(dict.size()),len,group}).second,"Duplicate contig");
        groups=group+1;
    }
    check(config.eof() && !dict.empty(),"Missing or invalid dictionary");
    BGZF *g=bgzf_open(input,"r");
    check(g && bgzf_compression(g)==2 && bgzf_check_EOF(g)==1,"Missing BGZF EOF");
    if (threads>1) check(!bgzf_mt(g,threads-1,128),"BGZF pool failed");
    const auto h=header(g);
    std::vector<Sink> sinks(groups);
    for (u32 k=0; k<groups; ++k) sinks[k].open(directory+"/"+std::to_string(k),h);

    std::vector<char> data(batch);
    std::vector<u32> starts(max_rows+1);
    std::vector<Call> calls(max_rows);
    std::array<u64,ERROR> counts{};
    std::string chrom;
    Entry current{};
    u32 previous=0, carry=0;
    u64 total=0;
    while (true) {
        const auto got=bgzf_read(g,data.data()+carry,batch-carry);
        check(got>=0,"BGZF input or CRC failure");
        if (got==0) { check(!carry,"Missing final newline"); break; }
        const u32 width=carry+static_cast<u32>(got);
        u32 n=0, bytes=0;
        while (bytes<width) {
            auto end=static_cast<const char *>(std::memchr(data.data()+bytes,'\n',width-bytes));
            if (!end) break;
            check(n<max_rows,"Malformed GVCF row density");
            bytes=starts[++n]=static_cast<u32>(end-data.data()+1);
        }
        check(bytes>0,"GVCF row exceeds batch limit");
        gpu(cudaMemcpy(device.raw,data.data(),bytes,cudaMemcpyHostToDevice));
        gpu(cudaMemcpy(device.starts,starts.data(),(n+1)*sizeof(u32),cudaMemcpyHostToDevice));
        classify<<<(n+127)/128,128>>>(device.raw,device.starts,n,device.calls);
        gpu(cudaGetLastError());
        gpu(cudaMemcpy(calls.data(),device.calls,n*sizeof(Call),cudaMemcpyDeviceToHost));
        for (u32 i=0;i<n;++i) {
            const auto &c=calls[i];
            check(c.code<ERROR,"Malformed GVCF body");
            const char *p=data.data()+starts[i];
            if (c.chrom_len!=chrom.size() || std::memcmp(chrom.data(),p,c.chrom_len)) {
                chrom.assign(p,c.chrom_len);
                const auto entry=dict.find(chrom);
                check(entry!=dict.end() && (!previous || entry->second.rank>current.rank),"Invalid GVCF contig order");
                current=entry->second;
                previous=0;
            }
            check(c.pos>previous && c.last<=current.length,"Duplicate GVCF start, overlapping block or invalid coordinate");
            previous=c.last; ++counts[c.code];
            if (c.code==REF || c.code==TIED_REF) continue;
            auto &sink=sinks[current.shard];
            sink.vcf.write(p,starts[i+1]-starts[i]); ++sink.rows;
            if (c.code>=CALL0) {
                const char* end=data.data()+starts[i+1];
                const char* ref=p;
                for (int j=0;j<3;++j) {
                    ref=std::find(ref,end,'\t');
                    check(ref!=end,"Missing allele fields");
                    ++ref;
                }
                const char* comma=std::find(ref,end,',');
                check(comma!=end,"Missing NON_REF separator");
                sink.guesses << current.rank << '\t' << c.pos << '\t';
                sink.guesses.write(ref,comma-ref);
                sink.guesses << '\t' << int(c.code-CALL0) << '\t' << int(c.gq) << '\n';
            }
        }
        total+=n;
        carry=width-bytes;
        std::memmove(data.data(),data.data()+bytes,carry);
    }
    check(!bgzf_close(g) && total,"Empty or unreadable GVCF");
    std::cout << "{\"input_rows\":" << total << ",\"ref_unique\":" << counts[REF]
              << ",\"ref_tied\":" << counts[TIED_REF] << ",\"other_kept\":" << counts[KEEP]
              << ",\"biallelic_dosages\":[" << counts[CALL0] << "," << counts[CALL1] << "," << counts[CALL2]
              << "],\"shard_rows\":[";
    for (u32 k=0;k<groups;++k) {
        sinks[k].vcf.close(); sinks[k].guesses.close();
        if (k) std::cout << ',';
        std::cout << sinks[k].rows;
    }
    std::cout << "]}\n";
}
} // namespace

int main(int argc,char **argv) {
    try {
        check(argc==6,"Expected GVCF, plan, private directory, threads, CUDA UUID");
        run(argv[1],argv[2],argv[3],std::stoi(argv[4]),argv[5]);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
