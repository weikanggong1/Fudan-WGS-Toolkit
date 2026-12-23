// Single-device BAM/CRAM base quality recalibration. Model layout is defined
// by _preprocessing_bqsr_cuda.py. Each warp processes one variable-length read.
#include <cuda_runtime.h>
#include <htslib/sam.h>
#include <htslib/faidx.h>
#include <strings.h>
#include <cstdlib>
#include <htslib/thread_pool.h>
#include <algorithm>
#include <chrono>
#include <future>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using u8 = unsigned char;
using u32 = uint32_t;
using u64 = unsigned long long;
using Clock = std::chrono::steady_clock;
constexpr size_t MiB = 1u << 20;
void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
void ck(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
std::string uuid_string(cudaUUID_t id) {
    std::string out("GPU-");
    const char* hex = "0123456789abcdef";
    for (int i=0;i<16;++i) {
        if (i==4 || i==6 || i==8 || i==10) out+='-';
        unsigned b=static_cast<u8>(id.bytes[i]);
        out+=hex[b>>4];out+=hex[b&15];
    }
    return out;
}

struct Model {
    u32 cycle,context,tail,stride;
};
struct Read {
    u32 bases,qualities,n,row,flags;
};
struct Counters {
    u64 applied,changed;
    u32 invalid;
};

__device__ __forceinline__ int nucleotide(const u8* packed,int i) {
    const unsigned code = (packed[i/2] >> ((i&1)?0:4)) & 15;
    switch(code) {
        case 1:return 0;
        case 2:return 1;
        case 4:return 2;
        case 8:return 3;
        case 15:return -1;
        default:return -2;
    }
}

// Use the original sequence order, reversing and complementing the stored
// bases on reverse alignments. Low-quality flanks only mask context. Quality
// scores below 6 pass through, regardless of the recalibration table.
__global__ void apply_model(Model model,const int8_t* table,const Read* reads,
                            const u8* bases,u8* qs,u32 count,Counters* counters) {
    const unsigned warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    const unsigned lane=threadIdx.x&31;
    if (warp>=count) return;
    const Read r=reads[warp];
    const u8* sequence=bases+r.bases;
    u8* quality=qs+r.qualities;
    const int n=r.n;
    const bool reverse=(r.flags&BAM_FREVERSE)!=0;
    const bool second=(r.flags&(BAM_FPAIRED|BAM_FREAD2))==(BAM_FPAIRED|BAM_FREAD2);
    int left=n,right=-1;
    constexpr unsigned all=0xffffffffu;
    for (int k=0;k<n;k+=32) {
        const int i=k+lane;
        const unsigned active=__ballot_sync(all,i<n && quality[i]>model.tail);
        if (active) {
            left=min(left,k+__ffs(active)-1);
            right=k+31-__clz(active);
        }
    }
    __syncwarp();
    unsigned applied=0,changed=0,invalid=0;
    for (int i=lane;i<n;i+=32) {
        const unsigned q=quality[i];
        if (q>93 || nucleotide(sequence,i)<-1) {invalid=1;continue;}
        if (q<6) continue;
        const int8_t* row=table+r.row+q*model.stride;
        const unsigned cycle=(reverse?n-i:i+1)+(second?model.cycle:0u);
        int pred=int(row[0])+int(row[cycle]);
        int context=0;
        for (int j=int(model.context)-1;j>=0;--j) {
            const int at=reverse?i+j:i-j;
            if (at<left || at>right) {context=-1;break;}
            const int symbol=nucleotide(sequence,at);
            if (symbol<0) {context=-1;break;}
            context=(context<<2)+(reverse?3-symbol:symbol);
        }
        if (context>=0) pred+=int(row[1+model.cycle*2+context]);
        const unsigned calibrated=max(1,min(93,pred));
        quality[i]=calibrated;
        applied++;
        changed+=(q!=calibrated);
    }
    for (int s=16;s;s>>=1) {
        applied+=__shfl_down_sync(all,applied,s);
        changed+=__shfl_down_sync(all,changed,s);
    }
    invalid=__any_sync(all,invalid);
    if (!lane) {
        atomicAdd(&counters->applied,u64(applied));
        atomicAdd(&counters->changed,u64(changed));
        if (invalid) atomicExch(&counters->invalid,1u);
    }
}

template<class T> struct Device {
    T* p=nullptr;
    explicit Device(size_t n) {ck(cudaMalloc(&p,n*sizeof(T)));}
    Device(const Device&)=delete;
    ~Device(){cudaFree(p);}
};

struct Parameters {
    Model model{};
    std::unordered_map<std::string,u32> groups;
    std::vector<int8_t> lut;
    explicit Parameters(const char* filename) {
        std::ifstream f(filename,std::ios::binary);
        f.exceptions(std::ios::failbit|std::ios::badbit);
        auto read_u32=[&](){u32 x;f.read(reinterpret_cast<char*>(&x),4);return x;};
        const u32 n=read_u32();
        model.cycle=read_u32();model.context=read_u32();model.tail=read_u32();
        const u32 bytes=read_u32();
        require(model.cycle>=1 && model.cycle<=4096 && model.context>=1 &&
                model.context<=5 && model.tail<6,"Invalid BQSR dimensions");
        model.stride=1+2*model.cycle+(1u<<(model.context*2));
        require(n && bytes==size_t(model.stride)*94*n && bytes<=128*MiB,"Invalid model size");
        for (u32 i=0;i<n;++i) {
            u32 len=read_u32();require(len && len<65536,"Bad group name");
            std::string s(len,'\0');f.read(s.data(),len);
            require(groups.emplace(s,i*94*model.stride).second,"Duplicate read group");
        }
        lut.resize(bytes);f.read(reinterpret_cast<char*>(lut.data()),bytes);
    }
};

struct Batch {
    size_t capacity,workspace;
    Model model;
    std::vector<bam1_t*> records;
    std::vector<Read> desc;
    std::vector<u8> bases,quality;
    Device<int8_t> lut;
    Device<Read> metadata;
    Device<u8> packed,qs;
    Device<Counters> audit;
    u64 count=0,letters=0,calls=0;
    double gpu_ms=0;
    cudaEvent_t start,stop;
    static constexpr size_t reads=65536;
    static size_t max_bases(size_t budget,size_t table) {
        const auto fixed=reads*sizeof(Read)+sizeof(Counters)+table;
        require(budget>fixed+2*MiB,"Not enough device memory for the model");
        return std::min(32*MiB,(budget-fixed)/2);
    }
    Batch(const Parameters& p,size_t budget):
        capacity(max_bases(budget,p.lut.size())),
        workspace(2*capacity+reads*sizeof(Read)+sizeof(Counters)+p.lut.size()),
        model(p.model),lut(p.lut.size()),metadata(reads),packed(capacity),qs(capacity),audit(1) {
        ck(cudaMemcpy(lut.p,p.lut.data(),p.lut.size(),cudaMemcpyHostToDevice));
        ck(cudaMemset(audit.p,0,sizeof(Counters)));
        ck(cudaEventCreate(&start));ck(cudaEventCreate(&stop));
        desc.reserve(reads);quality.reserve(capacity);bases.reserve(capacity);
    }
    ~Batch() {
        for(auto* b:records) bam_destroy1(b);
        cudaEventDestroy(start);cudaEventDestroy(stop);
    }
    bam1_t* next() {
        if(desc.size()==records.size()) {
            auto* b=bam_init1(); require(b,"Cannot allocate BAM record");
            records.push_back(b);
        }
        return records[desc.size()];
    }
    void append(bam1_t* b,u32 model_offset) {
        require(b->core.l_qseq>0 && u32(b->core.l_qseq)<=model.cycle,
                "Empty read or length exceeds maximum cycle");
        const u32 n=b->core.l_qseq;
        desc.push_back({u32(bases.size()),u32(quality.size()),n,model_offset,b->core.flag});
        auto* seq=bam_get_seq(b);auto* q=bam_get_qual(b);
        bases.insert(bases.end(),seq,seq+(n+1)/2);
        quality.insert(quality.end(),q,q+n);
    }
    bool full() const {
        return desc.size()>=reads || quality.size()+model.cycle>capacity;
    }
    void flush(samFile* output,sam_hdr_t* hdr) {
        if (desc.empty()) return;
        ck(cudaMemcpy(metadata.p,desc.data(),desc.size()*sizeof(Read),cudaMemcpyHostToDevice));
        ck(cudaMemcpy(packed.p,bases.data(),bases.size(),cudaMemcpyHostToDevice));
        ck(cudaMemcpy(qs.p,quality.data(),quality.size(),cudaMemcpyHostToDevice));
        ck(cudaEventRecord(start));
        apply_model<<<(desc.size()+7)/8,256>>>(model,lut.p,metadata.p,packed.p,qs.p,desc.size(),audit.p);
        ck(cudaGetLastError());ck(cudaEventRecord(stop));
        ck(cudaMemcpy(quality.data(),qs.p,quality.size(),cudaMemcpyDeviceToHost));
        float ms;ck(cudaEventElapsedTime(&ms,start,stop));gpu_ms+=ms;
        Counters c=stats();require(!c.invalid,"Expected ACGTN sequence and valid 0..93 Phred base qualities");
        ++calls;letters+=quality.size();count+=desc.size();
        for(size_t i=0;i<desc.size();++i) {
            auto* b=records[i];
            memcpy(bam_get_qual(b),quality.data()+desc[i].qualities,desc[i].n);
            // HTSJDK BAMRecordCodec leaves bin at zero for SAM POS 0.
            // HTSlib uses 4680 there. An unmapped mate can still have a position.
            if (b->core.pos == -1) b->core.bin = 0;
            require(sam_write1(output,hdr,b)>=0,"BAM write failed");
        }
        bases.clear();quality.clear();desc.clear();
    }
    Counters stats() const {
        Counters c;ck(cudaMemcpy(&c,audit.p,sizeof(c),cudaMemcpyDeviceToHost));return c;
    }
};

// HTSJDK emits modified records in the order of the unsigned little-endian
// BAM tag code. Preserve other values, omit the two indel-quality tags and
// leave already ordered records in place. This also avoids repeated RG/BI/BD
// scans on every read.
// Compute the MD/NM tag visibility of reference-backed CRAM for BWA-MEM.
// Only elide tags that the encoder can regenerate. Non-reproducible tags
// must survive, even for alignments that cover ambiguous reference bases.
class ReferenceTags {
    std::unique_ptr<faidx_t,decltype(&fai_destroy)> index{nullptr,fai_destroy};
    std::unique_ptr<char,decltype(&std::free)> ref{nullptr,std::free};
    std::string md;
    std::vector<int64_t> contig_start, amb_start, amb_end;
    int tid=-1;
    int64_t first=0,limit=0;
    void bind(const sam_hdr_t* header,int id,int64_t start,int64_t stop){
        require(id>=0 && id<header->n_targets && start>=0 && stop>start &&
                stop<=header->target_len[id],"Alignment outside reference");
        if(id==tid && start>=first && stop<=limit)return;
        first=start;
        limit=std::min(int64_t(header->target_len[id]),std::max(stop,first+int64_t(65536)));
        int got=0;
        require(limit<=INT32_MAX,"Unsupported reference coordinate");
        ref.reset(faidx_fetch_seq(index.get(),header->target_name[id],int(first),int(limit-1),&got));
        require(ref && got==limit-first,"Reference bases unavailable");
        char *data=ref.get();
        for(int j=0;j<got;++j) if(data[j]>='a' && data[j]<='z')data[j]-=32;
        tid=id;
    }
public:
    u64 stripped_md=0,stripped_nm=0,retained_md=0,retained_nm=0;
    // For BWA-MEM with the matched index, only ambiguous positions can
    // differ between the packed BWA reference and the original FASTA.
    ReferenceTags(const char* fa,const sam_hdr_t* hdr,const char* ambiguity){
        if(ambiguity){
            std::ifstream file(ambiguity);
            int64_t length=0,contigs=0,n=0;
            require(bool(file>>length>>contigs>>n) && contigs==hdr->n_targets && n>=0 && n<=length,
                    "Invalid BWA ambiguity axis");
            int64_t total=0;
            for(int i=0;i<hdr->n_targets;++i){
                contig_start.push_back(total);
                total+=hdr->target_len[i];
            }
            require(total==length,"BWA and BAM reference lengths differ");
            for(int64_t i=0;i<n;++i){
                int64_t pos,len;
                std::string symbol;
                require(bool(file>>pos>>len>>symbol) && pos>=0 && len>0 && len<=length && pos<=length-len &&
                        (amb_end.empty() || pos>=amb_end.back()),"Malformed BWA ambiguity record");
                amb_start.push_back(pos);amb_end.push_back(pos+len);
            }
            std::string extra;
            require(!(file>>extra),"Extra BWA ambiguity record");
        }
        index.reset(fai_load3(fa,nullptr,nullptr,0));
        require(bool(index),"Missing FASTA index for canonical BAM projection");
    }
    unsigned drops(const bam1_t* b,const sam_hdr_t* hdr){
        if((b->core.flag&BAM_FUNMAP) || !b->core.l_qseq)return 0;
        const auto nm_tag=bam_aux_get(b,"NM"), md_tag=bam_aux_get(b,"MD");
        if(!nm_tag && !md_tag)return 0;
        const char* value=md_tag?bam_aux2Z(md_tag):nullptr;
        require(!md_tag || value,"Malformed BWA MD tag");
        if(!contig_start.empty()){
            const int tid=b->core.tid;
            auto endpos=bam_endpos(b);
            require(tid>=0 && tid<hdr->n_targets && b->core.pos>=0 &&
                    endpos<=hdr->target_len[tid],"Invalid reference interval");
            auto key=contig_start[tid];
            size_t k=std::upper_bound(amb_end.begin(),amb_end.end(),key+b->core.pos)-amb_end.begin();
            if(k>=amb_start.size() || amb_start[k]>=key+endpos) {
                stripped_md+=bool(md_tag);stripped_nm+=bool(nm_tag);
                return (nm_tag?1:0)|(md_tag?2:0);
            }
        }
        bind(hdr,b->core.tid,b->core.pos,bam_endpos(b));
        const char* bases=ref.get()+(b->core.pos-first);
        const auto seq=bam_get_seq(b);
        const auto cig=bam_get_cigar(b);
        int64_t r=0,q=0,run=0,nm=0;
        bool literal=false;
        md.clear();
        const int64_t n=b->core.l_qseq;
        for(u32 j=0;j<b->core.n_cigar;++j){
            int len=bam_cigar_oplen(cig[j]);
            switch(bam_cigar_op(cig[j])){
            case BAM_CMATCH:
            case BAM_CEQUAL:
            case BAM_CDIFF:
                require(q+len<=n && r+len<=limit-b->core.pos,"Invalid aligned read span");
                for(int i=0;i<len;++i){
                    char x=seq_nt16_str[bam_seqi(seq,q+i)],y=bases[r+i];
                    if(x==y) { ++run;literal|=(x=='N'); }
                    else { md+=std::to_string(run);md+=y;run=0;++nm; }
                }
                q+=len;r+=len;break;
            case BAM_CDEL:
                require(r+len<=limit-b->core.pos,"Invalid deletion span");
                md+=std::to_string(run);md+='^';md.append(bases+r,len);run=0;
                nm+=len;r+=len;break;
            case BAM_CINS: q+=len;nm+=len;break;
            case BAM_CSOFT_CLIP:q+=len;break;
            case BAM_CHARD_CLIP:case BAM_CPAD:break;
            case BAM_CREF_SKIP:r+=len;break;
            default:throw std::runtime_error("Unsupported CIGAR operation");
            }
        }
        require(q==n,"Invalid CIGAR length");
        md+=std::to_string(run);
        unsigned result=0;
        if(nm_tag) {
            if(!literal && bam_aux2i(nm_tag)==nm) {++stripped_nm;result|=1;}
            else ++retained_nm;
        }
        if(md_tag) {
            if(!literal && !strcasecmp(md.c_str(),value)) {++stripped_md;result|=2;}
            else ++retained_md;
        }
        return result;
    }
};

struct Aux {
    struct Field {unsigned key;const u8* start;size_t len;};
    std::vector<Field> fields;
    std::vector<u8> reordered;
    static unsigned width(u8 type) {
        switch(type) {
            case 'C':case 'c':return 1;
            case 'S':case 's':return 2;
            case 'I':case 'i':case 'f':return 4;
            default:throw std::runtime_error("Unsupported numeric BAM tag type");
        }
    }
    static constexpr unsigned tag(char a,char b){return u8(a)+(unsigned(u8(b))<<8);}
    u32 normalize(bam1_t* b,const std::unordered_map<std::string,u32>& groups,unsigned skip) {
        fields.clear();
        auto* start=bam_get_aux(b);
        const u8* end=b->data+b->l_data;
        const u8* pos=start;
        bool ordered=true,drop=false;
        u32 group=UINT32_MAX;
        while(pos<end) {
            require(end-pos>=3,"Truncated BAM tag");
            const u8* field=pos;
            const auto key=tag(pos[0],pos[1]);
            const u8 type=pos[2];
            pos+=3;
            if (type=='Z') {
                auto* zero=static_cast<const u8*>(memchr(pos,0,end-pos));
                require(zero,"Unterminated string in BAM tag");
                if (key==tag('R','G')) {
                    auto it=groups.find(reinterpret_cast<const char*>(pos));
                    require(it!=groups.end(),"Read group absent from recalibration table");
                    group=it->second;
                }
                pos=zero+1;
            } else {
                size_t len=0;
                if (type=='B') {
                    require(end-pos>=5,"Truncated array in BAM tag");
                    u32 elements;memcpy(&elements,pos+1,sizeof(elements));
                    len=5+size_t(elements)*width(pos[0]);
                } else len=type=='A'?1:width(type);
                require(len<=size_t(end-pos),"Truncated BAM tag data");
                pos+=len;
            }
            if(key==tag('B','I') || key==tag('B','D') ||
               ((skip&1) && key==tag('N','M')) || ((skip&2) && key==tag('M','D'))) {drop=true;continue;}
            if (!fields.empty() && fields.back().key>=key) ordered=false;
            if ((type=='C' && field[3]<128) || (type=='S' && !(field[4]&128))
                || (type=='I' && !(field[6]&128))) ordered=false;
            fields.push_back({key,field,size_t(pos-field)});
        }
        require(group!=UINT32_MAX,"Expected an RG:Z tag");
        if (!ordered) {
            std::sort(fields.begin(),fields.end(),[](const Field& l,const Field& r){return l.key<r.key;});
            for (size_t i=1;i<fields.size();++i)
                require(fields[i-1].key!=fields[i].key,"Duplicate auxiliary tag");
        }
        if (!ordered || drop) {
            reordered.resize(end-start);size_t written=0;
            for (const auto& f:fields) {
                memcpy(reordered.data()+written,f.start,f.len);
                // HTSJDK picks the signed encoding for small positive tags.
                auto* tagout=reordered.data()+written;
                if ((tagout[2]=='C' || tagout[2]=='S' || tagout[2]=='I') &&
                    !(tagout[f.len-1]&128)) tagout[2]+=32;
                written+=f.len;
            }
            memcpy(start,reordered.data(),written);
            b->l_data=int((start-b->data)+written);
        }
        return group;
    }
};

// Accommodate independent reference caches and preserve physical BAM order.
// The only GPU consumer owns the output writer and its coordinate index.
struct Block {
    static constexpr size_t cap=32768;
    std::vector<bam1_t*> reads;
    std::vector<u32> offsets;
    ReferenceTags tags;
    Aux aux;
    std::future<void> ready;
    size_t n=0;
    Block(const char* ref,sam_hdr_t* h,const char* amb):reads(cap,nullptr),offsets(cap),tags(ref,h,amb) {}
    ~Block(){if(ready.valid())ready.wait();for(auto* b:reads)if(b)bam_destroy1(b);}
    void consume(Batch& batch,samFile* out,sam_hdr_t* hdr) {
        if(!ready.valid())return;
        ready.get();
        for(size_t i=0;i<n;++i) {
            auto* b=batch.next();
            std::swap(*b,*reads[i]);
            batch.append(b,offsets[i]);
            if(batch.full())batch.flush(out,hdr);
        }
        n=0;
    }
};
void ordered_apply(samFile* in,samFile* out,sam_hdr_t* hdr,const char* ref,const char* amb,
                   const std::unordered_map<std::string,u32>& groups,Batch& batch,
                   ReferenceTags& totals,int workers) {
    std::unique_ptr<sam_hdr_t,decltype(&sam_hdr_destroy)> readerHeader(sam_hdr_dup(hdr),sam_hdr_destroy);
    require(bool(readerHeader),"Cannot copy BAM header");
    std::vector<std::unique_ptr<Block>> blocks;
    for(int i=0;i<workers;++i)blocks.emplace_back(new Block(ref,hdr,amb));
    // One separate producer performs all input I/O. Its buffer cannot be
    // reused until its normalization future and preceding GPU writes finish.
    auto produce=[&](Block* q) {
        for(q->n=0;q->n<Block::cap;++q->n) {
            auto& b=q->reads[q->n];
            if(!b)b=bam_init1();
            require(b!=nullptr,"Record allocation failed");
            int rc=sam_read1(in,readerHeader.get(),b);
            if(rc<0) {require(rc==-1,"BAM decode failed");break;}
        }
        if(q->n)q->ready=std::async(std::launch::async,[q,&groups,hdr] {
            for(size_t i=0;i<q->n;++i) {
                auto* b=q->reads[i];
                q->offsets[i]=q->aux.normalize(b,groups,q->tags.drops(b,hdr));
            }
        });
        return q->n==Block::cap;
    };
    size_t submitted=0,consumed=0;
    bool more=true;
    while(more) {
        auto* q=blocks[submitted%workers].get();
        require(!q->ready.valid(),"BAM block order changed");
        auto future=std::async(std::launch::async,produce,q);
        if(submitted-consumed==size_t(workers-1)) {
            blocks[consumed%workers]->consume(batch,out,hdr);
            ++consumed;
        }
        more=future.get();
        if(q->n)++submitted;
    }
    for(;consumed<submitted;++consumed)blocks[consumed%workers]->consume(batch,out,hdr);
    for(auto& q:blocks) {
        totals.stripped_md+=q->tags.stripped_md;totals.stripped_nm+=q->tags.stripped_nm;
        totals.retained_md+=q->tags.retained_md;totals.retained_nm+=q->tags.retained_nm;
    }
}

void execute(char** argv,bool direct,const char* amb,bool stream) {
    const auto begin=Clock::now();
    const int threads=std::stoi(argv[5]);
    const int memory=std::stoi(argv[6]);
    require(threads>=1 && threads<=256 && memory>=8 && memory<=18432,"Wrong CPU or memory budget");
    cudaDeviceProp device{};
    ck(cudaGetDeviceProperties(&device,0));
    std::string id=uuid_string(device.uuid);
    require(id==argv[7],"Unexpected visible BQSR GPU");
    ck(cudaSetDevice(0));
    Parameters p(argv[3]);
    Batch batch(p,size_t(memory)*MiB);
    const int lanes=stream?std::min(6,threads/4):0;
    require(!stream || (direct && amb && threads>=8),"BAM streaming requires 8+ threads, projection and a reference mask");
    int io=threads-1-(stream?lanes+1:0);
    std::unique_ptr<hts_tpool,decltype(&hts_tpool_destroy)> pool(
        io>0?hts_tpool_init(io):nullptr,hts_tpool_destroy);
    require(threads==1 || pool,"Cannot create BAM I/O thread pool");
    htsThreadPool tp{pool.get(),0};
    using File=std::unique_ptr<htsFile,decltype(&hts_close)>;
    File input(hts_open(argv[1],"r"),hts_close);
    require(input && (input->format.format==bam || input->format.format==cram),
            "Expected BAM or CRAM input");
    const bool is_cram=input->format.format==cram;
    require(hts_check_EOF(input.get())==1,"Missing BAM/CRAM EOF marker");
    if (is_cram) {
        require(!hts_set_fai_filename(input.get(),argv[2]),"Cannot bind CRAM reference");
        require(!hts_set_opt(input.get(),CRAM_OPT_DECODE_MD,0),"Cannot configure CRAM tag decoding");
    }
    std::string index_path=std::string(argv[4])+".bai";
    File output(hts_open(argv[4],"wb1"),hts_close);
    require(bool(output),"Cannot create BAM output");
    if (pool) {
        require(!hts_set_thread_pool(input.get(),&tp) && !hts_set_thread_pool(output.get(),&tp),
                "Cannot assign shared HTS thread pool");
    }
    std::unique_ptr<sam_hdr_t,decltype(&sam_hdr_destroy)> header(sam_hdr_read(input.get()),sam_hdr_destroy);
    auto* hdr=header.get();
    require(hdr,"Invalid BAM/CRAM header");
    std::unordered_map<std::string,u32> by_id;
    const int ng=sam_hdr_count_lines(hdr,"RG");
    for (int i=0;i<ng;++i) {
        const char* code=sam_hdr_line_name(hdr,"RG",i);require(code,"Missing read group ID");
        kstring_t pu{0,0,nullptr};
        int rc=sam_hdr_find_tag_pos(hdr,"RG",i,"PU",&pu);
        require(rc>=-1,"Cannot inspect read group platform unit");
        std::string key=rc==0?pu.s:code;
        free(pu.s);
        auto it=p.groups.find(key);
        if(it!=p.groups.end()) by_id.emplace(code,it->second);
    }
    require(!by_id.empty(),"No BAM read groups match the recalibration table");
    require(!sam_hdr_write(output.get(),hdr),"Cannot write BAM header");
    int rc;
    Aux aux;
    require(!direct || !is_cram,"Direct mode expects marked BAM");
    std::unique_ptr<ReferenceTags> tags;
    if(direct)tags.reset(new ReferenceTags(argv[2],hdr,amb));
    if(stream) {
        require(sam_idx_init(output.get(),hdr,0,index_path.c_str())==0,"Cannot create output BAI");
        ordered_apply(input.get(),output.get(),hdr,argv[2],amb,by_id,batch,*tags,lanes);
        rc=-1;
    } else for(;;) {
        auto* b=batch.next();
        rc=sam_read1(input.get(),hdr,b);
        if (rc<0) break;
        batch.append(b,aux.normalize(b,by_id,direct?tags->drops(b,hdr):0));
        if (batch.full()) batch.flush(output.get(),hdr);
    }
    require(rc==-1,"BAM/CRAM read failure");
    batch.flush(output.get(),hdr);
    if(stream)require(sam_idx_save(output.get())==0,"Cannot flush output BAI");
    require(!hts_close(input.release()),"BAM/CRAM close failure");
    require(!hts_close(output.release()),"BAM output flush failure");
    require(batch.count>0,"No reads");
    Counters c=batch.stats();
    std::cout<<"{\"normalization_workers\":"<<lanes<<",\"inline_bai\":"<<(stream?"true":"false")<<",";
    if(direct) std::cout<<"\"omitted_nm\":"<<tags->stripped_nm<<",\"omitted_md\":"<<tags->stripped_md
                        <<",\"retained_nm\":"<<tags->retained_nm<<",\"retained_md\":"<<tags->retained_md<<",";
    std::cout<<"\"backend\":\"native_cuda_apply_bqsr\",\"gpu_uuid\":\""<<id
             <<"\",\"input_format\":\""<<(is_cram?"CRAM":"BAM")<<"\",\"gpu_reads\":"<<batch.count
             <<",\"gpu_bases\":"<<batch.letters<<",\"recalibrated_bases\":"<<c.applied
             <<",\"changed_bases\":"<<c.changed<<",\"kernel_launches\":"<<batch.calls
             <<",\"device_workspace_bytes\":"<<batch.workspace<<",\"kernel_ms\":"<<batch.gpu_ms
             <<",\"wall_seconds\":"<<std::chrono::duration<double>(Clock::now()-begin).count()<<"}\n";
}
} // namespace

int main(int argc,char** argv) {
    try {
        const bool stream=argc==11 && !strcmp(argv[10],"stream-bam");
        if(stream)--argc;
        require(argc==8 || ((argc==9 || argc==10) && !strcmp(argv[8],"project-bwa-tags")),"Expected input reference model output threads memory GPU");
        execute(argv,argc>=9,argc==10?argv[9]:nullptr,stream);return 0;
    } catch (const std::exception& ex) {
        std::cerr<<"CUDA BQSR: "<<ex.what()<<"\n";
        return 1;
    }
}

