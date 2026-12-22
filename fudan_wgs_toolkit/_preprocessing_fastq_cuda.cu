// Project-owned integer QC. The documented compatibility target is the
// default paired-read transformation of fastp 0.20.0, not its report schema.
#include <cstdint>
#ifdef __CUDACC__
#define FQ_HD __host__ __device__
#else
#define FQ_HD
#endif

namespace fudan_fastq {
FQ_HD inline int smaller(int a, int b) { return a < b ? a : b; }
FQ_HD inline unsigned char complement(unsigned char b) {
    return b == 'A' ? 'T' : b == 'C' ? 'G' : b == 'G' ? 'C' : b == 'T' ? 'A' : 'N';
}

FQ_HD inline int poly_g_end(const unsigned char* sequence, int length) {
    int mismatches = 0, first_g = length - 1, examined = 0;
    while (examined < length) {
        const int position = length - examined - 1;
        if (sequence[position] == 'G') first_g = position;
        else ++mismatches;
        if (mismatches > 5 || (examined >= 9 && mismatches > (examined + 1) / 8)) break;
        ++examined;
    }
    return examined >= 10 ? first_g : length;
}

// Preserve the original search order, strict minimum-length boundary, and
// late-mismatch acceptance rule. Replacing these with an optimal overlap
// alignment changes actual trimming decisions on otherwise valid reads.
FQ_HD inline int overlap_length(const unsigned char* left, int nl,
                                const unsigned char* right, int nr) {
    for (int direction = 0; direction < 2; ++direction) {
        const int limit = (direction ? nr : nl) - 30;
        for (int shift = 0; shift < limit; ++shift) {
            const int overlap = direction ? smaller(nl, nr - shift) : smaller(nl - shift, nr);
            // int(length * .2) in the compatibility target is exact for
            // supported short-read integer lengths under its double rounding.
            const int allowed = smaller(5, overlap / 5);
            int differences = 0, position = 0;
            for (; position < overlap; ++position) {
                const int i = direction ? position : position + shift;
                const int j = direction ? position + shift : position;
                if (left[i] != complement(right[nr - 1 - j])) {
                    ++differences;
                    if (differences > allowed && position < 50) break;
                }
            }
            if (differences <= allowed || (differences > allowed && position > 50))
                return direction && shift > 0 ? overlap : -1;
        }
    }
    return -1;
}

// 0=pass, 1=quality, 2=N, 3=length; these project codes do not imitate the
// original tool's internal enum or assert compatibility of its JSON report.
FQ_HD inline unsigned quality_code(const unsigned char* bases,
                                   const unsigned char* qualities, int length) {
    if (!length) return 3;
    unsigned low = 0, ns = 0;
    for (int i = 0; i < length; ++i) {
        low += qualities[i] < 48;  // Phred+33 Q<15.
        ns += bases[i] == 'N';
    }
    if (static_cast<uint64_t>(low) * 100 > static_cast<uint64_t>(length) * 40) return 1;
    if (ns > 5) return 2;
    return length < 15 ? 3 : 0;
}

// Four offsets identify B1,Q1,B2,Q2 in a single bounded packed tile. Eight
// uint32 outputs: retained lengths, per-read failure codes, polyG removed,
// overlap-adapter removed. Only length prefixes change; original bytes remain.
FQ_HD inline void process_pair(const unsigned char* data, const uint64_t* offsets,
                               const uint32_t* lengths, bool trim_g, uint32_t* out) {
    const unsigned char* b1 = data + offsets[0];
    const unsigned char* q1 = data + offsets[1];
    const unsigned char* b2 = data + offsets[2];
    const unsigned char* q2 = data + offsets[3];
    int n1 = lengths[0], n2 = lengths[1];
    const int p1 = trim_g ? poly_g_end(b1, n1) : n1;
    const int p2 = trim_g ? poly_g_end(b2, n2) : n2;
    n1 = p1; n2 = p2;
    const int insert = overlap_length(b1, n1, b2, n2);
    if (insert >= 0) { n1 = smaller(n1, insert); n2 = smaller(n2, insert); }
    out[0] = n1; out[1] = n2;
    out[2] = quality_code(b1, q1, n1); out[3] = quality_code(b2, q2, n2);
    out[4] = lengths[0] - p1; out[5] = lengths[1] - p2;
    out[6] = p1 - n1; out[7] = p2 - n2;
}
}  // namespace fudan_fastq

// Integer validation and paired-read trimming on the selected CUDA device.
// CPU handles gzip framing, record boundaries and byte-preserving publication.
#include <cuda_runtime.h>
#include <zlib.h>
#ifdef FQ_LIBDEFLATE
#include <libdeflate.h>
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <cstring>
#include <deque>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using byte = unsigned char;
using u64 = uint64_t;
using u32 = uint32_t;
constexpr size_t MiB=1u<<20;
constexpr size_t ROWS=32768;
constexpr size_t MAX_LINE=1u<<16;
constexpr size_t MAX_READ=4096;
using Clock=std::chrono::steady_clock;

void require(bool ok, const char* reason) {
    if(!ok) throw std::runtime_error(reason);
}
void check(cudaError_t rc) {
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

// Reject truncated or trailing garbage, including damaged final gzip members.
// zlib's gzip wrapper verifies CRC32 and ISIZE at every Z_STREAM_END.
class Reader {
    std::ifstream file;
    z_stream stream{};
    std::vector<byte> encoded, plain;
    size_t head=0,tail=0;
    bool member_end=false;
    bool fill() {
        head=tail=0;
        while(!tail) {
            if(!stream.avail_in) {
                file.read(reinterpret_cast<char*>(encoded.data()),encoded.size());
                require(!file.bad(),"FASTQ read error");
                if(!file.gcount()) {
                    require(member_end,"Empty or truncated FASTQ gzip stream");
                    return false;
                }
                stream.next_in=encoded.data();
                stream.avail_in=static_cast<uInt>(file.gcount());
            }
            if(member_end) {
                auto next=stream.next_in;
                auto n=stream.avail_in;
                require(inflateReset2(&stream,31)==Z_OK,"Cannot start next gzip member");
                stream.next_in=next;
                stream.avail_in=n;
                member_end=false;
            }
            stream.next_out=plain.data();
            stream.avail_out=static_cast<uInt>(plain.size());
            int rc=inflate(&stream,Z_NO_FLUSH);
            require(rc==Z_OK || rc==Z_STREAM_END,"Corrupt FASTQ gzip or CRC/length mismatch");
            member_end=rc==Z_STREAM_END;
            tail=plain.size()-stream.avail_out;
        }
        return true;
    }
public:
    explicit Reader(const char* path):file(path,std::ios::binary),encoded(MiB),plain(MiB) {
        require(bool(file),"Cannot open compressed FASTQ");
        require(inflateInit2(&stream,31)==Z_OK,"Cannot initialize gzip decoder");
    }
    Reader(const Reader&)=delete;
    ~Reader(){inflateEnd(&stream);}
    bool line(std::string& target) {
        size_t start=target.size();
        for(;;) {
            if(head==tail && !fill()) {
                if(target.size()==start)return false;
                break;
            }
            const byte* p=plain.data()+head;
            const byte* newline=static_cast<const byte*>(memchr(p,'\n',tail-head));
            size_t n=newline?size_t(newline-p):tail-head;
            require(target.size()-start+n<=MAX_LINE,"Overlong FASTQ field");
            target.append(reinterpret_cast<const char*>(p),n);
            head+=n;
            if(newline) {++head;break;}
        }
        if(target.size()>start && target.back()=='\r')target.pop_back();
        target.push_back('\n');
        return true;
    }
};

struct Record {
    u32 offset[5];
    u32 size(int j) const {return offset[j+1]-offset[j]-1;}
};
struct Part {
    std::vector<Record> rows;
    std::string data;
    std::string_view line(size_t i,int j) const {
        auto& r=rows[i];return {data.data()+r.offset[j],r.size(j)};
    }
    template<class Input> explicit Part(Input& stream) {
        rows.reserve(ROWS);data.reserve(14*MiB);
        for(size_t i=0;i<ROWS;++i) {
            Record r;
            r.offset[0]=static_cast<u32>(data.size());
            if(!stream.line(data))break;
            for(int k=1;k<4;++k) {
                r.offset[k]=static_cast<u32>(data.size());
                require(stream.line(data),"Truncated FASTQ record");
            }
            require(data.size()<=128*MiB,"FASTQ tile exceeds the short-read input budget");
            r.offset[4]=static_cast<u32>(data.size());
            require(r.size(0)>1 && data[r.offset[0]]=='@',"Invalid FASTQ read name");
            require(r.size(2)>0 && data[r.offset[2]]=='+',"Invalid FASTQ separator");
            require(r.size(1)>0 && r.size(1)<=MAX_READ && r.size(1)==r.size(3),
                    "FASTQ sequence and quality lengths differ or are outside 1..4096");
            rows.push_back(r);
        }
    }
    void append(size_t i,u32 len,std::string& out) const {
        auto& r=rows[i];
        require(len<=r.size(1),"Inconsistent CUDA retained length");
        const char* p=data.data();
        if(len==r.size(1)){
            out.append(p+r.offset[0],r.offset[4]-r.offset[0]);return;
        }
        out.append(p+r.offset[0],r.offset[1]-r.offset[0]+len);
        out.push_back('\n');
        out.append(p+r.offset[2],r.offset[3]-r.offset[2]+len);
        out.push_back('\n');
    }
};
std::string_view read_id(std::string_view name,int mate) {
    size_t split=name.size();
    for (size_t j=0;j<name.size();++j) {
        const char ch=name[j];
        if(ch==' ' || ch=='\t'){split=j;break;}
    }
    auto id=name.substr(0,split);
    if(id.size()>=3 && id[id.size()-2]=='/' && (id.back()=='1'||id.back()=='2')) {
        require(id.back()=='0'+mate,"FASTQ mate suffix is reversed");
        id.remove_suffix(2);
    }
    if(split<name.size()) {
        auto j=name.find_first_not_of(" \t",split);
        if(j!=name.npos && j+1<name.size() && name[j+1]==':' && (name[j]=='1'||name[j]=='2'))
            require(name[j]=='0'+mate,"FASTQ mate annotation is reversed");
    }
    require(id.size()>1 && !memchr(name.data(),'\r',name.size()) &&
            !memchr(name.data(),0,name.size()),"Malformed FASTQ name");
    return id;
}

struct Layout {u64 offset[4];u32 length[2];};
struct Result {u32 trim[8];u32 before[3],after[3];u32 invalid;};
__global__ void clean(const byte* data,const Layout* reads,Result* result,u32 n,bool trim_g) {
    const u32 i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const Layout& in=reads[i];
    Result r{};
    fudan_fastq::process_pair(data,in.offset,in.length,trim_g,r.trim);
    for(int m=0;m<2;++m) {
        const byte* seq=data+in.offset[m*2];
        const byte* qual=data+in.offset[m*2+1];
        for(u32 j=0;j<in.length[m];++j) {
            byte b=seq[j], q=qual[j];
            r.invalid |= (b!='A' && b!='C' && b!='G' && b!='T' && b!='N') || q<33 || q>126;
            const bool gc=b=='G' || b=='C';
            r.before[0]+=q>=53;r.before[1]+=q>=63;r.before[2]+=gc;
            if(j<r.trim[m]) {
                r.after[0]+=q>=53;r.after[1]+=q>=63;r.after[2]+=gc;
            }
        }
    }
    result[i]=r;
}
struct Stats {
    u64 pairs=0, kept=0, total=0, retained=0, trim_g=0, adapt=0, launches=0;
    u64 rejected[4]={},paired[4]={},before[3]={},after[3]={};
    bool poly_g=false;
};
struct Workspace {
    byte* bases=nullptr;
    Layout* meta=nullptr;
    Result* result=nullptr;
    std::vector<Layout> lengths;
    std::vector<Result> calls;
    std::vector<byte> host;
    size_t bytes,capacity;
    explicit Workspace(size_t budget,bool staging=true):lengths(ROWS),calls(ROWS) {
        const size_t fixed=ROWS*(sizeof(Layout)+sizeof(Result));
        require(budget>fixed+4*MAX_READ,"FASTQ CUDA memory budget too low");
        capacity=std::min(32*MiB,budget-fixed);
        if(staging)host.resize(capacity);
        bytes=capacity+fixed;
        check(cudaMalloc(&bases,capacity));
        check(cudaMalloc(&meta,ROWS*sizeof(Layout)));
        check(cudaMalloc(&result,ROWS*sizeof(Result)));
    }
    ~Workspace(){cudaFree(bases);cudaFree(meta);cudaFree(result);}
    void launch(u32 n,Stats& stats) {
        check(cudaMemcpy(meta,lengths.data(),n*sizeof(Layout),cudaMemcpyHostToDevice));
        clean<<<(n+127)/128,128>>>(bases,meta,result,n,stats.poly_g);
        check(cudaGetLastError());
        check(cudaMemcpy(calls.data(),result,n*sizeof(Result),cudaMemcpyDeviceToHost));
        ++stats.launches;
    }
    bool account(u32 j,Stats& stats) {
        auto& q=calls[j];
        require(!q.invalid,"Only uppercase ACGTN and Phred+33 FASTQ are supported");
        stats.total+=lengths[j].length[0]+lengths[j].length[1];
        ++stats.pairs;
        for(int m=0;m<2;++m) {
            stats.trim_g+=q.trim[4+m];stats.adapt+=q.trim[6+m];
            ++stats.rejected[q.trim[2+m]];
        }
        for(int k=0;k<3;++k)stats.before[k]+=q.before[k];
        // fastp 0.20 paired filtering assigns one reason to both
        // mates, with quality > length > N > pass precedence.
        const unsigned left=q.trim[2], right=q.trim[3];
        unsigned reason=(left==1 || right==1) ? 1 : std::max(left,right);
        ++stats.paired[reason];
        if(q.trim[2] || q.trim[3])return false;
        ++stats.kept;
        stats.retained+=q.trim[0]+q.trim[1];
        for(int k=0;k<3;++k)stats.after[k]+=q.after[k];
        return true;
    }
    void work(const Part& l,const Part& r,Stats& stats,std::string& out1,std::string& out2) {
        size_t row=0;
        out1.reserve(l.data.size());out2.reserve(r.data.size());
        while(row<l.rows.size()) {
            size_t used=0;
            u32 n=0;
            while(row+n<l.rows.size()) {
                const size_t i=row+n;
                const size_t size=2*(l.rows[i].size(1)+r.rows[i].size(1));
                if(used+size>host.size())break;
                require(read_id(l.line(i,0),1)==read_id(r.line(i,0),2),"Mismatched FASTQ mate identities");
                Layout& h=lengths[n++];
                int m=0;
                for(auto* part:{&l,&r}) {
                    const auto& read=part->rows[i];
                    h.length[m]=read.size(1);
                    for(int j=0;j<2;++j) {
                        h.offset[2*m+j]=used;
                        memcpy(host.data()+used,part->data.data()+read.offset[j?3:1],h.length[m]);
                        used+=h.length[m];
                    }
                    ++m;
                }
            }
            require(n!=0,"FASTQ pair exceeds workspace");
            check(cudaMemcpy(bases,host.data(),used,cudaMemcpyHostToDevice));
            launch(n,stats);
            for(u32 j=0;j<n;++j) {
                auto& q=calls[j];
                if(!account(j,stats))continue;
                l.append(row+j,q.trim[0],out1);
                r.append(row+j,q.trim[1],out2);
            }
            row+=n;
        }
    }
};

std::string compress_block(std::string data) {
#ifdef FQ_LIBDEFLATE
    std::unique_ptr<libdeflate_compressor,decltype(&libdeflate_free_compressor)> codec(
        libdeflate_alloc_compressor(2),libdeflate_free_compressor);
    require(bool(codec),"Cannot allocate FASTQ output compressor");
    std::string out(libdeflate_gzip_compress_bound(codec.get(),data.size()),'\0');
    size_t n=libdeflate_gzip_compress(codec.get(),data.data(),data.size(),out.data(),out.size());
    require(n!=0,"FASTQ compression failed");
    out.resize(n);
#else
    z_stream z{};
    require(deflateInit2(&z,1,Z_DEFLATED,31,8,Z_DEFAULT_STRATEGY)==Z_OK,"Cannot initialize gzip writer");
    std::string out(deflateBound(&z,data.size()),'\0');
    z.next_in=reinterpret_cast<byte*>(data.data());z.avail_in=data.size();
    z.next_out=reinterpret_cast<byte*>(out.data());z.avail_out=out.size();
    int status=deflate(&z,Z_FINISH);size_t n=z.total_out;
    require(deflateEnd(&z)==Z_OK && status==Z_STREAM_END,"FASTQ compression failed");
    out.resize(n);
#endif
    return out;
}

struct IGUsage {int device_slots=0,max_inflight=0;u64 members=0,empty_eof_members=0;};
#if defined(FQ_LIBDEFLATE) && defined(FQ_IG)
// IG gzip members supply their compressed size in the header. Each mate
// must end on the same record boundary. Reopen with the streaming decoder
// for layouts that don't meet that condition (also rechecks gzip CRC).
struct UseStreamingDecoder {};
static u32 read32(const char* p) {
    const auto* v=reinterpret_cast<const byte*>(p);
    return u32(v[0])|(u32(v[1])<<8)|(u32(v[2])<<16)|(u32(v[3])<<24);
}
struct Chunk {
    std::unique_ptr<char[]> buf;
    size_t size=0;
    size_t plain=0;
    explicit Chunk(size_t n=0):buf(n?new char[n]:nullptr),size(n) {}
};
static Chunk member(std::ifstream& f,IGUsage& usage) {
    char h[20];f.read(h,sizeof(h));
    require(!f.bad(),"IG input I/O failure");
    if(!f.gcount() && f.eof())return Chunk();
    if(f.gcount()!=20 || memcmp(h,"\x1f\x8b\x08",3) || !(h[3]&4) ||
       memcmp(h+10,"\x08\0IG\x04\0",6))throw UseStreamingDecoder{};
    u32 n=read32(h+16);
    if(n<30 || n>16*MiB)throw UseStreamingDecoder{};
    Chunk s(n);memcpy(s.buf.get(),h,20);
    f.read(s.buf.get()+20,n-20);
    require(!f.bad(),"IG input I/O failure");
    if(f.gcount()!=n-20)throw UseStreamingDecoder{};
    s.plain=read32(s.buf.get()+n-4);
    if(!s.plain) {
        // Some IG writers append a zero-record member. ISIZE alone is
        // not proof: validate the complete gzip framing, CRC and trailer
        // with room for one byte, and accept only a physical EOF after it.
        z_stream z{};
        require(inflateInit2(&z,31)==Z_OK,"Cannot verify IG end marker");
        byte probe=0;
        z.next_in=reinterpret_cast<byte*>(s.buf.get());
        z.avail_in=n;
        z.next_out=&probe;
        z.avail_out=1;
        const int rc=inflate(&z,Z_FINISH);
        const bool valid=rc==Z_STREAM_END && z.total_in==n &&
                         z.avail_in==0 && z.total_out==0;
        require(inflateEnd(&z)==Z_OK,"Failed to close IG end-marker decoder");
        if(!valid || f.peek()!=std::char_traits<char>::eof() || !f.eof() || f.bad())
            throw UseStreamingDecoder{};
        ++usage.empty_eof_members;
        return Chunk();
    }
    if(s.plain>48*MiB)throw UseStreamingDecoder{};
    return s;
}

// Stream each member through a single mutable allocation. Only compact
// records AFTER CUDA has consumed their original byte ranges.
struct Decoded {
    Chunk data;
    u32 pos=0, kept=0, run=0;
    explicit Decoded(Chunk raw):data(raw.plain) {
        std::unique_ptr<libdeflate_decompressor,decltype(&libdeflate_free_decompressor)>
            decoder(libdeflate_alloc_decompressor(),libdeflate_free_decompressor);
        require(bool(decoder),"Cannot allocate gzip decoder");
        size_t consumed=0,actual=0;
        if(libdeflate_gzip_decompress_ex(decoder.get(),raw.buf.get(),raw.size,
                 data.buf.get(),data.size,&consumed,&actual)!=LIBDEFLATE_SUCCESS ||
           actual!=data.size || consumed!=raw.size || data.buf[actual-1]!='\n')
            throw UseStreamingDecoder{};
    }
    Record next() {
        const char* p=data.buf.get();
        Record r;
        r.offset[0]=pos;
        for (int k=0;k<4;++k) {
            const char* nl=static_cast<const char*>(memchr(p+pos,'\n',data.size-pos));
            if (!nl || nl-p-pos>MAX_LINE || (nl>p+pos && nl[-1]=='\r'))throw UseStreamingDecoder{};
            pos=static_cast<u32>(nl-p+1);
            r.offset[k+1]=pos;
        }
        require(r.size(0)>1 && p[r.offset[0]]=='@',"Invalid FASTQ read name");
        require(r.size(2)>0 && p[r.offset[2]]=='+',"Invalid FASTQ separator");
        require(r.size(1)>0 && r.size(1)<=MAX_READ && r.size(1)==r.size(3),
                "FASTQ sequence and quality lengths differ or are outside 1..4096");
        return r;
    }
    std::string_view name(const Record& r) const {return {data.buf.get()+r.offset[0],r.size(0)};}
    void copy(u32 from,u32 n) {
        char* p=data.buf.get();
        if(kept!=from && n)memmove(p+kept,p+from,n);
        kept+=n;
    }
    void edit(const Record& r,u32 len,bool pass) {
        if(pass && len==r.size(1))return;
        copy(run,r.offset[0]-run);
        if(pass) {
            require(len<r.size(1),"Inconsistent CUDA retained length");
            copy(r.offset[0],r.offset[1]-r.offset[0]+len);
            data.buf[kept++]='\n';
            copy(r.offset[2],r.offset[3]-r.offset[2]+len);
            data.buf[kept++]='\n';
        }
        run=r.offset[4];
    }
    Chunk finish(libdeflate_compressor* codec) {
        copy(run,u32(data.size)-run);
        Chunk dest(libdeflate_gzip_compress_bound(codec,kept));
        dest.size=libdeflate_gzip_compress(codec,data.buf.get(),kept,dest.buf.get(),dest.size);
        require(dest.size,"FASTQ compression failed");
        data.buf.reset();
        return dest;
    }
};

// The number of parallel codecs can exceed the number of active CUDA
// batches. Share device buffers without reserving GPU space per codec.
struct Slots {
    std::mutex lock;
    std::condition_variable cv;
    std::vector<std::unique_ptr<Workspace>> available;
    size_t capacity;
    Slots(int n,size_t budget,size_t& bytes) {
        bytes=0;
        for(int i=0;i<n;++i) {
            available.emplace_back(new Workspace(budget/n,false));
            bytes+=available.back()->bytes;
        }
        capacity=available[0]->capacity;
    }
    struct Lease {
        Slots& pool;
        std::unique_ptr<Workspace> ws;
        explicit Lease(Slots& p):pool(p) {
            std::unique_lock<std::mutex> guard(pool.lock);
            pool.cv.wait(guard,[this]{return !pool.available.empty();});
            ws=std::move(pool.available.back());pool.available.pop_back();
        }
        ~Lease(){
            {
                std::lock_guard<std::mutex> guard(pool.lock);
                pool.available.push_back(std::move(ws));
            }
            pool.cv.notify_one();
        }
    };
};
struct TileResult {Stats stats;Chunk a,b;};
static TileResult tile(Slots& slots, Chunk a, Chunk b, int poly,std::unique_ptr<Decoded> first) {
    check(cudaSetDevice(0));
    Decoded r1=first?std::move(*first):Decoded(std::move(a));
    Decoded r2(std::move(b));
    TileResult res;
    Stats& s=res.stats;
    s.poly_g=poly;
    std::vector<std::array<Record,2>> records;
    records.reserve(ROWS);
    while(r1.pos<r1.data.size && r2.pos<r2.data.size) {
        const u32 lbegin=r1.pos, rbegin=r2.pos;
        records.clear();
        while(records.size()<ROWS && r1.pos<r1.data.size && r2.pos<r2.data.size) {
            Record l=r1.next(),r=r2.next();
            if((r1.pos-lbegin)+(r2.pos-rbegin)>slots.capacity) {
                r1.pos=l.offset[0];r2.pos=r.offset[0];break;
            }
            require(read_id(r1.name(l),1)==read_id(r2.name(r),2),"Mismatched FASTQ mate identities");
            records.push_back({l,r});
        }
        const u32 n=records.size(), lbytes=r1.pos-lbegin, rbytes=r2.pos-rbegin;
        require(n,"FASTQ pair exceeds workspace");
        Slots::Lease lease(slots);
        Workspace& ws=*lease.ws;
        for(u32 j=0;j<n;++j) {
            const auto& entry=records[j];
            Layout& h=ws.lengths[j];
            h.length[0]=entry[0].size(1);h.length[1]=entry[1].size(1);
            h.offset[0]=entry[0].offset[1]-lbegin;
            h.offset[1]=entry[0].offset[3]-lbegin;
            h.offset[2]=entry[1].offset[1]-rbegin+lbytes;
            h.offset[3]=entry[1].offset[3]-rbegin+lbytes;
        }
        check(cudaMemcpy(ws.bases,r1.data.buf.get()+lbegin,lbytes,cudaMemcpyHostToDevice));
        check(cudaMemcpy(ws.bases+lbytes,r2.data.buf.get()+rbegin,rbytes,cudaMemcpyHostToDevice));
        ws.launch(n,s);
        for(u32 j=0;j<n;++j) {
            const auto& q=ws.calls[j];
            const bool pass=ws.account(j,s);
            const auto& entry=records[j];
            r1.edit(entry[0],q.trim[0],pass);
            r2.edit(entry[1],q.trim[1],pass);
        }
    }
    if(r1.pos!=r1.data.size || r2.pos!=r2.data.size)throw UseStreamingDecoder{};
    std::unique_ptr<libdeflate_compressor,decltype(&libdeflate_free_compressor)> codec(
        libdeflate_alloc_compressor(2),libdeflate_free_compressor);
    require(bool(codec),"Cannot allocate FASTQ compressor");
    res.a=r1.finish(codec.get());res.b=r2.finish(codec.get());
    return res;
}
static Stats parallel_members(char** argv,int lanes,size_t memory,size_t& bytes,IGUsage& usage) {
    if(lanes<2)throw UseStreamingDecoder{};
    std::ifstream in1(argv[1],std::ios::binary),in2(argv[2],std::ios::binary);
    require(in1 && in2,"Cannot open input FASTQ");
    Chunk a=member(in1,usage),b=member(in2,usage);
    if(!a.size || !b.size)throw UseStreamingDecoder{};
    std::ofstream out1(argv[3],std::ios::binary),out2(argv[4],std::ios::binary);
    out1.exceptions(std::ios::failbit|std::ios::badbit);
    out2.exceptions(std::ios::failbit|std::ios::badbit);
    const int slots=std::min({lanes,8,std::max(1,int(memory/(22*MiB)))});
    Slots pool(slots,memory,bytes);
    struct Job {size_t bytes;std::future<TileResult> ready;};
    std::deque<Job> queue;
    Stats counts;
    auto publish=[&](TileResult t){
        const Stats& s=t.stats;
        counts.poly_g=s.poly_g;
        counts.pairs+=s.pairs;counts.kept+=s.kept;counts.launches+=s.launches;
        counts.total+=s.total;counts.retained+=s.retained;
        counts.trim_g+=s.trim_g;counts.adapt+=s.adapt;
        for(int k=0;k<4;++k){counts.rejected[k]+=s.rejected[k];counts.paired[k]+=s.paired[k];}
        for(int k=0;k<3;++k){counts.before[k]+=s.before[k];counts.after[k]+=s.after[k];}
        out1.write(t.a.buf.get(),t.a.size);out2.write(t.b.buf.get(),t.b.size);
    };
    // Inspect the first decoded header only. Its GPU work and both
    // compression passes can overlap with all subsequent member reads.
    usage.device_slots=slots;
    auto first=std::make_unique<Decoded>(std::move(a));
    auto head=std::string_view(first->data.buf.get(),std::min(size_t(3),first->data.size));
    const int poly=head=="@NS" || head=="@NB" || head=="@A0";
    size_t inflight=0;
    auto pop=[&](){
        publish(queue.front().ready.get());
        inflight-=queue.front().bytes;
        queue.pop_front();
    };
    for(;;) {

        // Two uncompressed inputs, one in-progress compressed output,
        // and a bounded allowance for metadata and codec state.
        size_t estimate=a.plain+b.plain+std::max({a.size+b.size,a.plain,b.plain})+4*MiB;
        while(!queue.empty() && (int(queue.size())==lanes || inflight+estimate>3072*MiB))pop();
        queue.push_back({estimate,std::async(std::launch::async,tile,std::ref(pool),
                                            std::move(a),std::move(b),poly,std::move(first))});
        inflight+=estimate;
        usage.max_inflight=std::max(usage.max_inflight,int(queue.size()));
        ++usage.members;
        a=member(in1,usage);b=member(in2,usage);
        if(!a.size && !b.size)break;
        if(!a.size || !b.size)throw UseStreamingDecoder{};
    }
    while(!queue.empty())pop();
    out1.close();out2.close();
    return counts;
}
#endif


struct Output {
    std::ofstream file;
    std::deque<std::future<std::string>> pending;
    int depth;
    Output(const char* path,int d):file(path,std::ios::binary),depth(d){
        file.exceptions(std::ios::failbit|std::ios::badbit);
    }
    void pop() {
        auto block=pending.front().get();
        file.write(block.data(),block.size());
        pending.pop_front();
    }
    void enqueue(std::string block) {
        if(!depth) {
            auto compressed=compress_block(std::move(block));
            file.write(compressed.data(),compressed.size());return;
        }
        if(int(pending.size())>=depth)pop();
        pending.emplace_back(std::async(std::launch::async,compress_block,std::move(block)));
    }
    void finish(){
        while(!pending.empty())pop();
        file.close();
    }
};
std::string uuid_text(const cudaUUID_t& uuid) {
    const char* digits="0123456789abcdef";
    std::string s="GPU-";
    for(int i=0;i<16;++i){
        if(i==4||i==6||i==8||i==10)s+='-';
        byte b=byte(uuid.bytes[i]);
        s+=digits[b>>4];s+=digits[b&15];
    }
    return s;
}
} // namespace

int main(int argc,char** argv){
    try {
        require(argc==8,"Expected R1 R2 out1 out2 threads memoryMiB GPU-UUID");
        auto start=Clock::now();
        int threads=std::stoi(argv[5]);
        size_t memory=size_t(std::stoul(argv[6]))*MiB;
        require(threads>=1 && threads<=4096 && memory>=8*MiB && memory<=18432*MiB,"Invalid resource bounds");
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop,0));
        require(uuid_text(prop.uuid)==argv[7],"Unexpected visible FASTQ GPU UUID");
        check(cudaSetDevice(0));
        Stats stats;
        size_t device_bytes=0;
        int workers=0;
        IGUsage usage;
#ifdef FQ_IG
        try {
            workers=std::min(threads-1,63);
            stats=parallel_members(argv,workers,memory,device_bytes,usage);
        }catch(const UseStreamingDecoder&){workers=0;usage={};}
#endif
        if(!workers) {
            // A late IG fallback reopens both inputs. Reset every counter
            // before the first streaming batch, including per-reason arrays.
            stats=Stats{};
            device_bytes=0;
            Workspace ws(memory);
            Reader r1(argv[1]),r2(argv[2]);
            int depth=std::min(3,(threads-std::min(threads,3))/2);
            Output left(argv[3],depth),right(argv[4],depth);
            const auto read=[](Reader* in){return Part(*in);};
            auto l=std::async(threads>=2?std::launch::async:std::launch::deferred,read,&r1);
            auto r=std::async(threads>=3?std::launch::async:std::launch::deferred,read,&r2);
            for(;;) {
                Part x=l.get(),y=r.get();
                require(x.rows.size()==y.rows.size(),"Unequal FASTQ pair counts");
                if(x.rows.empty())break;
                if(!stats.pairs){
                    auto prefix=x.line(0,0).substr(0,3);
                    stats.poly_g=prefix=="@NS" || prefix=="@NB" || prefix=="@A0";
                }
                l=std::async(threads>=2?std::launch::async:std::launch::deferred,read,&r1);
                r=std::async(threads>=3?std::launch::async:std::launch::deferred,read,&r2);
                std::string a,b;
                ws.work(x,y,stats,a,b);
                left.enqueue(std::move(a));right.enqueue(std::move(b));
            }
            require(stats.pairs>0,"FASTQ input contains no read pairs");
            left.finish();right.finish();
            device_bytes=ws.bytes;
        }
        require(stats.pairs>0,"FASTQ input contains no read pairs");
        const u64 rejected=stats.rejected[1]+stats.rejected[2]+stats.rejected[3];
        const u64 failed_pairs=stats.paired[1]+stats.paired[2]+stats.paired[3];
        require(stats.kept<=stats.pairs && stats.paired[0]==stats.kept &&
                failed_pairs==stats.pairs-stats.kept &&
                stats.rejected[0]+rejected==2*stats.pairs &&
                failed_pairs<=rejected && rejected<=2*failed_pairs,
                "Inconsistent single-read and paired FASTQ rejection counts");
        std::cout<<"{\"backend\":\"native_cuda_fastq\",\"gpu_uuid\":\""<<uuid_text(prop.uuid)
                 <<"\",\"input_gzip_crc_verified\":true,\"poly_g_enabled\":"<<(stats.poly_g?"true":"false")
                 <<",\"pairs_input\":"<<stats.pairs<<",\"pairs_written\":"<<stats.kept
                 <<",\"gpu_pairs\":"<<stats.pairs<<",\"kernel_launches\":"<<stats.launches
                 <<",\"device_workspace_bytes\":"<<device_bytes<<",\"ig_workers\":"<<workers
                 <<",\"ig_device_slots\":"<<usage.device_slots<<",\"ig_lanes_peak\":"<<usage.max_inflight
                 <<",\"ig_member_count\":"<<usage.members
                 <<",\"ig_empty_eof_members\":"<<usage.empty_eof_members<<",\"input_reads\":"<<2*stats.pairs
                 <<",\"output_reads\":"<<2*stats.kept<<",\"input_bases\":"<<stats.total
                 <<",\"output_bases\":"<<stats.retained<<",\"poly_g_trimmed_bases\":"<<stats.trim_g
                 <<",\"adapter_trimmed_bases\":"<<stats.adapt<<",\"quality_failed_reads\":"<<stats.rejected[1]
                 <<",\"n_failed_reads\":"<<stats.rejected[2]<<",\"short_failed_reads\":"<<stats.rejected[3]
                 <<",\"discarded_reads\":"<<2*(stats.pairs-stats.kept)
                 <<",\"low_quality_reads\":"<<2*stats.paired[1]
                 <<",\"too_many_N_reads\":"<<2*stats.paired[2]
                 <<",\"too_short_reads\":"<<2*stats.paired[3]
                 <<",\"input_q20_bases\":"<<stats.before[0]<<",\"input_q30_bases\":"<<stats.before[1]
                 <<",\"input_gc_bases\":"<<stats.before[2]<<",\"output_q20_bases\":"<<stats.after[0]
                 <<",\"output_q30_bases\":"<<stats.after[1]<<",\"output_gc_bases\":"<<stats.after[2]
                 <<",\"wall_seconds\":"<<std::chrono::duration<double>(Clock::now()-start).count()<<"}\n";
        return 0;
    }catch(const std::exception& ex){
        std::cerr<<"FASTQ CUDA: "<<ex.what()<<'\n';return 1;
    }
}
