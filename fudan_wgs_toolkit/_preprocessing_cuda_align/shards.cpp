// Linux helper for paired output from _preprocessing_fastq_cuda.cu.
// Compile with C++17, -pthread -ldeflate. Inputs are concatenated gzip
// streams whose corresponding members contain complete pairs of records.
// Only members crossed by a -K cut need to be recompressed.
#include <libdeflate.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
using U = uint64_t;
constexpr U K = 10000000, MiB = 1024*1024;
constexpr U max_plain = 128*MiB, max_gzip = 132*MiB;
using Buffer = std::unique_ptr<char[]>;
void require(bool ok,const char* reason) {
    if(!ok)throw std::runtime_error(reason);
}
U number(const char* raw,U lo,U hi) {
    U x=0;
    auto end=raw+std::strlen(raw);
    auto r=std::from_chars(raw,end,x);
    require(r.ec==std::errc{} && r.ptr==end && x>=lo && x<=hi,"Invalid shard argument");
    return x;
}

// Use at most the requested number of threads, including the caller.
template<class Function> void parallel(size_t n,unsigned threads,Function fn) {
    std::atomic<size_t> next{0};
    std::mutex gate;
    std::exception_ptr error;
    auto run=[&] {
        try {
            for(;;) {
                auto i=next.fetch_add(1,std::memory_order_relaxed);
                if(i>=n)break;
                fn(i);
            }
        } catch(...) {
            std::lock_guard<std::mutex> lock(gate);
            if(!error)error=std::current_exception();
            next.store(n);
        }
    };
    std::vector<std::thread> pool;
    try {
        for(size_t i=1;i<std::min<size_t>(n,threads);++i)pool.emplace_back(run);
    } catch(...) {
        next.store(n);
        for(auto& t:pool)t.join();
        throw;
    }
    run();
    for(auto& t:pool)t.join();
    if(error)std::rethrow_exception(error);
}

struct Input {
    int fd;
    struct stat initial{};
    U size;
    explicit Input(const char* path):fd(open(path,O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK)) {
        require(fd>=0 && !fstat(fd,&initial) && S_ISREG(initial.st_mode) && initial.st_size>=18,
                "Expected a nonempty regular FASTQ gzip file");
        size=initial.st_size;
    }
    ~Input(){close(fd);}
    Input(const Input&)=delete;
    void read_at(U start,char* data,size_t bytes)const {
        require(start<=size && bytes<=size-start,"Invalid gzip range");
        while(bytes) {
            ssize_t n=pread(fd,data,bytes,start);
            if(n<0 && errno==EINTR)continue;
            require(n>0,"Cannot read complete FASTQ range");
            start+=n;data+=n;bytes-=n;
        }
    }
    void verify()const {
        struct stat now{};
        require(!fstat(fd,&now) && now.st_size==initial.st_size
                && now.st_mtim.tv_sec==initial.st_mtim.tv_sec
                && now.st_mtim.tv_nsec==initial.st_mtim.tv_nsec
                && now.st_ctim.tv_sec==initial.st_ctim.tv_sec
                && now.st_ctim.tv_nsec==initial.st_ctim.tv_nsec,
                "FASTQ changed during partitioning");
    }
};

struct Member { U start; uint32_t compressed,plain; };
using Index=std::vector<Member>;
struct Reindex {};
uint32_t little(const char* p) {
    auto b=reinterpret_cast<const unsigned char*>(p);
    return uint32_t(b[0]) | (uint32_t(b[1])<<8) | (uint32_t(b[2])<<16) | (uint32_t(b[3])<<24);
}

// The cleaner writes conventional gzip headers (even for original IG input).
// Scan for its fixed prefix in parallel. A marker is only a candidate until
// the decoder has checked CRC, ISIZE and exact consumed length for each span.
Index candidates(const Input& in,unsigned threads) {
    constexpr U span=16*MiB;
    constexpr char marker[]="\x1f\x8b\x08\0\0\0\0\0";
    std::vector<Index> pieces((in.size+span-1)/span);
    parallel(pieces.size(),threads,[&](size_t j) {
        U begin=j*span,stop=std::min(begin+span,in.size);
        U left=begin?begin-4:0,right=std::min(stop+7,in.size);
        Buffer bytes(new char[right-left]);
        in.read_at(left,bytes.get(),right-left);
        auto& part=pieces[j];
        for(U p=begin;p<stop;) {
            auto hit=static_cast<const char*>(std::memchr(bytes.get()+(p-left),0x1f,stop-p));
            if(!hit)break;
            U offset=left+U(hit-bytes.get());
            if(right-offset>=8 && !std::memcmp(hit,marker,8)) {
                if(offset && offset<18)throw Reindex{};
                part.push_back({offset,0,offset?little(hit-4):0});
            }
            p=offset+1;
        }
    });
    Index out;
    for(auto& part:pieces)out.insert(out.end(),part.begin(),part.end());
    if(out.empty() || out.front().start!=0)throw Reindex{};
    char tail[4];in.read_at(in.size-4,tail,4);
    for(size_t j=0;j<out.size();++j) {
        U end=j+1<out.size()?out[j+1].start:in.size;
        U length=end-out[j].start;
        U plain=j+1<out.size()?out[j+1].plain:little(tail);
        if(length<18 || length>max_gzip || plain>max_plain)throw Reindex{};
        out[j].compressed=uint32_t(length);
        out[j].plain=uint32_t(plain);
    }
    return out;
}

struct Decoder {
    libdeflate_decompressor* codec=libdeflate_alloc_decompressor();
    Decoder(){require(codec,"Cannot allocate gzip decoder");}
    ~Decoder(){libdeflate_free_decompressor(codec);}
    Buffer decode(const Input& f,const Member& m) {
        Buffer raw(new char[m.compressed]),data(new char[std::max<uint32_t>(1,m.plain)]);
        f.read_at(m.start,raw.get(),m.compressed);
        size_t used=0,plain=0;
        if(libdeflate_gzip_decompress_ex(codec,raw.get(),m.compressed,data.get(),
                std::max<uint32_t>(1,m.plain),&used,&plain)!=LIBDEFLATE_SUCCESS
                || used!=m.compressed || plain!=m.plain)throw Reindex{};
        return data;
    }
};

// Exact recovery for nonstandard headers or accidental magic in a payload.
// Keep the unread tail, so a stream of small members is read only once.
Index sequential(const Input& f) {
    Decoder d;
    Index out;
    size_t cap=std::min(f.size,max_gzip);
    Buffer raw(new char[cap]),data(new char[max_plain]);
    size_t begin=0,end=0;
    U offset=0;
    while(offset<f.size) {
        if(begin==end) {
            begin=0;end=std::min<U>(cap,f.size-offset);
            f.read_at(offset,raw.get(),end);
        }
        size_t used=0,plain=0;
        auto status=libdeflate_gzip_decompress_ex(d.codec,raw.get()+begin,end-begin,
                data.get(),max_plain,&used,&plain);
        if(status!=LIBDEFLATE_SUCCESS) {
            size_t retained=end-begin;
            require(begin && retained<cap && offset+retained<f.size,
                    "Invalid gzip, CRC, truncated, trailing or oversized member");
            std::memmove(raw.get(),raw.get()+begin,retained);
            begin=0;end=std::min<U>(cap,f.size-offset);
            f.read_at(offset+retained,raw.get()+retained,end-retained);
            continue;
        }
        require(used>=18 && used<=end-begin && plain<=max_plain,"Invalid gzip member length");
        out.push_back({offset,uint32_t(used),uint32_t(plain)});
        begin+=used;offset+=used;
    }
    return out;
}

using View=std::string_view;
View line(const char*& p,const char* end) {
    auto lf=static_cast<const char*>(std::memchr(p,'\n',size_t(end-p)));
    require(lf && lf-p<=65536,"Truncated or oversized FASTQ line");
    View text(p,lf-p);p=lf+1;
    return text;
}
View read_name(View s,int mate) {
    require(s.size()>1 && s[0]=='@' && !std::memchr(s.data(),0,s.size()) &&
            !std::memchr(s.data(),'\r',s.size()),"Invalid FASTQ identifier");
    size_t split=0;
    while(split<s.size() && s[split]!=' ' && s[split]!='\t')++split;
    View id=s.substr(0,split);
    if(id.size()>=3 && id[id.size()-2]=='/' && (id.back()=='1'||id.back()=='2')) {
        require(id.back()=='0'+mate,"Reversed FASTQ mate suffix");
        id.remove_suffix(2);
    }
    while(split<s.size() && (s[split]==' ' || s[split]=='\t'))++split;
    if(split+1<s.size() && s[split+1]==':' && (s[split]=='1'||s[split]=='2'))
        require(s[split]=='0'+mate,"Reversed FASTQ mate annotation");
    require(id.size()>1,"Empty FASTQ identifier");
    return id;
}
struct Record {View id; unsigned length;};
Record record(const char*& p,const char* end,int mate) {
    View id=read_name(line(p,end),mate);
    View seq=line(p,end),sep=line(p,end),qual=line(p,end);
    require(!sep.empty() && sep[0]=='+' && seq.size()==qual.size() &&
            !seq.empty() && seq.size()<=4096,"Invalid FASTQ separator or read length");
    unsigned bad=0;
    for(size_t j=0;j<seq.size();++j) {
        unsigned char b=seq[j],q=qual[j];
        bad|=(b!='A') & (b!='C') & (b!='G') & (b!='T') & (b!='N');
        bad|=(q<33) | (q>126);
    }
    require(!bad,"Invalid base or Phred+33 character in cleaned FASTQ");
    return {id,unsigned(seq.size())};
}
using Lengths=std::vector<uint16_t>;
Lengths inspect(const Input& l,const Input& r,const Member& x,const Member& y) {
    Decoder codec;
    auto a=codec.decode(l,x),b=codec.decode(r,y);
    const char *p=a.get(),*q=b.get(),*pe=p+x.plain,*qe=q+y.plain;
    Lengths lengths;
    lengths.reserve(std::min(x.plain,y.plain)/256);
    while(p<pe && q<qe) {
        Record left=record(p,pe,1),right=record(q,qe,2);
        require(left.id==right.id,"FASTQ mates have different identifiers");
        lengths.push_back(uint16_t(left.length+right.length));
    }
    require(p==pe && q==qe,"Cleaned FASTQ member pair counts differ");
    return lengths;
}

struct Cut { U pairs; size_t member,row; };
std::vector<Cut> boundaries(const Input& l,const Input& r,const Index& x,const Index& y,
                            U expected,unsigned threads) {
    if(x.size()!=y.size())throw Reindex{};
    std::vector<Cut> cuts{{0,0,0}};
    U total=0,bases=0;
    for(size_t first=0; first<x.size();) {
        size_t stop=first;
        U budget=0;
        while(stop<x.size()) {
            U worst=U(x[stop].plain)+y[stop].plain+
                    std::max(x[stop].compressed,y[stop].compressed);
            if(stop>first && (budget+worst>3072*MiB || stop-first>=2048))break;
            budget+=worst;++stop;
        }
        std::vector<Lengths> batches(stop-first);
        parallel(stop-first,threads,[&](size_t i) {
            batches[i]=inspect(l,r,x[first+i],y[first+i]);
        });
        // BWA tests the threshold only after adding both complete reads.
        // Overshoot belongs to that batch and is NOT carried forward.
        for(size_t m=first;m<stop;++m) {
            const auto& lens=batches[m-first];
            for(size_t j=0;j<lens.size();++j) {
                ++total;bases+=lens[j];
                if(bases<K)continue;
                cuts.push_back(j+1==lens.size()?Cut{total,m+1,0}:Cut{total,m,j+1});
                bases=0;
            }
        }
        require(total<=expected,"FASTQ exceeds expected pair count");
        first=stop;
    }
    require(total==expected,"FASTQ does not match expected pair count");
    if(bases)cuts.push_back({total,x.size(),0});
    else cuts.back()={total,x.size(),0}; // retain any empty terminal members
    return cuts;
}

std::vector<size_t> choose(const std::vector<Cut>& cuts,unsigned parts) {
    size_t batches=cuts.size()-1;
    require(batches>=parts,"Fewer complete BWA batches than requested shards");
    std::vector<size_t> out{0};
    for(unsigned i=1;i<parts;++i) {
        U n=cuts.back().pairs,goal=(n/parts)*i+((n%parts)*i)/parts;
        size_t lo=out.back()+1,hi=batches-(parts-i);
        size_t k=std::lower_bound(cuts.begin()+lo,cuts.begin()+hi,goal,
                   [](const Cut& c,U target){return c.pairs<target;})-cuts.begin();
        if(k>lo && cuts[k].pairs>=goal && goal-cuts[k-1].pairs<=cuts[k].pairs-goal)--k;
        out.push_back(k);
    }
    out.push_back(batches);
    return out;
}

std::string filename(unsigned index,int mate) {
    return "part0"+std::to_string(index)+".R"+std::to_string(mate)+".fq.gz";
}
struct Output {
    int fd;
    explicit Output(const std::string& path):fd(open(path.c_str(),O_WRONLY|O_EXCL|O_CREAT|O_CLOEXEC,0600)){
        require(fd>=0,"Cannot create private shard output");
    }
    ~Output(){if(fd>=0)close(fd);}
    void finish() {
        int file=fd;fd=-1;
        require(!close(file),"Cannot close shard output");
    }
    void append(const char* p,size_t size) {
        while(size) {
            ssize_t done=write(fd,p,size);
            if(done<0 && errno==EINTR)continue;
            require(done>0,"Cannot write complete FASTQ shard");
            p+=done;size-=done;
        }
    }
};

void slice(const Input& in,const Member& m,size_t start,size_t stop,Output& out) {
    Decoder codec;
    auto records=codec.decode(in,m);
    const char *p=records.get(),*end=p+m.plain;
    auto advance=[&](size_t n) {
        for(size_t j=0;j<n;++j)for(int field=0;field<4;++field)line(p,end);
    };
    advance(start);
    const char* left=p;
    if(stop) { require(stop>start,"Invalid shard cut");advance(stop-start); }
    else p=end;
    require(left<p,"Empty compressed boundary");
    std::unique_ptr<libdeflate_compressor,decltype(&libdeflate_free_compressor)> encoder(
        libdeflate_alloc_compressor(2),libdeflate_free_compressor);
    require(bool(encoder),"Cannot allocate shard compressor");
    size_t cap=libdeflate_gzip_compress_bound(encoder.get(),p-left);
    Buffer block(new char[cap]);
    size_t n=libdeflate_gzip_compress(encoder.get(),left,p-left,block.get(),cap);
    require(n>0,"Cannot compress shard boundary");
    out.append(block.get(),n);
}

void emit(const Input& in,const Index& index,Cut left,Cut right,const std::string& path) {
    Output out(path);
    if(left.member==right.member) {
        slice(in,index.at(left.member),left.row,right.row,out);
    } else {
        if(left.row)slice(in,index.at(left.member++),left.row,0,out);
        auto off=[&](size_t k){return k<index.size()?index[k].start:in.size;};
        U pos=off(left.member),end=off(right.member);
        // Copy complete gzip members directly when supported by the source
        // and destination filesystems. Fall back at the first uncopied byte.
#ifdef SYS_copy_file_range
        while(pos<end) {
            int64_t off=static_cast<int64_t>(pos);
            ssize_t done=syscall(SYS_copy_file_range,in.fd,&off,out.fd,nullptr,
                                 size_t(std::min<U>(end-pos,64*MiB)),0);
            if(done<0 && errno==EINTR)continue;
            if(done<=0)break;
            pos+=done;
        }
#endif
        if(pos<end) {
            Buffer buffer(new char[8*MiB]);
            while(pos<end) {
                size_t n=std::min<U>(end-pos,8*MiB);
                in.read_at(pos,buffer.get(),n);out.append(buffer.get(),n);pos+=n;
            }
        }
        if(right.row)slice(in,index.at(right.member),0,right.row,out);
    }
    out.finish();
}
} // namespace

int main(int argc,char** argv) {
    try {
        require(argc==7,"Usage: shards R1.fq.gz R2.fq.gz NEW_OUTDIR EXPECTED_PAIRS PARTS THREADS");
        const U pairs=number(argv[4],1,INT64_MAX/2);
        const unsigned parts=number(argv[5],2,6),threads=number(argv[6],1,64);
        Input r1(argv[1]),r2(argv[2]);
        require(r1.initial.st_dev!=r2.initial.st_dev || r1.initial.st_ino!=r2.initial.st_ino,
                "FASTQ mates refer to the same file");
        Index a,b;
        std::vector<Cut> cuts;
        try {
            a=candidates(r1,threads);b=candidates(r2,threads);
            cuts=boundaries(r1,r2,a,b,pairs,threads);
        } catch(const Reindex&) {
            a=sequential(r1);b=sequential(r2);
            require(a.size()==b.size(),"Paired gzip member counts differ");
            cuts=boundaries(r1,r2,a,b,pairs,threads);
        }
        const auto plan=choose(cuts,parts);
        r1.verify();r2.verify();
        const std::string directory=argv[3];
        require(!mkdir(directory.c_str(),0700),"Cannot create fresh private output directory");
        parallel(2*parts,threads,[&](size_t task) {
            unsigned i=task/2;
            emit(task%2?r2:r1,task%2?b:a,cuts[plan[i]],cuts[plan[i+1]],
                 directory+"/"+filename(i,1+task%2));
        });
        r1.verify();r2.verify();
        std::cout<<"{\"schema\":1,\"batch_bases\":"<<K<<",\"pairs\":"<<pairs
                 <<",\"batches\":"<<cuts.size()-1<<",\"shards\":[";
        for(unsigned i=0;i<parts;++i) {
            U first=cuts[plan[i]].pairs,count=cuts[plan[i+1]].pairs-first;
            if(i)std::cout<<",";
            std::cout<<"{\"index\":"<<i<<",\"first_read\":"<<2*first
                     <<",\"first_pair\":"<<first<<",\"pairs\":"<<count
                     <<",\"batches\":"<<plan[i+1]-plan[i]
                     <<",\"r1\":\""<<filename(i,1)<<"\",\"r2\":\""<<filename(i,2)<<"\"}";
        }
        std::cout<<"]}\n";
        return std::cout.flush()?0:1;
    } catch(const std::exception& e) {
        std::cerr<<"BWA shard creation failed: "<<e.what()<<'\n';
    } catch(...) {
        std::cerr<<"BWA shard creation failed: inconsistent gzip member boundaries\n";
    }
    return 1;
}
