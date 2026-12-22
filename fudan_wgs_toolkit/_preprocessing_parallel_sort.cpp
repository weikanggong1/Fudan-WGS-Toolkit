// Parallel coordinate-preserving duplicate marking for single-library BWA BAM.
// The 0.7.1 compatibility contract includes encounters in coordinate input
// order, spill populations and the tie permutations, not only the score.
// References: biod/sambamba v0.7.1 markdup, Xinok's public-domain unstable
// sort, and the LDC 1.20 Phobos multiway-merge heap. No D runtime required.
#include <htslib/sam.h>
#include <htslib/bgzf.h>
#include <libdeflate.h>
#include <omp.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <iostream>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>
using namespace std;
namespace {
using U=uint32_t;
using L=uint64_t;
using Byte=unsigned char;
using Clock=chrono::steady_clock;
constexpr size_t MiB=1ul<<20;
constexpr size_t GiB=1024*MiB;
static void need(bool ok,const char* reason) {if(!ok)throw runtime_error(reason);}
static double elapsed(Clock::time_point start){
    return chrono::duration<double>(Clock::now()-start).count();
}
static U u32(const Byte* p){U v;memcpy(&v,p,4);return v;}
static U u16(const Byte* p){return U(p[0])|(U(p[1])<<8);}
struct Block {L disk,raw;U len,bytes;};
struct File {
    int fd;
    explicit File(const char* path,int mode):fd(open(path,mode,0600)){need(fd>=0,"Cannot open BAM");}
    ~File(){if(fd>=0)::close(fd);}
    void finish(){int f=fd;fd=-1;need(::close(f)==0,"Output close failed");}
};
bool transfer(int fd,Byte* buf,size_t size,L start,bool put) {
    while(size) {
        ssize_t done=put?pwrite(fd,buf,size,start):pread(fd,buf,size,start);
        if(done<0&&errno==EINTR)continue;
        if(done<=0)return false;
        start+=done;buf+=done;size-=done;
    }
    return true;
}
struct Packed {
    vector<Block> blocks;
    unique_ptr<Byte[]> input;
    size_t size=0,total=0,first=0;
    int refs=0;
    string rg;
    U hash_m=1,hash_b=0;
    Packed(const char* name,size_t limit) {
        File file(name,O_RDONLY);
        struct stat s{};need(!fstat(file.fd,&s)&&S_ISREG(s.st_mode)&&s.st_size>0,"Empty/non-regular input");
        size=s.st_size;need(size<limit/2,"Input BAM too large for the requested memory budget");
        unique_ptr<htsFile,decltype(&hts_close)> h(hts_open(name,"rb"),hts_close);
        need(h&&h->format.format==bam&&hts_check_EOF(h.get())==1,"Require complete BGZF BAM input");
        unique_ptr<sam_hdr_t,decltype(&sam_hdr_destroy)> hd(sam_hdr_read(h.get()),sam_hdr_destroy);
        need(hd&&sam_hdr_count_lines(hd.get(),"RG")==1,"Exactly one read group is required");
        const char* id=sam_hdr_line_name(hd.get(),"RG",0);need(id&&*id,"Invalid read group");
        rg=id;refs=sam_hdr_nref(hd.get());need(refs>0,"Missing sequence dictionary");
        for(Byte c:rg){hash_m*=37;hash_b=(hash_b+c)*37;}
        const L vo=bgzf_tell(h->fp.bgzf);
        input.reset(new Byte[size]);
        atomic<bool> fail{false};
        constexpr size_t stride=16*MiB;
        #pragma omp parallel for schedule(dynamic,1) num_threads(min(16,omp_get_max_threads()))
        for(size_t pos=0;pos<size;pos+=stride)
            if(!transfer(file.fd,input.get()+pos,min(stride,size-pos),pos,false))fail=true;
        need(!fail,"Cannot read full BAM");
        const Byte eof[]={31,139,8,4,0,0,0,0,0,255,6,0,66,67,2,0,27,0,3,0,0,0,0,0,0,0,0,0};
        need(size>sizeof(eof)&&!memcmp(input.get()+size-sizeof(eof),eof,sizeof(eof)),"Missing BAM terminator");
        for(size_t pos=0;pos<size;) {
            const Byte* p=input.get()+pos;
            need(size-pos>=28&&u32(p)==0x04088b1f&&u16(p+10)==6&&u32(p+12)==0x00024342,"Unsupported BGZF framing");
            U bytes=u16(p+16)+1;
            need(bytes>=28&&bytes<=size-pos,"Truncated BAM block");
            U len=u32(p+bytes-4);
            need(len<=BGZF_BLOCK_SIZE,"Unexpected uncompressed BAM block size");
            if(pos==(vo>>16)){need((vo&65535)<=len,"Invalid BAM header end");first=total+(vo&65535);}
            blocks.push_back({pos,total,len,bytes});
            total+=len;pos+=bytes;
        }
        need(first>0&&first<=total&&blocks.back().len==0,"Missing BAM header or terminator");
    }
    void decode(size_t start,size_t stop,Byte* dest) const {
        atomic<bool> fail{false};
        #pragma omp parallel
        {
            auto* dec=libdeflate_alloc_decompressor();
            #pragma omp for schedule(dynamic,8)
            for(size_t i=start;i<stop;++i) {
                auto& b=blocks[i];size_t used=0,got=0;
                if(!dec||libdeflate_gzip_decompress_ex(dec,input.get()+b.disk,b.bytes,
                    dest+(b.raw-blocks[start].raw),b.len,&used,&got)!=LIBDEFLATE_SUCCESS||
                    used!=b.bytes||got!=b.len)fail=true;
            }
            if(dec)libdeflate_free_decompressor(dec);
        }
        need(!fail,"BAM decompression, CRC or length mismatch");
    }
};
// Each raw record is preserved verbatim apart from the 0x400 bit. Annotation
// and mate metadata never undergo a text round trip.
struct Row {L raw;int tid,pos,end;U flags;};
struct End {L key;U id,score;};
struct Info {
    End x;
    const char* name;
    U length,bucket;
    bool paired;
};
static bool inspect(const Packed& p,const Byte* raw,L location,U id,Row& row,Info& info) {
    U len=u32(raw);const Byte* b=raw+4;
    if(len<32)return false;
    int tid=int(u32(b)),pos=int(u32(b+4));U name=b[8],n=u16(b+12),flag=u16(b+14),l=u32(b+16);
    if(tid < -1 || tid>=p.refs || !name || l>1000000 || 32ul+name+4ul*n+(l+1)/2+l>len || b[31+name])return false;
    auto* ops=b+32+name;U span=0,left=0,right=0;
    bool lead=true;
    for(U i=0;i<n;++i) {
        U v=u32(ops+i*4),op=v&15,ct=v>>4;
        if(op>BAM_CDIFF||ct==0)return false;
        if(bam_cigar_type(op)&2)span+=ct;
        bool clip=op==BAM_CSOFT_CLIP||op==BAM_CHARD_CLIP;
        if(!clip){lead=false;right=0;}
        else {if(lead)left+=ct;right+=ct;}
    }
    row={location,tid,pos,pos+int(max(U(1),span)),flag};
    info.name=nullptr;
    if(tid<0||(flag&(BAM_FUNMAP|BAM_FSECONDARY|BAM_FSUPPLEMENTARY)))return true;
    if(pos<0||!span||!l||name<2||n==65535)return false;
    bam1_t r{};r.data=const_cast<Byte*>(b+32);r.l_data=len-32;r.core.l_qname=name;
    r.core.n_cigar=n;r.core.l_qseq=l;
    auto* rg=bam_aux_get(&r,"RG");
    if(!rg||*rg!='Z'||strcmp(bam_aux2Z(rg),p.rg.c_str()))return false;
    const Byte* q=ops+4*n+(l+1)/2;
    U score=0;
    #pragma omp simd reduction(+:score)
    for(U j=0;j<l;++j)score+=q[j]>=15?q[j]:0;
    const bool reverse=flag&BAM_FREVERSE;
    const int64_t coord=reverse?int64_t(pos)+span+right:int64_t(pos)-left;
    if(coord<INT32_MIN||coord>INT32_MAX)return false;
    const L key=(L(tid)<<33)|(L(U(coord)^0x80000000u)<<1)|L(reverse);
    const Byte* qname=b+32;
    U hash=0;
    for(U j=0;j<name-1;++j)hash=(hash+qname[j])*37;
    info={{key,id,score},reinterpret_cast<const char*>(qname),name-1,
           (hash*p.hash_m+p.hash_b)&1023u,bool((flag&BAM_FPAIRED)&&!(flag&BAM_FMUNMAP))};
    return true;
}

struct Pair {
    L first,other;
    U i,j,score;
    bool operator<(const Pair& b)const{return first!=b.first?first<b.first:other<b.other;}
    bool same(const Pair& b)const{return first==b.first&&other==b.other;}
};
struct Fragment {
    End x;bool unresolved;
    bool operator<(const Fragment& b)const{return x.key<b.x.key;}
};
struct Named { End x; string name; };
struct Pairing {
    array<Named,1024> table{};
    vector<Named> overflow,late;
    vector<Pair> pairs;
    vector<Fragment> singles;
    L filtered=0,collisions=0,orphan=0;
    static constexpr size_t group=200000;
    Pairing(){overflow.reserve(group);}
    void pair(End a,End b) {
        if(b.key<a.key)swap(a,b);
        // The strand of the second end precedes its chromosome and coordinate.
        pairs.push_back({a.key,(b.key>>1)|(b.key<<63),a.id,b.id,a.score+b.score});
    }
    void resolve(vector<Named>& names,bool final) {
        sort(names.begin(),names.end(),[](const Named& a,const Named& b){return a.name<b.name;});
        size_t i=0;
        while(i<names.size()) {
            if(i+1<names.size()&&names[i].name==names[i+1].name) {
                need(i+2==names.size()||names[i].name!=names[i+2].name,"Ambiguous repeated primary read name");
                pair(names[i].x,names[i+1].x);i+=2;
            } else {
                if(final){singles.push_back({names[i].x,true});++orphan;}
                else late.push_back(move(names[i]));
                ++i;
            }
        }
        names.clear();
    }
    void add(const Info& v) {
        if(!v.name)return;
        ++filtered;
        if(!v.paired){singles.push_back({v.x,false});return;}
        auto& slot=table[v.bucket];
        if(!slot.name.empty()) {
            if(slot.name.size()==v.length&&!memcmp(slot.name.data(),v.name,v.length)) {
                pair(slot.x,v.x);slot.name.clear();return;
            }
            ++collisions;
            if(overflow.size()==group)resolve(overflow,false);
            overflow.push_back(move(slot));
        }
        slot.name.assign(v.name,v.length);slot.x=v.x;
    }
    void close() {
        for(auto& slot:table)if(!slot.name.empty())late.push_back(move(slot));
        for(auto& slot:overflow)late.push_back(move(slot));
        resolve(late,true);
        vector<Named>().swap(late);
        vector<Named>().swap(overflow);
        need(pairs.size()*2+singles.size()==filtered,"Read collation did not conserve the mapped primary count");
    }
};

// Compatibility ordering for equal-score representatives. The median-of-five
// permutation and the 32-item insertion threshold match Xinok's public-domain
// ordering. Changing either changes tied winners even when the keys still sort.
template<class T> void heap_finish(T* x,size_t count) {
    auto lower=[&](size_t root,size_t n) {
        T value=x[root];size_t k=root;
        while(2*k+1<n) {
            size_t child=2*k+1;
            if(child+1<n && x[child]<x[child+1])++child;
            x[k]=x[child];k=child;
        }
        while(k>root && x[(k-1)/2]<value){x[k]=x[(k-1)/2];k=(k-1)/2;}
        x[k]=value;
    };
    for(size_t i=count/2;i;--i)lower(i-1,count);
    for(size_t i=count;i>1;--i){swap(x[0],x[i-1]);lower(0,i-1);}
}
template<class T> void permute(T* x,size_t n,long double depth) {
    if(n<=32) {
        for(size_t k=1;k<n;++k) {
            T next=x[k];size_t i=k;
            while(i&&next<x[i-1]){x[i]=x[i-1];--i;}
            x[i]=next;
        }
        return;
    }
    if(depth<1){heap_finish(x,n);return;}
    const size_t quarter=n/4,mid=n/2;
    T &a=x[0],&b=x[quarter],&c=x[mid],&d=x[mid+quarter],&e=x[n-1];
    if(b<a)swap(a,b);
    if(e<d)swap(d,e);
    if(d<a) {
        swap(a,d);swap(b,d);
        // Original three-cycle is (a,b,d) <- (d,a,b).
        if(e<c){swap(c,d);swap(d,e);}
        else swap(c,d);
    }else if(c<b)swap(b,c);
    if(d<b){swap(b,d);swap(c,e);}
    if(d<c)swap(c,d);
    swap(x[1],b);swap(x[2],c);swap(x[n-2],d);
    size_t l=3,r=n-3;
    const T pivot=x[2];
    while(l<r) {
        if(pivot<x[l])swap(x[l],x[r--]);else ++l;
        if(x[r]<pivot)swap(x[l++],x[r]);else --r;
    }
    if(!(pivot<x[l]))++l;
    swap(x[l-1],x[2]);
    const long double step=depth/1.5L;
    if(n>=65536) {
        #pragma omp task firstprivate(x,l,step)
        permute(x,l-1,step);
        permute(x+l,n-l,step);
        #pragma omp taskwait
    }else{permute(x,l-1,step);permute(x+l,n-l,step);}
}
template<class T> struct Ordered {
    vector<T>& data;
    struct Run {size_t pos,stop;};
    vector<Run> q;
    bool lt(size_t a,size_t b)const{return data[q[a].pos]<data[q[b].pos];}
    Ordered(vector<T>& v,size_t capacity):data(v) {
        for(size_t i=0;i<v.size();i+=capacity)q.push_back({i,min(v.size(),i+capacity)});
        #pragma omp parallel
        #pragma omp single
        {
            for(Run x:q) {
                #pragma omp task firstprivate(x)
                permute(data.data()+x.pos,x.stop-x.pos,x.stop-x.pos);
            }
        }
        for(size_t i=q.size()/2;i-->0;) {
            for(size_t k=i;k*2+1<q.size();) {
                size_t c=k*2+1;if(c+1<q.size()&&!lt(c,c+1))++c;
                if(!lt(c,k))break;
                swap(q[c],q[k]);k=c;
            }
        }
    }
    bool empty()const{return q.empty();}
    T& top(){return data[q[0].pos];}
    void rise(size_t k) {
        while(k&&lt(k,(k-1)/2)) {
            swap(q[k],q[(k-1)/2]);k=(k-1)/2;
        }
    }
    void next() {
        if(q.size()==1){if(++q[0].pos==q[0].stop)q.pop_back();return;}
        Run last=q.front();q.front()=q.back();q.pop_back();
        size_t i=0;
        while(i*2+1<q.size()) {
            size_t c=i*2+1;
            // Phobos removes and reinserts the winning run, selecting the
            // right child on equality in both the initial and removal heaps.
            if(c+1<q.size()&&!lt(c,c+1))++c;
            swap(q[i],q[c]);i=c;
        }
        rise(i);
        if(++last.pos!=last.stop){q.push_back(last);rise(q.size()-1);}
    }
};
struct Results {
    L duplicates=0,groups=0,ties=0,cross=0,crossdup=0;
    vector<Byte> flags;
    explicit Results(size_t n):flags(n){}
    void mark(U i){need(!flags[i],"Duplicate assignment repeated");flags[i]=1;++duplicates;}
    void collect(Pairing& pq,size_t size) {
        Ordered<Pair> pairs(pq.pairs,size/40);
        Ordered<Fragment> frags(pq.singles,size/32);
        unordered_set<L> occupied;
        if(!pq.singles.empty()) {
            for(auto& f:pq.singles)if(!f.unresolved)occupied.insert(f.x.key);
        }
        unordered_set<L> covered;
        while(!pairs.empty()) {
            Pair best=pairs.top();pairs.next();
            L mate=(best.other<<1)|(best.other>>63);
            if(!occupied.empty()){
                if(occupied.count(best.first))covered.insert(best.first);
                if(occupied.count(mate))covered.insert(mate);
            }
            ++groups;
            const bool crossref=(best.first>>33)!=(mate>>33);
            bool tied=false;
            if(crossref)++cross;
            while(!pairs.empty()&&best.same(pairs.top())) {
                Pair candidate=pairs.top();pairs.next();
                if(candidate.score>best.score){swap(best,candidate);tied=false;}
                else if(candidate.score==best.score)tied=true;
                mark(candidate.i);mark(candidate.j);
                if(crossref){++cross;crossdup+=2;}
            }
            if(tied)++ties;
        }
        while(!frags.empty()) {
            auto best=frags.top();frags.next();
            bool hasPair=best.unresolved||covered.count(best.x.key);
            bool tied=false;
            while(!frags.empty()&&best.x.key==frags.top().x.key) {
                auto item=frags.top();frags.next();
                if(item.unresolved) {hasPair=true;continue;}
                if(best.unresolved){best=item;continue;}
                if(item.x.score>best.x.score){swap(best,item);tied=false;}
                else if(item.x.score==best.x.score)tied=true;
                mark(item.x.id);
            }
            if(hasPair&&!best.unresolved)mark(best.x.id);
            if(tied&&!hasPair)++ties;
        }
    }
};

constexpr size_t maxRecord=8*MiB;
struct Data {
    vector<Row> rows;
    Pairing pq;
    L maximum=0;
    void ingest(const Packed& file,size_t batch,size_t limit) {
        unique_ptr<Byte[]> raw(new Byte[batch*BGZF_BLOCK_SIZE+maxRecord]);
        size_t carry=0;
        vector<U> offsets;
        vector<Info> metadata;
        const size_t estimate=min<L>(file.total/135+1024,UINT32_MAX);
        rows.reserve(estimate);
        pq.pairs.reserve(estimate/2);
        int previous=-1,previousPos=-1;
        for(size_t i=0;i<file.blocks.size();) {
            const size_t j=min(i+batch,file.blocks.size());
            const size_t base=file.blocks[i].raw-carry;
            const size_t end=(j==file.blocks.size()?file.total:file.blocks[j].raw)-base;
            file.decode(i,j,raw.get()+carry);
            size_t k=file.first>base?file.first-base:0;
            offsets.clear();
            while(k+4<=end) {
                const size_t n=4ul+u32(raw.get()+k);
                need(n>=36&&n<=maxRecord,"Unsupported or corrupt BAM record length");
                if(n>end-k)break;
                offsets.push_back(U(k));k+=n;
            }
            const size_t first=rows.size(),n=offsets.size();
            need(first+n<=UINT32_MAX,"More than 2^32-1 alignments");
            rows.resize(first+n);metadata.resize(n);
            atomic<bool> fail{false};
            #pragma omp parallel for schedule(static)
            for(size_t t=0;t<n;++t) {
                U off=offsets[t];
                if(!inspect(file,raw.get()+off,base+off,U(first+t),rows[first+t],metadata[t]))fail=true;
            }
            need(!fail,"Invalid BAM record, missing read group or unsupported alignment");
            for(size_t t=0;t<n;++t) {
                auto& r=rows[first+t];
                if(r.tid>=0) {
                    need(r.tid>previous||(r.tid==previous&&r.pos>=previousPos),"BAM is not coordinate sorted");
                    previous=r.tid;previousPos=r.pos;
                }
                pq.add(metadata[t]);
            }
            carry=end>k?end-k:0;
            need(carry<=maxRecord,"Oversized BAM carry");
            if(carry)memmove(raw.get(),raw.get()+k,carry);
            i=j;
            const L used=file.size+rows.size()*sizeof(Row)+pq.pairs.size()*sizeof(Pair)+
                pq.singles.size()*sizeof(Fragment)+pq.late.size()*128+file.blocks.size()*sizeof(Block)+
                end+metadata.size()*sizeof(Info)+rows.size();
            maximum=max(maximum,used);
            need(used<limit,"Insufficient markdup memory budget");
            if((i/batch)%10==0 || i==file.blocks.size())
                cerr<<"collated "<<rows.size()<<" alignments, "<<pq.pairs.size()<<" pairs\n";
        }
        need(!carry,"Truncated BAM record");pq.close();
    }
};

void write_bam(Packed& file,const Data& data,const Results& result,size_t batch,const char* out,const char* bai) {
    File target(out,O_WRONLY|O_CREAT|O_EXCL);
    unique_ptr<Byte[]> raw(new Byte[batch*BGZF_BLOCK_SIZE]);
    unique_ptr<Byte[]> encoded(new Byte[batch*65536]);
    vector<U> sizes(batch);
    vector<L> disk(file.blocks.size());
    L dest=0;
    size_t ordinal=0;
    const size_t blocks=file.blocks.size();
    for(size_t first=0;first<blocks;) {
        const size_t stop=min(first+batch,blocks);
        const L base=file.blocks[first].raw;
        const L bound=stop<blocks?file.blocks[stop].raw:file.total;
        file.decode(first,stop,raw.get());
        size_t last=ordinal;
        while(last<data.rows.size()&&data.rows[last].raw+19<bound)++last;
        #pragma omp parallel for schedule(static)
        for(size_t i=ordinal;i<last;++i) {
            const auto& r=data.rows[i];
            if(!(r.flags&(BAM_FSECONDARY|BAM_FSUPPLEMENTARY))) {
                auto& byte=raw[r.raw+19-base];
                byte=(byte&~4u)|(result.flags[i]?4u:0u);
            }
        }
        ordinal=last;
        atomic<bool> bad{false};
        #pragma omp parallel for schedule(dynamic,8)
        for(size_t i=first;i<stop;++i) {
            const auto& b=file.blocks[i];
            auto* dst=encoded.get()+(i-first)*65536;
            size_t n=65536;
            if(!b.len){memcpy(dst,file.input.get()+b.disk,b.bytes);n=b.bytes;}
            else if(bgzf_compress(dst,&n,raw.get()+(b.raw-base),b.len,1)<0 || !n || n>65536)bad=true;
            sizes[i-first]=U(n);
        }
        need(!bad,"BGZF encoder failed");
        for(size_t i=first;i<stop;++i){disk[i]=dest;dest+=sizes[i-first];}
        // Compact groups of blocks privately so output writes stay large.
        constexpr size_t group=256;
        #pragma omp parallel for schedule(dynamic,1) num_threads(min(12,omp_get_max_threads()))
        for(size_t i=first;i<stop;i+=group) {
            Byte* packed=encoded.get()+(i-first)*65536;size_t n=0;
            for(size_t b=i;b<min(i+group,stop);++b) {
                memmove(packed+n,encoded.get()+(b-first)*65536,sizes[b-first]);
                n+=sizes[b-first];
            }
            if(!transfer(target.fd,packed,n,disk[i],true))bad=true;
        }
        need(!bad,"Cannot write complete BAM");
        first=stop;
        if((first/batch)%10==0 || first==blocks)cerr<<"wrote "<<ordinal<<" alignments\n";
    }
    need(ordinal==data.rows.size()&&fsync(target.fd)==0,"Incomplete output BAM");target.finish();
    size_t cursor=0;
    auto vo=[&](L rawpos) {
        while(cursor+1<blocks && file.blocks[cursor+1].raw<=rawpos)++cursor;
        const L low=rawpos-file.blocks[cursor].raw;
        need(low<65536,"Invalid BAM virtual offset");
        return (disk[cursor]<<16)|low;
    };
    unique_ptr<hts_idx_t,decltype(&hts_idx_destroy)> idx(
        hts_idx_init(file.refs,HTS_FMT_BAI,vo(file.first),14,5),hts_idx_destroy);
    need(bool(idx),"Cannot create BAI");
    for(size_t i=0;i<data.rows.size();++i) {
        auto& r=data.rows[i];
        const L next=i+1==data.rows.size()?file.total:data.rows[i+1].raw;
        need(!hts_idx_push(idx.get(),r.tid,r.pos,r.end,vo(next),!(r.flags&BAM_FUNMAP)),
             "Cannot index alignment");
    }
    need(!hts_idx_finish(idx.get(),vo(file.total))&&!hts_idx_save_as(idx.get(),out,bai,HTS_FMT_BAI),
         "BAI finalization failed");
}
void main_mark(char** argv) {
    int threads=stoi(argv[5]);size_t limit=stoull(argv[6])*GiB;
    int sort_mib=stoi(argv[7]);
    need(threads>=1&&threads<=256&&limit>=4*GiB&&sort_mib>=1&&sort_mib<=65536,
         "Invalid markdup budget");
    omp_set_dynamic(0);omp_set_num_threads(threads);
    size_t batch=min<size_t>(16384,(limit/GiB)*512);
    auto start=Clock::now();
    Packed file(argv[1],limit);
    double loaded=elapsed(start);
    cerr<<"BGZF blocks "<<file.blocks.size()<<" bytes "<<file.size<<" load "<<loaded<<endl;
    Data data;data.ingest(file,batch,limit);
    double parsed=elapsed(start);
    cerr<<"paired "<<data.pq.pairs.size()<<" fragments "<<data.pq.singles.size()
        <<" collisions "<<data.pq.collisions<<" elapsed "<<parsed<<endl;
    Results result(data.rows.size());result.collect(data.pq,L(sort_mib)<<18);
    double decided=elapsed(start);
    cerr<<"identified "<<result.duplicates<<" duplicates, tied groups "<<result.ties<<" elapsed "<<decided<<endl;
    write_bam(file,data,result,batch,argv[2],argv[3]);
    struct rusage usage{};getrusage(RUSAGE_SELF,&usage);
    double done=elapsed(start);
    ofstream out(argv[4]);out.exceptions(ios::badbit|ios::failbit);
    out<<"{\"schema\":1,\"algorithm\":\"coordinate_markdup_sambamba_071\","
       <<"\"total_records\":"<<data.rows.size()<<",\"mapped_primary\":"<<data.pq.filtered
       <<",\"pairs\":"<<data.pq.pairs.size()<<",\"fragments\":"<<data.pq.singles.size()
       <<",\"unmatched\":"<<data.pq.orphan<<",\"cross_contig_pairs\":"<<result.cross
       <<",\"cross_contig_duplicates\":"<<result.crossdup<<",\"duplicates\":"<<result.duplicates
       <<",\"pair_groups\":"<<result.groups<<",\"tied_groups\":"<<result.ties
       <<",\"hash_collisions\":"<<data.pq.collisions<<",\"threads\":"<<threads
       <<",\"sort_buffer_mib\":"<<sort_mib<<",\"peak_rss_bytes\":"<<(L(usage.ru_maxrss)*1024)
       <<",\"load_seconds\":"<<loaded<<",\"decode_collate_seconds\":"<<parsed-loaded
       <<",\"sort_decide_seconds\":"<<decided-parsed<<",\"encode_index_seconds\":"<<done-decided
       <<",\"wall_seconds\":"<<done<<"}\n";
    out.close();
}
} // namespace
int main(int argc,char** argv) {
    try {
        need(argc==8,"Expected sorted BAM, output BAM, output BAI, report, threads, memory GiB, sort buffer MiB");
        main_mark(argv);return 0;
    }catch(const exception& e){cerr<<"markdup: "<<e.what()<<endl;return 1;}
}
