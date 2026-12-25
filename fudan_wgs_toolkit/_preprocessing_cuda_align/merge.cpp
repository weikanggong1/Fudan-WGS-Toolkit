// Merge BWA batches without translating or reattaching any optional tag.
// All streams are made by the same command and sample, in input order.
#include <htslib/sam.h>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <stdexcept>
#include <tuple>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
using namespace std;
static void check(bool ok,const char* reason){if(!ok)throw runtime_error(reason);}
using File=unique_ptr<htsFile,decltype(&hts_close)>;
using Header=unique_ptr<sam_hdr_t,decltype(&sam_hdr_destroy)>;
using Record=unique_ptr<bam1_t,decltype(&bam_destroy1)>;
using Key=tuple<uint32_t,int64_t,bool>;
static Key key(const bam1_t* b) {return {uint32_t(b->core.tid),int64_t(b->core.pos),bool(bam_is_rev(b))};}
static string read_group(sam_hdr_t* h) {
    check(sam_hdr_count_lines(h,"RG")==1,"Expected one read group");
    kstring_t line={0,0,nullptr};
    check(!sam_hdr_find_line_pos(h,"RG",0,&line),"Missing read group header");
    string data(line.s,line.l);free(line.s);return data;
}
// Keep decoding off the one thread responsible for coordinate ties and
// indexing. Each pipe owns just three reusable blocks (filling, ready,
// consuming). Exchange their buffers only at block boundaries.
struct Block {
    vector<Record> rows;
    size_t count=0;
    Block() {
        rows.reserve(1024);
        for(int i=0;i<1024;++i) {
            rows.emplace_back(bam_init1(),bam_destroy1);
            check(bool(rows.back()),"Cannot allocate BAM read buffer");
        }
    }
};
struct Source {
    File file;
    Header header;
    Block current, pending;
    size_t index=0;
    mutex gate;
    condition_variable changed;
    bool ready=false,stopping=false;
    exception_ptr error;
    thread reader;
    bam1_t* row=nullptr;
    explicit Source(const char* path):file(hts_open(path,"rb"),hts_close),header(nullptr,sam_hdr_destroy) {
        check(bool(file),"Could not open sorted pipe");
        header.reset(sam_hdr_read(file.get()));
        check(bool(header),"Missing input BAM header");
    }
    ~Source() {
        if(!reader.joinable())return;
        {
            lock_guard<mutex> lock(gate);
            stopping=true;
        }
        changed.notify_one();
        reader.join();
    }
    void prefetch() {
        try {
            Block next;
            bool eof=false;
            for(;;) {
                next.count=0;
                while(!eof && next.count<next.rows.size()) {
                    int rc=sam_read1(file.get(),header.get(),next.rows[next.count].get());
                    check(rc>=-1,"Sorted pipe decode failure");
                    if(rc==-1)eof=true;
                    else ++next.count;
                }
                const bool last=next.count==0;
                unique_lock<mutex> lock(gate);
                changed.wait(lock,[&]{return !ready || stopping;});
                if(stopping)return;
                swap(next,pending);
                ready=true;
                lock.unlock();
                changed.notify_one();
                if(last)return;
            }
        } catch(...) {
            lock_guard<mutex> lock(gate);
            error=current_exception();
            changed.notify_one();
        }
    }
    void advance() {
        if(index==current.count) {
            unique_lock<mutex> lock(gate);
            changed.wait(lock,[&]{return ready || error;});
            if(error)rethrow_exception(error);
            swap(current,pending);
            ready=false;
            index=0;
            lock.unlock();
            changed.notify_one();
        }
        row=current.count ? current.rows[index++].get() : nullptr;
    }
};
static int run(int argc,char**argv) {
    check(argc==5||argc==6,"Expected output, compression threads and two or three sorted pipes");
    vector<unique_ptr<Source>> sources;
    for(int i=3;i<argc;++i)sources.emplace_back(new Source(argv[i]));
    Header out_header(sam_hdr_dup(sources[0]->header.get()),sam_hdr_destroy);
    auto* h=out_header.get();
    check(h,"Cannot copy BAM header");
    string rg=read_group(h);
    for(auto& src:sources) {
        auto* other=src->header.get();
        check(h->n_targets==other->n_targets && rg==read_group(other),"Mismatched BAM dictionaries or read groups");
        for(int j=0;j<h->n_targets;++j)
            check(h->target_len[j]==other->target_len[j] && !strcmp(h->target_name[j],other->target_name[j]),"Mismatched references");
    }
    for(auto& src:sources)src->reader=thread(&Source::prefetch,src.get());
    for(auto& src:sources)src->advance();
    int threads=stoi(argv[2]);
    check(threads>=1 && threads<=32,"Invalid merge thread count");
    string index=string(argv[1])+".bai";
    File output(hts_open(argv[1],"wb1"),hts_close);
    check(output && !hts_set_threads(output.get(),threads),"BAM writer initialization failed");
    check(!sam_hdr_write(output.get(),h)&&!sam_idx_init(output.get(),h,0,index.c_str()),"BAM index initialization failed");
    uint64_t records=0;
    Key previous{};
    for(;;) {
        Source* chosen=nullptr;
        Key least{};
        for(auto& src:sources) if(src->row) {
            Key k=key(src->row);
            if(!chosen || k<least) {chosen=src.get();least=k;}
        }
        if(!chosen)break;
        check(!records || !(least<previous),"Unsorted BWA batch");
        check(sam_write1(output.get(),h,chosen->row)>=0,"Merged BAM writing failed");
        previous=least;++records;
        chosen->advance();
    }
    for(auto& src:sources) {
        src->reader.join();
        check(!hts_close(src->file.release()),"Sorted stream close failed");
    }
    check(records && !sam_idx_save(output.get()),"Failed to save merged BAM index");
    check(!hts_close(output.release()),"Merged BAM close failed");
    fprintf(stderr,"Ordered BAM records %llu\n",(unsigned long long)records);
    return 0;
}
int main(int argc,char**argv){
    try{return run(argc,argv);}
    catch(const exception& e){fprintf(stderr,"Stable merge: %s\n",e.what());return 2;}
}
