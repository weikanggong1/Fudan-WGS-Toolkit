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
struct Source {
    File file;
    Header header;
    Record row;
    bool has=false;
    explicit Source(const char* path):file(hts_open(path,"rb"),hts_close),header(nullptr,sam_hdr_destroy),
         row(bam_init1(),bam_destroy1) {
        check(file&&row,"Could not open sorted pipe");
        header.reset(sam_hdr_read(file.get()));
        check(bool(header),"Missing input BAM header");
    }
    void advance() {
        int rc=sam_read1(file.get(),header.get(),row.get());
        check(rc>=-1,"Sorted pipe decode failure");
        has=rc>=0;
    }
};
static int run(int argc,char**argv) {
    check(argc==5||argc==6,"Expected output, compression threads and two or three sorted pipes");
    vector<unique_ptr<Source>> sources;
    for(int i=3;i<argc;++i)sources.emplace_back(new Source(argv[i]));
    auto* h=sources[0]->header.get();
    string rg=read_group(h);
    for(auto& src:sources) {
        auto* other=src->header.get();
        check(h->n_targets==other->n_targets && rg==read_group(other),"Mismatched BAM dictionaries or read groups");
        for(int j=0;j<h->n_targets;++j)
            check(h->target_len[j]==other->target_len[j] && !strcmp(h->target_name[j],other->target_name[j]),"Mismatched references");
        src->advance();
    }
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
        for(auto& src:sources) if(src->has) {
            Key k=key(src->row.get());
            if(!chosen || k<least) {chosen=src.get();least=k;}
        }
        if(!chosen)break;
        check(!records || !(least<previous),"Unsorted BWA batch");
        check(sam_write1(output.get(),h,chosen->row.get())>=0,"Merged BAM writing failed");
        previous=least;++records;
        chosen->advance();
    }
    for(auto& src:sources)check(!hts_close(src->file.release()),"Sorted stream close failed");
    check(records && !sam_idx_save(output.get()),"Failed to save merged BAM index");
    check(!hts_close(output.release()),"Merged BAM close failed");
    fprintf(stderr,"Ordered BAM records %llu\n",(unsigned long long)records);
    return 0;
}
int main(int argc,char**argv){
    try{return run(argc,argv);}
    catch(const exception& e){fprintf(stderr,"Stable merge: %s\n",e.what());return 2;}
}
