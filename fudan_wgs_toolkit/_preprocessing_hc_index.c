/* Index already verified, ordered, single-sample HC records. The source of
 * virtual offsets is the actual BGZF block table, including records spanning
 * block boundaries. HTSlib still builds and writes all bins and linear offsets.
 * An unfamiliar VCF representation requests a fresh ordinary HTSlib pass. */
#include <htslib/hts.h>
#include <htslib/tbx.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    hts_idx_t *idx;
    uint64_t offset;
    int tid;
    size_t width, buffered, capacity;
    char *name, *tail;
} builder;

builder *hc_tbi_open(void) {
    builder *b = calloc(1, sizeof(*b));
    if (b) b->tid = -1;
    return b;
}

void hc_tbi_close(builder *b) {
    if (b) {
        if (b->idx) hts_idx_destroy(b->idx);
        free(b->name);
        free(b->tail);
        free(b);
    }
}

static int new_contig(builder *b, const char *s, size_t len) {
    if (!len || len > 65535 || memchr(s,0,len)) return 0;
    if (!b->idx) {
        b->idx = hts_idx_init(0, HTS_FMT_TBI, b->offset, 14, 5);
        if (!b->idx) return 0;
        /* Public TBI metadata: the VCF preset and length of the name table. */
        uint32_t meta[7] = {tbx_conf_vcf.preset, tbx_conf_vcf.sc, tbx_conf_vcf.bc,
                            tbx_conf_vcf.ec, tbx_conf_vcf.meta_char, tbx_conf_vcf.line_skip, 0};
        if (hts_idx_set_meta(b->idx, sizeof(meta), (uint8_t*)meta, 1)<0) return 0;
    }
    char *name = realloc(b->name,len+1);
    if (!name) return 0;
    b->name = name;
    memcpy(name,s,len);
    name[len] = 0;
    b->width = len;
    ++b->tid;
    return hts_idx_tbi_name(b->idx, b->tid, name)==b->tid;
}

static inline int number(const char *p, const char *end) {
    if (p==end || end-p>9 || *p=='0') return 0;
    int value = 0;
    for (; p<end; ++p) {
        unsigned digit = (unsigned)(*p-'0');
        if (digit>9) return 0;
        value = 10*value + digit;
    }
    return value;
}

/* TBI uses a half-open interval. POS and INFO/END are one-based inclusive.
 * All generated non-block variants span REF. Unusual INFO keys use HTSlib. */
static int push(builder *b, const char *s, const char *nl, uint64_t next) {
    if (s==nl || next<=b->offset) return 0;
    if (*s=='#') {
        if (b->idx) return 0;
        b->offset=next;
        return 1;
    }
    const char *tab=memchr(s,'\t',nl-s);
    if (!tab) return 0;
    size_t width=(size_t)(tab-s);
    if ((width!=b->width || !width || memcmp(s,b->name,width)) && !new_contig(b,s,width)) return 0;
    const char *p=tab+1;
    tab=memchr(p,'\t',nl-p);
    if (!tab) return 0;
    int pos=number(p,tab);
    if (!pos) return 0;
    int end;
    p=tab+1;
    /* Most entries have one reference base, ALT=<NON_REF>, and only END. */
    if (nl-p>=22 && p[0]=='.' && p[1]=='\t' &&
        !memcmp(p+3,"\t<NON_REF>\t.\t.\tEND=",19)) {
        p+=22;
        tab=memchr(p,'\t',nl-p);
        if (!tab) return 0;
        end=number(p,tab);
        if (end<pos) return 0;
    } else {
        const char *fields[7];
        for (int i=0;i<7;++i) {
            fields[i]=p;
            if (i==6) break;
            tab=memchr(p,'\t',nl-p);
            if (!tab || tab==p) return 0;
            p=tab+1;
        }
        size_t len=(size_t)(fields[2]-fields[1]-1);
        if (!len || len>INT_MAX-pos) return 0;
        end=pos-1+(int)len;
        const char *limit=fields[6]-1;
        int block=0;
        for (p=fields[5]; p<limit;) {
            const char *semi=memchr(p,';',limit-p);
            const char *stop=semi ? semi : limit;
            if (stop-p>=4 && !memcmp(p,"END=",4)) {
                if (block++) return 0;
                end=number(p+4,stop);
                if (end<pos) return 0;
            }
            p=stop+1;
        }
    }
    if (hts_idx_push(b->idx,b->tid,pos-1,end,next,1)<0) return 0;
    b->offset=next;
    return 1;
}

static int append(builder *b, const char *p, size_t len) {
    if (len>16777216-b->buffered) return 0;
    if (b->buffered+len>b->capacity) {
        char *buf=realloc(b->tail,b->buffered+len+1);
        if (!buf) return 0;
        b->capacity=b->buffered+len;
        b->tail=buf;
    }
    if (len) memcpy(b->tail+b->buffered,p,len);
    b->buffered+=len;
    return 1;
}

int hc_tbi_feed(builder *b, const char *data, size_t size, uint64_t start,
                const uint32_t *pairs, int count) {
    size_t at=0;
    for (int i=0;i<count;++i) {
        const uint32_t zip=pairs[2*i], raw=pairs[2*i+1];
        if (zip<28 || zip>65536 || start+zip>=(1ULL<<48) || raw>65536 || at+raw>size) return 0;
        const char *base=data+at, *p=base, *end=base+raw;
        while (p<end) {
            const char *nl=memchr(p,'\n',end-p);
            if (!nl) {
                if (!append(b,p,end-p)) return 0;
                break;
            }
            uint64_t next=nl+1==end ? (start+zip)<<16 : (start<<16)+(nl+1-base);
            if (b->buffered) {
                if (!append(b,p,nl-p) || !push(b,b->tail,b->tail+b->buffered,next)) return 0;
                b->buffered=0;
            } else if (!push(b,p,nl,next)) return 0;
            p=nl+1;
        }
        at+=raw;
        start+=zip;
    }
    return at==size;
}

int hc_tbi_save(builder *b, const char *path, const char *target) {
    return b->idx && !b->buffered && hts_idx_finish(b->idx,b->offset)==0 &&
           hts_idx_save_as(b->idx,path,target,HTS_FMT_TBI)==0;
}
