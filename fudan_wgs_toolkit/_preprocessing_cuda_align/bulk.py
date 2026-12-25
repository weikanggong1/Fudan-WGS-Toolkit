"""Split the pinned BWA worker at the chain boundary without reimplementing its decisions."""

# No worker changes the order of a read's chains or the order of paired SAM records.
# A pending group retains ownership of the original chains and their reference windows.
# Only a chain's highest-ranked seed is speculative. Even it can be skipped by BWA.
_QUEUE = r"""
typedef struct {
    int64_t bounds[2];
    uint8_t *reference;
    int left, right;
} fw_window_t;
extern int fw_bulk_enabled(void);
extern int fw_bulk_limit(void);
extern void fw_batch_rotate(void);
extern void fw_batch_reset(void);
extern void fw_slot(int);
extern void fw_plan_pair(int, const uint8_t*, int, const uint8_t*, int, int,
    int, const int8_t*, int,int,int,int,int,int,int,int, int*,int*);
static __thread fw_window_t *fw_current;
static __thread mem_alnreg_v *fw_dest;
static __thread fw_window_t fw_windows[2][2048];
static __thread int fw_count[2], fw_used, fw_active;
typedef struct {
    const mem_opt_t *opt;
    const bntseq_t *bns;
    const uint8_t *pac;
    int n;
    char *seq;
    mem_chain_v chains;
    fw_window_t *windows;
    mem_alnreg_v *out;
} fw_read_t;
static __thread fw_read_t fw_queue[2][512];

// Regions are appended until mem_sort_dedup_patch. A clear bit proves that
// no earlier alignment can contain this seed's first reference base. Hash
// collisions just run the original ordered containment scan.
typedef struct {
    size_t indexed;
    uint64_t bits[64];
} fw_coverage_t;
static inline int fw_possible_hit(fw_coverage_t *index,const mem_alnreg_v *v,
                                  const mem_seed_t *s) {
    if (v->n < 24 || s->len <= 0 || s->rbeg < 0) return 1;
    if (!index->indexed) memset(index->bits,0,sizeof(index->bits));
    while (index->indexed < v->n) {
        const mem_alnreg_t *p = v->a + index->indexed++;
        if (p->rb < 0 || p->re <= p->rb || p->re - p->rb > 65536) {
            memset(index->bits,0xff,sizeof(index->bits));
            return 1;
        }
        const uint64_t last = (uint64_t)(p->re-1) >> 8;
        for (uint64_t b=(uint64_t)p->rb >> 8; b<=last; ++b)
            index->bits[(b >> 6) & 63] |= UINT64_C(1) << (b & 63);
    }
    const uint64_t b = (uint64_t)s->rbeg >> 8;
    return (index->bits[(b >> 6) & 63] >> (b & 63)) & 1;
}
"""


def _filter_chains(src):
    """Keep every accepted chain, shorten only the list of future comparisons.

    BWA sorts chains by decreasing weight. With identical query span and ALT
    class, an earlier chain triggers every drop a later one could trigger,
    before the scan reaches that later chain. Retire the latter only once
    its own first shadowed hit has been recorded for mapping quality.
    """
    start = src.index('for (i = 1; i < n_chn; ++i) {', src.index('int mem_chain_flt('))
    stop = src.index('for (i = 0; i < chains.n; ++i)', start)
    loop = src[start:stop]
    fast = loop
    for anchor, replacement in (
        ('for (k = 0; k < chains.n; ++k) {', '''
        int prev = -1;
        for (k = 0; k >= 0; k = active[k].next) {'''),
        ('int j = chains.a[k];', '''
            int j = k;
            if (active[j].duplicate && a[j].first >= 0) {
                active[prev].next = active[j].next;
                if (tail == j) tail = prev;
                continue;
            }
            prev = j;'''),
        ('if (k == chains.n) {', '''
        if (k < 0) {
            unsigned h = (31u*chn_beg(a[i]) + chn_end(a[i]) + 67u*a[i].is_alt) & 127;
            int r = seen[h] - 1;
            active[i].duplicate = r >= 0 && a[r].is_alt == a[i].is_alt &&
                a[r].w >= a[i].w && chn_beg(a[r]) == chn_beg(a[i]) &&
                chn_end(a[r]) == chn_end(a[i]);
            if (!active[i].duplicate) seen[h] = i+1;
            active[tail].next = i;
            active[i].next = -1;
            tail = i;'''),
    ):
        if fast.count(anchor) != 1:
            raise RuntimeError('Unexpected BWA chain filter layout')
        fast = fast.replace(anchor, replacement)
    # Keep the ordinary path for short lists and bound stack use. The first
    # chain is always active. A hash collision just keeps more comparisons.
    return src[:start] + '''
    if (n_chn >= 16 && n_chn <= 4096 && opt->drop_ratio >= 0) {
        struct { int next, duplicate; } active[n_chn];
        int seen[128] = {0}, tail = 0;
        active[0].next = -1;
        active[0].duplicate = 0;
    ''' + fast + '\n} else {\n' + loop + '\n}\n' + src[stop:]

_HOLD = r"""
// Keep the read, chain and reference storage alive in its original bank
// until the corresponding response is ready. The earlier bank always
// commits first, even when the next one contains no eligible extensions.
static void fw_rotate(void) {
    fw_batch_rotate();
    fw_active^=1;
    for (int j=0;j<fw_count[fw_active];++j) {
        fw_read_t *r=fw_queue[fw_active]+j;
        *r->out=fw_complete(r->opt,r->bns,r->pac,r->n,r->seq,r->chains,r->windows);
    }
    fw_batch_reset();
    fw_count[fw_active]=fw_used=0;
}

void fw_drain_plans(void) {
    if (fw_count[fw_active]) fw_rotate();
    if (fw_count[fw_active^1]) fw_rotate();
    fw_active=0;
}

static int fw_defer(const mem_opt_t *opt,const bntseq_t *bns,const uint8_t *pac,
                    int n,char *seq,mem_chain_v chn) {
    if (!fw_bulk_enabled() || !fw_dest || !chn.n || n<=0 || n>512 ||
        chn.n>2048 || 2*chn.n>fw_bulk_limit()) return 0;
    if (chn.n == 1 && (!chn.a[0].n ||
        (chn.a[0].n==1 && chn.a[0].seeds[0].len == n))) return 0;
    if (fw_count[fw_active]==512 || 2*(fw_used+chn.n)>fw_bulk_limit()) fw_rotate();
    fw_window_t *windows=fw_windows[fw_active]+fw_used;
    fw_queue[fw_active][fw_count[fw_active]++]=(fw_read_t){opt,bns,pac,n,seq,chn,windows,fw_dest};
    for (int j=0;j<chn.n;++j) {
        fw_window_t *x=windows+j;
        x->left=x->right=-1;
        mem_chain_t *c=chn.a+j;
        if (!c->n) {x->reference=0;continue;}
        x->reference=fw_fetch(opt,bns,pac,n,c,x->bounds);
        if (!x->reference) continue;
        const mem_seed_t *best=c->seeds;
        for (int k=1;k<c->n;++k)
            if ((uint32_t)c->seeds[k].score>=(uint32_t)best->score) best=c->seeds+k;
        const int64_t width=x->bounds[1]-x->bounds[0];
        const int64_t offset=best->rbeg-x->bounds[0];
        if (width<=0 || width>4096 || offset<0 || offset+best->len>width) continue;
        fw_plan_pair(n,(const uint8_t*)seq,(int)width,x->reference,best->qbeg,
            (int)offset,best->len,opt->mat,opt->o_del,opt->e_del,opt->o_ins,
            opt->e_ins,opt->w,opt->pen_clip5,opt->pen_clip3,opt->zdrop,
            &x->left,&x->right);
    }
    fw_used+=chn.n;
    return 1;
}
"""

_PAIR_ORDER = r"""
// Pairing uses the actual surviving region counts, after BWA has inferred
// insert sizes in the original order. Schedule multimappers and orphans
// first. The worker receives the original pair index (also its hash input
// and SAM output slot), and never changes the order within either read.
static int *fw_pair_order(const mem_alnreg_v *regs, int pairs) {
    int *order=malloc((size_t)pairs*sizeof(*order));
    unsigned char *cost=malloc((size_t)pairs);
    if (!order || !cost) {free(order);free(cost);return 0;}
    int bins[7]={0};
    for (int i=0;i<pairs;++i) {
        size_t left=regs[2*i].n, right=regs[2*i+1].n, count=left+right;
        int group=count>=128?0:count>=32?1:count>=8?2:
                  count>=3?3:count && (!left || !right)?4:count?5:6;
        cost[i]=group;
        ++bins[group];
    }
    int offset=0;
    for (int j=0;j<7;++j) {
        int n=bins[j];bins[j]=offset;offset+=n;
    }
    for (int i=0;i<pairs;++i) order[bins[cost[i]]++]=i;
    free(cost);
    return order;
}
"""

def patch(data):
    src=_filter_chains(data.decode())
    def change(a,b):
        nonlocal src
        if src.count(a)!=1:
            raise RuntimeError('unexpected BWA alignment source: '+a[:40])
        src=src.replace(a,b)
    # A singleton tree's only possible lower bound is its first chain.
    # Promote to the BWA tree at the second insertion, in original order,
    # including equal keys. Keep every call to test_and_merge unchanged.
    change('tree = kb_init(chn, KB_DEFAULT_SIZE);', '''
    tree = 0;
    mem_chain_t first = {0};''')
    change('if (kb_size(tree)) {', '''
            if (!tree) {
                to_add = !first.n || tmp.pos < first.pos ||
                    !test_and_merge(opt, l_pac, &first, &s, rid);
            } else {''')
    change('} else to_add = 1;', '}')
    change('kb_putp(chn, tree, &tmp);', '''
                if (!first.n) first = tmp;
                else {
                    if (!tree) {
                        tree = kb_init(chn, KB_DEFAULT_SIZE);
                        kb_putp(chn, tree, &first);
                    }
                    kb_putp(chn, tree, &tmp);
                }''')
    change('kv_resize(mem_chain_t, chain, kb_size(tree));', '''
    if (!tree) {
        if (first.n) {
            first.frac_rep = (float)l_rep / len;
            kv_resize(mem_chain_t, chain, 1);
            chain.a[chain.n++] = first;
        }
        if (bwa_verbose >= 4) printf("* fraction of repetitive seeds: %.3f\\n", (float)l_rep / len);
        return chain;
    }
    kv_resize(mem_chain_t, chain, kb_size(tree));''')
    change('ks_introsort(mem_ars_hash, n, a);', '''
    if (n == 1) return n_pri;
    ks_introsort(mem_ars_hash, n, a);''')
    change('query = malloc(l_query);', '''
    uint8_t local_query[512];
    query = (unsigned)l_query <= sizeof(local_query) ? local_query : malloc(l_query);''')
    change('free(query);', 'if (query != local_query) free(query);')
    change('for (i = qb; i < qe; ++i) str->s[str->l++] = s->qual[i];',
           'if (qe > qb) {memcpy(str->s+str->l,s->qual+qb,qe-qb);str->l+=qe-qb;}')
    change('static void worker2(', _PAIR_ORDER+'static void worker2(')
    invoke='fudan_finalize_for(opt->n_threads, worker2, &w, (opt->flag&MEM_F_PE)? n>>1 : n);'
    change(invoke, '''
    int *pair_order = (opt->flag & MEM_F_PE) && opt->n_threads > 1 && n >= 2048
        ? fw_pair_order(w.regs,n>>1) : 0;
    fudan_finalize_for(opt->n_threads, worker2, &w, (opt->flag&MEM_F_PE)? n>>1 : n, pair_order);
    free(pair_order);''')
    start=src.index('void mem_chain2aln(')
    fetch=src.index('// get the max possible span',start)
    stop=src.index('srt = malloc(',fetch)
    bounds=src[fetch:stop]
    helper=_QUEUE+"""
static uint8_t *fw_fetch(const mem_opt_t *opt,const bntseq_t *bns,const uint8_t *pac,
        int l_query,const mem_chain_t *c,int64_t rmax[2]) {
    int i,rid;
    int64_t l_pac=bns->l_pac,max=0;
    uint8_t *rseq;
    // A single full-length seed takes neither extension branch. Leave
    // scoring, containment, seed coverage and CIGAR generation in BWA.
    if (c->n==1 && c->seeds[0].qbeg==0 && c->seeds[0].len==l_query) {
        rmax[0]=rmax[1]=0;
        return 0;
    }
"""+bounds+'return rseq;\n}\n'
    change(bounds,"""if (fw_current) {
        rmax[0]=fw_current->bounds[0];rmax[1]=fw_current->bounds[1];
        rseq=fw_current->reference;
    } else rseq=fw_fetch(opt,bns,pac,l_query,c,rmax);
    """)
    change('void mem_chain2aln(',helper+'void mem_chain2aln(')
    change('const mem_chain_t *c, mem_alnreg_v *av)',
           'const mem_chain_t *c, mem_alnreg_v *av, fw_coverage_t *coverage)')
    scan = 'for (i = 0; i < av->n; ++i) { // test whether extension'
    change(scan, 'if (!fw_possible_hit(coverage,av,s)) i = av->n;\n        else ' + scan)
    # Avoid heap churn on short reads. The same bytes still pass through
    # fudan_extend's complete input check before a CUDA result is adopted.
    change('srt = malloc(c->n * 8);', '''
    uint64_t local_srt[16];
    srt = c->n <= 16 ? local_srt : malloc(c->n * 8);''')
    change('free(srt); free(rseq);', 'if (srt != local_srt) free(srt);\n    free(rseq);')
    change('qs = malloc(s->qbeg);', '''
            uint8_t local_q[256], local_r[512];
            qs = s->qbeg <= sizeof(local_q) ? local_q : malloc(s->qbeg);''')
    change('rs = malloc(tmp);', 'rs = tmp <= sizeof(local_r) ? local_r : malloc(tmp);')
    change('free(qs); free(rs);', '''
            if (qs != local_q) free(qs);
            if (rs != local_r) free(rs);''')
    for arg,side in [('s->qbeg,','left'),('l_query - qe,','right')]:
        call='a->score = ksw_extend2('+arg
        change(call,'if (fw_current) fw_slot(k==c->n-1 && i==0 ? fw_current->'+side+' : -1);\n\t\t\t\t'+call)
    core=src.index('mem_alnreg_v mem_align1_core(')
    at=src.index('kv_init(regs);',core)
    end=src.index('return regs;',at)+len('return regs;')
    tail=src[at:end]
    invoke='mem_chain2aln(opt, bns, pac, l_seq, (uint8_t*)seq, p, &regs);'
    if tail.count(invoke)!=1:raise RuntimeError('Unexpected chain completion block')
    finish="""
static mem_alnreg_v fw_complete(const mem_opt_t *opt,const bntseq_t *bns,const uint8_t *pac,
                int l_seq, char *seq, mem_chain_v chn, fw_window_t *windows) {
    int i;
    mem_alnreg_v regs;
    fw_coverage_t coverage;
    coverage.indexed = 0;
"""+tail.replace(invoke,'fw_current=windows?windows+i:0;\n\t\t'+invoke[:-2]+', &coverage);\n\t\tfw_current=0;')+'\n}\n'
    src=src[:core]+finish+_HOLD+src[core:at]+"""
    if (fw_defer(opt,bns,pac,l_seq,seq,chn)) {kv_init(regs);return regs;}
    return fw_complete(opt,bns,pac,l_seq,seq,chn,0);"""+src[end:]
    for row in ('i','i<<1|0','i<<1|1'):
        call='fw_select_read('+row+');'
        change(call,call+' fw_dest=&w->regs['+row+'];')
    return src.encode()
