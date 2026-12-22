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
extern void fw_batch_evaluate(void);
extern void fw_batch_reset(void);
extern void fw_slot(int);
extern void fw_plan_pair(int, const uint8_t*, int, const uint8_t*, int, int,
    int, const int8_t*, int,int,int,int,int,int,int,int, int*,int*);
static __thread fw_window_t *fw_current;
static __thread mem_alnreg_v *fw_dest;
static __thread fw_window_t fw_windows[2048];
static __thread int fw_count, fw_used;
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
static __thread fw_read_t fw_queue[512];
"""

_HOLD = r"""
void fw_drain_plans(void) {
    if (!fw_count) return;
    fw_batch_evaluate();
    for (int j=0;j<fw_count;++j) {
        fw_read_t *r=fw_queue+j;
        *r->out=fw_complete(r->opt,r->bns,r->pac,r->n,r->seq,r->chains,r->windows);
    }
    fw_batch_reset();
    fw_count=fw_used=0;
}

static int fw_defer(const mem_opt_t *opt,const bntseq_t *bns,const uint8_t *pac,
                    int n,char *seq,mem_chain_v chn) {
    if (!fw_bulk_enabled() || !fw_dest || !chn.n || n<=0 || n>512 ||
        chn.n>2048 || 2*chn.n>fw_bulk_limit()) return 0;
    if (chn.n == 1 && (!chn.a[0].n ||
        (chn.a[0].n==1 && chn.a[0].seeds[0].len == n))) return 0;
    if (fw_count==512 || 2*(fw_used+chn.n)>fw_bulk_limit()) fw_drain_plans();
    fw_window_t *windows=fw_windows+fw_used;
    fw_queue[fw_count++]=(fw_read_t){opt,bns,pac,n,seq,chn,windows,fw_dest};
    for (int j=0;j<chn.n;++j) {
        fw_window_t *x=windows+j;
        x->left=x->right=-1;
        mem_chain_t *c=chn.a+j;
        if (!c->n) {x->reference=0;continue;}
        x->reference=fw_fetch(opt,bns,pac,n,c,x->bounds);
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

def patch(data):
    src=data.decode()
    def change(a,b):
        nonlocal src
        if src.count(a)!=1:
            raise RuntimeError('unexpected BWA alignment source: '+a[:40])
        src=src.replace(a,b)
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
"""+bounds+'return rseq;\n}\n'
    change(bounds,"""if (fw_current) {
        rmax[0]=fw_current->bounds[0];rmax[1]=fw_current->bounds[1];
        rseq=fw_current->reference;
    } else rseq=fw_fetch(opt,bns,pac,l_query,c,rmax);
    """)
    change('void mem_chain2aln(',helper+'void mem_chain2aln(')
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
"""+tail.replace(invoke,'fw_current=windows?windows+i:0;\n\t\t'+invoke+'\n\t\tfw_current=0;')+'\n}\n'
    src=src[:core]+finish+_HOLD+src[core:at]+"""
    if (fw_defer(opt,bns,pac,l_seq,seq,chn)) {kv_init(regs);return regs;}
    return fw_complete(opt,bns,pac,l_seq,seq,chn,0);"""+src[end:]
    for row in ('i','i<<1|0','i<<1|1'):
        call='fw_select_read('+row+');'
        change(call,call+' fw_dest=&w->regs['+row+'];')
    return src.encode()
