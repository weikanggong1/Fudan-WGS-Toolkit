// Build a shared sparse pool only for sites eligible in at least one group.
// Input matrix axes are authenticated by Container and the public CSR decoder.
#include <cstdint>
#include <algorithm>
#include <vector>
#include <cmath>

struct Count {
    int32_t alt, na, het, length;
};

extern "C" int keep_calls(int N, int P, int M, int nsel, int singles, int64_t cap,
 const uint32_t* offset, const uint32_t* index, const uint8_t* state,
 const int32_t* rows, const int32_t* remap, const int32_t* sizes,
 const int64_t* counts, Count* out, uint32_t* pool, int64_t* ptr) noexcept {
    if (N<=0 || N>=1<<29 || P<=0 || P>32 || nsel<1 || cap<0) return 1;
    int64_t end=0;
    ptr[0]=0;
    for (int k=0;k<nsel;++k) {
        const int j=rows[k];
        if (j<0 || j>=M || offset[j]>offset[j+1] || offset[j+1]>offset[M]) return 2;
        Count* result=out+k*P;
        std::fill_n(result,P,Count{0,0,0,0});
        int alt=0,na=0;
        for(uint32_t a=offset[j];a<offset[j+1];++a){
            uint32_t s=state[a],i=index[a];
            if (i>=unsigned(N)||s<1||s>3||(a>offset[j] && index[a-1]>=i))return 3;
            alt+=s==3?0:s; na+=s==3;
            for (int p=0;p<P;++p) if(remap[int64_t(i)*P+p]>=0){
                result[p].alt+=s==3?0:s;
                result[p].na+=s==3;
                result[p].het+=s==1;
            }
        }
        const int64_t *ref=counts+3*j;
        if (ref[0]!=2*(N-na)-alt || ref[1]!=2*(N-na) || ref[2]!=0) return 4;
        bool keep=false;
        for (int p=0;p<P;++p) {
            Count &c=result[p];
            int n=sizes[p]-c.na;
            if (n==0) continue;
            if (n<0 || c.alt<0 || c.alt>2*n || c.alt<c.het)return 5;
            double freq=double(2*n-c.alt)/double(2*n);
            double maf=std::min(freq,1.-freq);
            if (singles ? std::min(c.alt,2*n-c.alt)>=20 : (maf>0. && maf<.01)) {
                c.length=c.na+c.het+(std::min(c.alt,2*n-c.alt)-c.het)/2;
                keep=true;
            }
        }
        if (keep) {
            uint32_t a=offset[j],b=offset[j+1];
            if(end+(b-a)>cap)return 7;
            for(;a<b;++a)pool[end++]=(index[a]<<2)|state[a];
        }
        ptr[k+1]=end;
    }
    return 0;
}

extern "C" int gather(int N,int n,int begin,int end,int count,
 const int32_t* selected,const int32_t* remap,const int64_t* source,
 const uint32_t* packed,const int64_t* dest,int32_t* idx,uint8_t* state,const uint8_t* flip) noexcept {
    for(int j=begin;j<end;++j) {
        const int v=selected[j];
        if(v<0 || v>=count || source[v+1]-source[v]>N)return 1;
        int64_t z=dest[j];
        int previous = 0;
        auto append = [&](int row, unsigned s) {
            int i=remap[row];
            if (i<0 || !s) return true;
            if(i>=n || z>=dest[j+1])return false;
            idx[z]=i; state[z++]=uint8_t(s);
            return true;
        };
        for(int64_t k=source[v];k<source[v+1];++k){
            uint32_t x=packed[k], s=x&3;
            int row=int(x>>2);
            if(row>=N || row<previous || !s)return 2;
            if(flip[v]){
                for(int r=previous;r<row;++r)if(!append(r,2))return 3;
                if(s!=3)s=2-s;
            }
            if(!append(row,s))return 3;
            previous=row+1;
        }
        if(flip[v]) for(int r=previous;r<N;++r)if(!append(r,2))return 3;
        if(z!=dest[j+1])return 4;
    }
    return 0;
}
