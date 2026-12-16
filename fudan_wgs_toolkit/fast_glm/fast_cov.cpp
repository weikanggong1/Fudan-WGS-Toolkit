// Exact sparse Gram and covariate/phenotype crosses. No dense N x M allocation.
// Paths operate only on a bounded, validated CSC block with sorted row IDs.
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <vector>
#include <new>

struct Seen {int col,prev; double value;};

extern "C" int cross_gram(int n, int m, const int64_t* ptr, const int32_t* idx,
                         const uint8_t* state, const double* maf,
                         int p, const double* features, double* gram, double* sums) {
 try {
    std::vector<int> head(n,-1);
    const int64_t base=ptr[0],total=ptr[m]-base;
    if (m<=0 || n<=0 || p<=0 || total<0 || total>=2147483647) return 1;
    Seen* entries=new(std::nothrow) Seen[total];
    if(!entries) return 2;
    for (int j=0;j<m;j++) {
        double* v=gram+int64_t(j)*m;
        double* h=sums+int64_t(j)*p;
        std::fill_n(v,m,0.);
        std::fill_n(h,p,0.);
        const double impute=2*maf[j];
        int last=-1;
        for(int k=ptr[j]-base;k<ptr[j+1]-base;k++) {
            const int row=idx[k];
            if((unsigned)row>=(unsigned)n || row<=last || state[k]==0 || state[k]>3) {delete[] entries;return 3;}
            last=row;
            double g=state[k]==3?impute:double(state[k]);
            const double* __restrict__ f=features+int64_t(row)*p;
            #pragma omp simd
            for (int q=0;q<p;q++) h[q]+=g*f[q];
            v[j]+=g*g;
            int at=head[row];
            entries[k]={j,at,g};
            head[row]=k;
            for(;at>=0;at=entries[at].prev) {
                const auto& a=entries[at];
                v[a.col]+=g*a.value;
            }
        }
    }
    delete[] entries;
    constexpr int B=48;
    for (int i=0;i<m;i+=B) for (int j=0;j<=i;j+=B)
       for (int b=j;b<std::min(m,j+B);b++)
          for (int a=std::max(b+1,i);a<std::min(m,i+B);a++)
             gram[int64_t(b)*m+a]=gram[int64_t(a)*m+b];
    return 0;
 } catch(...) { return 4; }
}

// Mean-imputed two weight channels for each variable-size set, column-major input.
extern "C" int burdens(int n,int m,const int64_t* ptr,const int32_t* idx,
                       const uint8_t* state,const double* maf,double* output) {
    double *b=output+n;
    std::fill_n(output,int64_t(2)*n,0.);
    const int64_t base=ptr[0];
    for(int j=0;j<m;j++){
        const double w=25.*std::pow(1.-maf[j],24.);
        for(int64_t k=ptr[j]-base;k<ptr[j+1]-base;k++){
            int row=idx[k];
            if((unsigned)row>=(unsigned)n||state[k]<1||state[k]>3)return 1;
            const double g=state[k]==3?2*maf[j]:double(state[k]);
            output[row]+=w*g;
            b[row]+=g;
        }
    }
    return 0;
}

// Scatter adds into caller-owned CUDA rows, so reject malformed native
// columns before they can be copied to the device.
extern "C" int check_columns(int n,int m,const int64_t* ptr,const int32_t* idx,
                             const uint8_t* state) {
    const int64_t base=ptr[0];
    for(int j=0;j<m;j++) {
        int last=-1;
        for(int64_t k=ptr[j]-base;k<ptr[j+1]-base;k++) {
            if(idx[k]<=last || idx[k]>=n || state[k]<1 || state[k]>3) return 1;
            last=idx[k];
        }
    }
    return 0;
}

// Row-major N x channels, sharing one sparse pass across all burden weights.
extern "C" int weighted_burdens(int n,int m,int channels,const int64_t* ptr,
        const int32_t* idx,const uint8_t* state,const double* maf,
        const double* weights,double* out) {
    const int64_t base=ptr[0];
    std::fill_n(out,int64_t(n)*channels,0.);
    for(int j=0;j<m;j++) {
        const double* __restrict__ w=weights+int64_t(j)*channels;
        int last=-1;
        for(int64_t k=ptr[j]-base;k<ptr[j+1]-base;k++) {
            const int i=idx[k];
            if(i<=last || i>=n || state[k]<1 || state[k]>3) return 1;
            last=i;
            const double dose=state[k]==3 ? 2*maf[j] : state[k];
            double* __restrict__ dst=out+int64_t(i)*channels;
            #pragma omp simd
            for(int z=0;z<channels;z++) dst[z]+=dose*w[z];
        }
    }
    return 0;
}
