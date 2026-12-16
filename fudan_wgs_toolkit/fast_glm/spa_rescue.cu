// SPDX-License-Identifier: GPL-3.0-only
// Last-resort FP64 Bernoulli SPA for already projected columns only.
// Uses STAAR's modified-normal tail, with the support extension, scaling
// and convergence certificate of fudan_wgs_toolkit.binary.binary_spa.
#include <cuda_runtime.h>
#include <cmath>

namespace {
constexpr double epsilon64 = 2.220446049250313080847263336181640625e-16;
constexpr double inv_sqrt2 = 0.707106781186547524400844362104849;
constexpr int max_expand = 128;
constexpr int max_solve = 128;

struct Pair { double first, second; };

template<bool maximum>
__device__ __forceinline__ Pair warp_reduce(Pair v) {
    #pragma unroll
    for (int i=16; i; i>>=1) {
        double a=__shfl_down_sync(0xffffffffu,v.first,i);
        double b=__shfl_down_sync(0xffffffffu,v.second,i);
        v.first = maximum ? fmax(v.first,a) : v.first+a;
        v.second += b;
    }
    return v;
}

template<bool maximum=false>
__device__ __forceinline__ Pair reduce(Pair v, Pair* scratch) {
    const int lane=threadIdx.x&31, warp=threadIdx.x>>5;
    v=warp_reduce<maximum>(v);
    __syncthreads();
    if (!lane) scratch[warp]=v;
    __syncthreads();
    if (!warp) {
        v=warp_reduce<maximum>(lane<blockDim.x/32 ? scratch[lane] : Pair{0.,0.});
        if (!lane) scratch[0]=v;
    }
    __syncthreads();
    return scratch[0];
}

// A lower tail is an upper tail for -g. For h<0 rewrite h*(Y-p) as
// |h|*((1-Y)-(1-p)). Thus the tilt is nonnegative in every term.
// Keep both p and its complement, including where 1-(1-p) would become 0.
struct Column {
    const double *g, *mu;
    int n;
    double signed_scale;
};

template<bool action>
__device__ __forceinline__ Pair evaluate(Column c, double t, Pair* scratch) {
    Pair v{0.,0.};
    #pragma unroll 2
    for (int i=threadIdx.x; i<c.n; i+=blockDim.x) {
        const double h=c.g[i]/c.signed_scale;
        if (h==0.) continue;
        const double mu=c.mu[i];
        const double p=h>0. ? mu : 1.-mu;
        const double r=h>0. ? 1.-mu : mu;
        const double z=t*fabs(h), e=exp(-z);
        const double den=p+r*e;
        const double tilted=p/den, other=(r*e)/den;
        if (action) {
            // Centered K. The smaller probability is used for small z.
            // Large positive z uses the reverse exponent and linear term.
            double term;
            if (p<=.5 && z<=32.) term=log1p(p*expm1(z))-p*z;
            else if (r<=.5) term=r*z+log1p(r*expm1(-z));
            else term=r*z+log(den);
            v.first+=term;
        } else {
            const double shift=z<1.e-5 ? -expm1(-z) : 1.-e;
            v.first+=fabs(h)*r*tilted*shift;
        }
        v.second+=(h*h)*tilted*other;
    }
    return reduce(v,scratch);
}

__device__ double endpoint_mass(Column c, Pair *scratch) {
    double x=0.;
    for (int i=threadIdx.x; i<c.n; i+=blockDim.x) {
        const double h=c.g[i]/c.signed_scale;
        if (h!=0.) x+=h>0. ? log(c.mu[i]) : log1p(-c.mu[i]);
    }
    return exp(reduce(Pair{x,0.},scratch).first);
}

// Return a negative sentinel only on genuine failure. An endpoint may
// legitimately have probability 1, and a reflected exterior has mass 0.
__device__ double tail(Column c, double score, bool lower, Pair* scratch) {
    Pair check{0.,0.};
    for (int i=threadIdx.x; i<c.n; i+=blockDim.x) {
        const double x=c.g[i], mu=c.mu[i];
        check.first=fmax(check.first,fabs(x));
        check.second+=(!isfinite(x) || !(mu>0. && mu<1.));
    }
    check=reduce<true>(check,scratch);
    if (!(check.first>0.) || check.second!=0.) return -1.;
    c.signed_scale=lower ? -check.first : check.first;
    const double q=fabs(score)/check.first;
    if (!isfinite(q)) return -1.;

    Pair moments{0.,0.};
    double magnitude=0.;
    for (int i=threadIdx.x; i<c.n; i+=blockDim.x) {
        const double h=c.g[i]/c.signed_scale, mu=c.mu[i];
        magnitude+=fabs(h);
        moments.first+=h>0. ? h*(1.-mu) : -h*mu;
        moments.second+=h*h*mu*(1.-mu);
    }
    moments=reduce(moments,scratch);
    const double tol_support=16.*epsilon64*reduce(Pair{magnitude,0.},scratch).first;
    const double upper=moments.first, variance=moments.second;
    if (!(variance>0.) || !isfinite(variance)) return -1.;
    if (q>upper+tol_support) return ((score<0.)==lower) ? -1. : 0.;
    if (fabs(upper-q)<=tol_support) return endpoint_mass(c,scratch);
    const double sd=sqrt(variance);
    if (q<1.e-4*sd) return .5*erfc(q/sd*inv_sqrt2);

    const double tol=1.e-10*fmax(sd,q);
    const double initial=q/variance;
    double lo=0., hi=fmin(8.,fmax(1.e-3,initial));
    bool bracketed=false;
    for (int j=0; j<max_expand; ++j) {
        const Pair d=evaluate<false>(c,hi,scratch);
        if (!isfinite(d.first)) return -1.;
        if (d.first>=q) { bracketed=true; break; }
        hi*=2.;
    }
    if (!bracketed) return -1.;
    double t=(initial>lo && initial<hi) ? initial : hi*.5;
    for (int j=0; j<max_solve; ++j) {
        const Pair d=evaluate<false>(c,t,scratch);
        const double f=d.first-q;
        if (!isfinite(f)) return -1.;
        if (fabs(f)<=tol) {
            const Pair v=evaluate<true>(c,t,scratch);
            const double action=t*q-v.first;
            if (!(action>0.) || !isfinite(action) || !(v.second>0.) || !isfinite(v.second))
                return -1.;
            const double w=sqrt(2.*action);
            const double z=w+(log(t)+.5*log(v.second)-log(w))/w;
            const double p=.5*erfc(z*inv_sqrt2);
            return isfinite(p) && p>=0. && p<=1. ? p : -1.;
        }
        if (f<0.) lo=t; else hi=t;
        double next=t-f/d.second;
        if (!(d.second>0.) || !isfinite(next) || !(lo<next && next<hi))
            next=lo+(hi-lo)*.5;
        if (next==t) return -1.;
        t=next;
    }
    return -1.;
}
} // namespace

extern "C" __global__ void rescue_tails(const double *g,const double *mu,
        const double *score,const long long *trait,double *out,int n,int traits) {
    __shared__ Pair scratch[32];
    const int k=blockIdx.x>>1;
    const long long row=trait[k];
    double probability=-1.;
    if (row>=0 && row<traits && isfinite(score[k])) {
        Column c{g+static_cast<long long>(k)*n,mu+row*n,n,1.};
        probability=tail(c,score[k],(blockIdx.x&1)!=0,scratch);
    }
    if (!threadIdx.x) out[blockIdx.x]=probability;
}

extern "C" int run_spa(const double *g, const double *mu, const double *score,
    const long long *trait, double *out, int n, int traits, int k, int block,
    cudaStream_t stream) {
    rescue_tails<<<2*k,block,0,stream>>>(g,mu,score,trait,out,n,traits);
    return static_cast<int>(cudaGetLastError());
}
