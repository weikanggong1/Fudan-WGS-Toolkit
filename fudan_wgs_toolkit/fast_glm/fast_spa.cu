// SPDX-License-Identifier: GPL-3.0-only
// Independent double-precision CUDA evaluation of the STAAR 0.9.9
// Saddle_Binary_SPA / Bisection and STAARpipeline Individual_Score_Test_SPA
// algorithms. Each block owns one tail. The reductions have fixed order.
#include <cuda_runtime.h>
#include <cmath>

namespace {
constexpr int limit = 1000;
constexpr double tol = 0.0001220703125;

struct Sum { double a, b; };
struct Column { const double *g, *mu; int n; double q; };

__device__ __forceinline__ Sum warp_sum(Sum v) {
    #pragma unroll
    for (int shift = 16; shift; shift >>= 1) {
        v.a += __shfl_down_sync(0xffffffffu, v.a, shift);
        v.b += __shfl_down_sync(0xffffffffu, v.b, shift);
    }
    return v;
}

__device__ __forceinline__ Sum total(Sum v, Sum *buf) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (!lane) buf[warp] = v;
    __syncthreads();
    if (!warp) {
        v = warp_sum(lane < blockDim.x / 32 ? buf[lane] : Sum{0.,0.});
        if (!lane) buf[0] = v;
    }
    __syncthreads();
    return buf[0];
}

enum Moment { BASE, D12, K2, FIRST };
// BASE is K''(0). D12 computes K', K''. K2 computes K and K'' at the
// accepted root. FIRST is for the monotone root search after a failed tail.
template<Moment what, bool flip=false>
__device__ __forceinline__ Sum sweep(Column c, double t, Sum *buf) {
    Sum v{0.,0.};
    #pragma unroll 4
    for (int i = threadIdx.x; i < c.n; i += blockDim.x) {
        const double g = c.g[i], mu = c.mu[i], w = 1.-mu;
        const double z = t*g;
        if (what == BASE) {
            v.b += mu*w*(g*g);
            continue;
        }
        const double e = exp(flip ? z : -z);
        const double den = flip ? mu*e+w : w*e+mu;
        // Switching exponent signs must preserve the linear term of
        // log(w + mu*exp(z)) - mu*z and the numerator of its second
        // derivative. Retain the observed 0.9.9 overflow branch by opt-in.
        if (what == K2) {
#ifdef STAAR_LEGACY_OVERFLOW
            v.a += flip ? log(w*exp(-z)+mu) : log(w+mu*exp(z))-mu*z;
#else
            v.a += flip ? w*z+log(w*exp(-z)+mu) : log(w+mu*exp(z))-mu*z;
#endif
        } else {
            const double p = (flip ? mu*e : mu)/den;
            v.a += g*(p-mu);
        }
#ifdef STAAR_LEGACY_OVERFLOW
        if (what != FIRST) v.b += (mu*w*(g*g)*(flip ? 1. : e))/(den*den);
#else
        if (what != FIRST) v.b += (mu*w*(g*g)*e)/(den*den);
#endif
    }
    return total(v,buf);
}

__device__ double newton(Column c, Sum *buf) {
    if (!(fabs(c.q) > tol)) return 0.;
    const double var = sweep<BASE>(c, 0., buf).b;
    double old = 0., t = c.q/var;
    for (int it=0; it<limit && isfinite(t) && fabs(t-old)>tol; ++it) {
        Sum v = sweep<D12>(c,t,buf);
        double d = v.a-c.q;
        if (!(fabs(d)>tol)) break;
        if (!isfinite(v.b) || !isfinite(d)) {
            const Sum alt = sweep<D12,true>(c,t,buf);
            if (!isfinite(v.b)) v.b=alt.b;
            if (!isfinite(d)) d=alt.a-c.q;
        }
        old=t;
        t=old-d/v.b;
    }
    // The upstream expression in the iteration-cap guard evaluates K(0)
    // before assigning xhat, so the guard cannot reset a finite last step.
    return isfinite(t) ? t : old;
}

__device__ double first(Column c, double t, Sum *buf) {
    const double d = sweep<FIRST>(c,t,buf).a-c.q;
    return isfinite(d) ? d : sweep<FIRST,true>(c,t,buf).a-c.q;
}

__device__ double bisection(Column c, Sum *buf) {
    double a=-100., b=100., lo=a, hi=b;
    double fa=first(c,a,buf), fb=first(c,b,buf);
#ifdef STAAR_MONOTONE
    // For Bernoulli cumulants K' is nondecreasing. If both endpoints
    // miss zero on the same side, shrinking this interval cannot help.
    // Preserve the direct calculation near the sign boundary; a 0 return
    // explicitly requests the adaptive, residual-checked tail evaluator.
    if(isfinite(fa) && isfinite(fb) && ((fa>tol && fb>tol) || (fa< -tol && fb< -tol)))
        return 0.;
#endif
    for (int k=0; k<limit && fabs(hi-lo)>tol && (fa>=0.)==(fb>=0.); ++k) {
        const double step = (b-a)/((1.+sqrt(5.))/2.);
        hi=a+step; lo=b-step;
        fa=first(c,hi,buf); fb=first(c,lo,buf);
        if (fb<fa) b=hi; else a=lo;
    }
    double left=first(c,lo,buf), right=first(c,hi,buf);
    if (!isfinite(left) || !isfinite(right) || (left>=0.)==(right>=0.)) return 0.;
    double x=0., f=1.;
    while (hi-lo>tol && fabs(f)>tol) {
        x=(lo+hi)*.5;
        f=first(c,x,buf);
        if (f==0.) break;
        if ((left>=0.)==(f>=0.)) { lo=x; left=f; }
        else hi=x;
    }
    return x;
}

__device__ double probability(Column c, double x, bool lower, Sum *buf) {
    if (fabs(x)<1.e-4) return 1.;
    Sum v=sweep<K2>(c,x,buf);
    double w=sqrt(2.*(x*c.q-v.a)), ki=x*sqrt(v.b);
    if (!isfinite(w) || !isfinite(ki)) {
        const Sum alt=sweep<K2,true>(c,x,buf);
        if (!isfinite(w)) w=sqrt(2.*(x*c.q-alt.a));
        if (!isfinite(ki)) ki=x*sqrt(alt.b);
    }
    if (x<0.) w=-w;
    const double z=(lower?-1.:1.)*(w+log(ki/w)/w);
    // R's non-log pnorm sets the underflowing tail to exactly zero.
    return z>37.519379347 ? 0. : .5*erfc(z*0.7071067811865475244);
}
} // namespace

extern "C" __global__ void staar_spa(const double *g, const double *mu,
    const double *score, const long long *trait, double *out, int n, int traits) {
    __shared__ Sum partial[32];
    const int k=blockIdx.x>>1;
    const bool lower=blockIdx.x&1;
    const long long t=trait[k];
    const double q=fabs(score[k]);
    if (t<0 || t>=traits || !isfinite(q)) {
        if (!threadIdx.x) out[blockIdx.x]=1.;
        return;
    }
    Column c{g+static_cast<long long>(k)*n,mu+t*n,n,lower?-q:q};
    double p=probability(c,newton(c,partial),lower,partial);
    if (!isfinite(p) || p==1.) p=probability(c,bisection(c,partial),lower,partial);
    if (!threadIdx.x) out[blockIdx.x]=isfinite(p)?p:1.;
}

extern "C" int run_spa(const double *g, const double *mu, const double *score,
    const long long *trait, double *out, int n, int traits, int k, int block,
    cudaStream_t stream) {
    staar_spa<<<2*k,block,0,stream>>>(g,mu,score,trait,out,n,traits);
    return static_cast<int>(cudaGetLastError());
}
