// FP64 midpoint search only. A zero sentinel sends the row through the
// complete reference solver, including its original fourth-moment branch.
#include <cuda_runtime.h>
#include <cmath>

namespace {
constexpr int threads = 256;

__device__ __forceinline__ double sum_block(double x, double *scratch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int i = 16; i; i >>= 1) x += __shfl_down_sync(0xffffffffu, x, i);
    __syncthreads();
    if (lane == 0) scratch[warp] = x;
    __syncthreads();
    if (warp == 0) {
        x = lane < threads / 32 ? scratch[lane] : 0.;
        #pragma unroll
        for (int i = 16; i; i >>= 1) x += __shfl_down_sync(0xffffffffu, x, i);
        if (lane == 0) scratch[0] = x;
    }
    __syncthreads();
    return scratch[0];
}

__device__ double bracket(const double *a, double target, int n, double *scratch) {
    if (!(target > 0.) || !isfinite(target)) return 0.;
    // Every summand is nonnegative. Allow for sequential roundoff on both
    // machines, including the last comparison against the target.
    const double tol = (2.*n + 32.) * 2.2204460492503131e-16;
    double value = 0.;
    for (int i = threadIdx.x; i < n; i += threads) value += a[i];
    const double mean = sum_block(value, scratch);
    if (fabs(mean - target) <= tol * fmax(mean, target)) return 0.;
    double lo = target > mean ? -.01 : -n / (2.*target), hi = .499995;
    for (int it = 0; it < 127; ++it) {
        const double x = .5 * (lo + hi);
        double total = 0.;
        for (int i = threadIdx.x; i < n; i += threads) {
            const double v = a[i];
            const double d = __dadd_rn(1., __dmul_rn(-2.*x, v));
            total += __ddiv_rn(v, d);
        }
        const double sum = sum_block(total, scratch);
        const double gap = sum - target;
        if (!isfinite(gap) || fabs(gap) <= tol * fmax(sum, target)) return 0.;
        if (gap > 0.) hi = x;
        else lo = x;
        if (hi - lo <= 1.e-8) return x;
    }
    return 0.;
}
}

extern "C" __global__ void bisect(const double *a, const double *targets,
                                    double *roots, int n) {
    __shared__ double buffer[threads / 32];
    const int row = blockIdx.x;
    const double x = bracket(a + static_cast<long long>(row) * n, targets[row], n, buffer);
    if (threadIdx.x == 0) roots[row] = x;
}

extern "C" int run_skat(const double *a, const double *targets,
                        double *roots, int n, int rows, cudaStream_t stream) {
    bisect<<<rows,threads,0,stream>>>(a, targets, roots, n);
    return static_cast<int>(cudaGetLastError());
}
