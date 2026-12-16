#include <cuda_runtime.h>
// FP64 sparse reductions retain boundary decisions without dense N x sites panels.
// One block accumulates a 32-column tile of the design for one nonzero segment.
extern "C" __global__ void partial_cross(
 const long long *ptr, const int *idx,const unsigned char *state,
 const double* maf,const double* __restrict__ feat,const int* task,
 const int* start,double* __restrict__ out,int width,int sq,int n,int unit){
    const int segment=blockIdx.x, col=task[segment];
    const int lane=threadIdx.x%32,warp=threadIdx.x/32,f=blockIdx.y*32+lane;
    const int warps=8;
    const long long a=ptr[col]+((long long)(segment-start[col]))*unit;
    const long long b=min(a+unit,ptr[col+1]);
    const double fill=2.*maf[col];
    double acc[4]={0.,0.,0.,0.};
    for(long long k=a+warp;k<b;k+=4*warps){
        #pragma unroll
        for(int d=0;d<4;d++){
            long long t=k+d*warps;
            if(t<b && f<width){
                int i=idx[t];
                double v=state[t]==3 ? fill:double(state[t]);
                acc[d]+=feat[(long long)i*width+f]*(f>=sq?v*v:v);
            }
        }
    }
    __shared__ double tile[8][32];
    tile[warp][lane]=(acc[0]+acc[1])+(acc[2]+acc[3]);
    __syncthreads();
    if(warp==0 && f<width){
        double value=0.;
        #pragma unroll
        for(int i=0;i<8;i++)value+=tile[i][lane];
        out[(long long)segment*width+f]=value;
    }
}

extern "C" __global__ void reduce_cross(const double* partial,const int* start,
                                      double* sums,int width){
    const int col=blockIdx.x;
    for(int i=threadIdx.x;i<width;i+=blockDim.x) {
        double v=0.;
        for(int k=start[col];k<start[col+1];k++)v+=partial[(long long)k*width+i];
        sums[(long long)col*width+i]=v;
    }
}

extern "C" __global__ void add_selected(
 const long long *ptr,const int* idx,const unsigned char* state,
 const double* maf,const long long* keys,double* dense,int n){
    const long long q=blockIdx.x, v=keys[q];
    const double fill=2.*maf[v];
    for(long long a=ptr[v]+threadIdx.x;a<ptr[v+1];a+=blockDim.x){
        const long long j=q*n+idx[a];
        dense[j]+=state[a]==3 ? fill:double(state[a]);
    }
}

extern "C" int accum(const long long* p,const int* i,const unsigned char* s,const double* maf,
                     const double* F,const int* tasks,const int* offsets,double* buf,double* out,
                     int width,int sq,int n,int chunk,int nt,int m,cudaStream_t stream) {
    partial_cross<<<dim3(nt,(width+31)/32),256,0,stream>>>(p,i,s,maf,F,tasks,offsets,buf,width,sq,n,chunk);
    if(cudaGetLastError()!=cudaSuccess)return 1;
    reduce_cross<<<m,128,0,stream>>>(buf,offsets,out,width);
    return int(cudaGetLastError());
}
extern "C" int scatter(const long long* p,const int* i,const unsigned char* s,const double *maf,
                       const long long* sel,double* out,int k,int n,cudaStream_t st) {
    add_selected<<<k,256,0,st>>>(p,i,s,maf,sel,out,n);
    return int(cudaGetLastError());
}

// Stable order within a (mask, sample) segment is the original column order.
// One warp owns that segment. No atomics or cross-block summation order changes.
extern "C" __global__ void weighted_rows(
    const int* keys, const long long* permutation, const int* columns,
    const unsigned char* state, const double* maf, const int* offsets,
    const int* widths, const double* weights, double* result, int n, int events) {
    const int lane = threadIdx.x & 31;
    const long long a = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (a >= events || (a && keys[a-1] == keys[a])) return;
    const int key = keys[a];
    const int width = widths[columns[permutation[a]]];
    for (int z = lane; z < width; z += 32) {
        double value = 0.;
        for (long long b = a; b < events && keys[b] == key; ++b) {
            const long long k = permutation[b];
            const int v = columns[k];
            const double dose = state[k] == 3 ? 2. * maf[v] : double(state[k]);
            value += dose * weights[offsets[v] + z];
        }
        result[(long long)key + (long long)z*n] = value;
    }
}

extern "C" int burden_panel(
    const int* keys, const long long* permutation, const int* columns,
    const unsigned char* state, const double* maf, const int* offsets,
    const int* widths, const double* weights, double* result, int n, int events,
    cudaStream_t stream) {
    if (events < 1 || n < 1) return 1;
    weighted_rows<<<1 + (events-1)/8,256,0,stream>>>(
        keys,permutation,columns,state,maf,offsets,widths,weights,result,n,events);
    return int(cudaGetLastError());
}
