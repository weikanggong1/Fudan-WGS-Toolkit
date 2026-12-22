#include "hc_runtime.h"
#include <cuda_runtime.h>
#include <jni.h>
#include <stdexcept>
#include <mutex>
#include <cstring>

namespace {
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
constexpr size_t capacity=(4u<<20);
struct Workspace {
    std::mutex guard;
    unsigned char *data=nullptr, *host=nullptr, *mapped=nullptr;
    cudaStream_t stream=nullptr;
    ~Workspace() {
        if (stream) cudaStreamSynchronize(stream);
        if (host) cudaFreeHost(host);
        if (data) cudaFree(data);
        if (stream) cudaStreamDestroy(stream);
    }
};

// A block un-ranks one source-to-sink route using suffix counts.
// A lane sums edge penalties in traversal order. Warps then write
// variable-width segments to their exclusive offsets in the haplotype.
__global__ void walk(const int* x,const double* cost,const unsigned char* bases,
                     int* route,double* score,unsigned char* seq) {
    const int j=blockIdx.x,lane=threadIdx.x;
    const int n=x[0],m=x[1],size=x[2],sink=x[4];
    __shared__ int begin[128],end[128],to[128],used;
    int *r=route+j*(n+2);
    if(!lane) {
        int u=x[3],pos=0,rank=j;
        double acc=0;
        used=0;
        r[0]=-1;
        for(int k=0;k<n;k++){
            if(u<0 || u>=n)break;
            const int* v=x+5+4*u;
            const int first=v[2],last=u+1<n?v[6]:size;
            if(first<0 || first>last || last>size || pos>size-(last-first))break;
            begin[k]=first;end[k]=last;to[k]=pos;pos+=last-first;
            if(u==sink){
                if(rank==0){used=k+1; r[0]=pos;r[1]=k;score[j]=acc;}
                break;
            }
            int chosen=-1;
            if(v[0]<0 || v[1]>m)break;
            for(int e=v[0];e<v[1];e++){
                int next=x[5+4*n+e];
                if(next<0 || next>=n)break;
                int choices=x[5+4*next+3];
                if(choices<=0)break;
                if(rank<choices){chosen=e;u=next;break;}
                rank-=choices;
            }
            if(chosen<0)break;
            r[2+k]=chosen;
            acc=__dadd_rn(acc,cost[chosen]);
        }
    }
    __syncthreads();
    for(int i=lane/32;i<used;i+=blockDim.x/32)
        for(int b=lane%32;b<end[i]-begin[i];b+=32)
            seq[j*size+to[i]+b]=bases[begin[i]+b];
}
size_t pad(size_t n){return (n+7)&~size_t(7);}
}
extern "C" JNIEXPORT jint JNICALL
Java_org_broadinstitute_hellbender_tools_walkers_haplotypecaller_graphs_CudaHaplotypePaths_generate(
    JNIEnv *env,jclass,jintArray layout,jdoubleArray penalties,jbyteArray bases,
    jintArray routes,jdoubleArray scores,jbyteArray sequences) {
    static Workspace w;
    std::unique_lock<std::mutex> lock;
    try {
        hc::device();
        int h[5];
        if (env->GetArrayLength(layout)<5)throw std::runtime_error("Short path layout");
        env->GetIntArrayRegion(layout,0,5,h);
        if(env->ExceptionCheck())return -1;
        int n=h[0],m=h[1],size=h[2],paths=env->GetArrayLength(scores);
        if(n<2 || n>128 || m<1 || m>512 || paths<2 || paths>128 || size<1 || size>16384 ||
           h[3]<0 || h[3]>=n || h[4]<0 || h[4]>=n ||
           env->GetArrayLength(layout)!=5+4*n+m || env->GetArrayLength(penalties)!=m ||
           env->GetArrayLength(bases)!=size || env->GetArrayLength(routes)!=paths*(n+2) ||
           env->GetArrayLength(sequences)!=paths*size) throw std::runtime_error("Invalid path dimensions");
        const size_t e0=pad((5+4*n+m)*sizeof(jint)), b0=e0+m*sizeof(double),
                     a0=pad(b0+size), s0=a0+pad(paths*(n+2)*sizeof(jint)),
                     t0=s0+paths*sizeof(double), total=t0+paths*size;
        if(total>capacity)throw std::runtime_error("Path workspace budget");
        lock=std::unique_lock<std::mutex>(w.guard);
        if(!w.stream)check(cudaStreamCreateWithFlags(&w.stream,cudaStreamNonBlocking));
        if(!w.data)check(cudaMalloc(&w.data,capacity));
        if(!w.host)check(cudaHostAlloc(&w.host,capacity,cudaHostAllocMapped));
        if(!w.mapped)check(cudaHostGetDevicePointer(&w.mapped,w.host,0));
        auto a=w.host;
        env->GetIntArrayRegion(layout,0,5+4*n+m,reinterpret_cast<jint*>(a));
        env->GetDoubleArrayRegion(penalties,0,m,reinterpret_cast<double*>(a+e0));
        env->GetByteArrayRegion(bases,0,size,reinterpret_cast<jbyte*>(a+b0));
        if(env->ExceptionCheck())return -1;
        // The GPU follows dependent edges in local memory. Write small
        // route and sequence results directly to the pinned output area,
        // including the same zero-filled padding as the bulk-transfer path.
        auto p=w.data;
        const bool direct=total-a0<=65536;
        auto out=direct?w.mapped:p;
        if(direct)std::memset(a+a0,0,total-a0);
        check(cudaMemcpyAsync(p,a,a0,cudaMemcpyHostToDevice,w.stream));
        if(!direct)check(cudaMemsetAsync(p+a0,0,total-a0,w.stream));
        walk<<<paths,128,0,w.stream>>>(reinterpret_cast<int*>(p),reinterpret_cast<double*>(p+e0),p+b0,
                    reinterpret_cast<int*>(out+a0),reinterpret_cast<double*>(out+s0),out+t0);
        check(cudaGetLastError());
        if(!direct)check(cudaMemcpyAsync(a+a0,p+a0,total-a0,cudaMemcpyDeviceToHost,w.stream));
        check(cudaStreamSynchronize(w.stream));
        env->SetIntArrayRegion(routes,0,paths*(n+2),reinterpret_cast<jint*>(a+a0));
        env->SetDoubleArrayRegion(scores,0,paths,reinterpret_cast<double*>(a+s0));
        env->SetByteArrayRegion(sequences,0,paths*size,reinterpret_cast<jbyte*>(a+t0));
        if(env->ExceptionCheck())return -1;
        hc::record(2,paths,1,capacity);
        return paths;
    }catch(const std::exception& e){
        if(lock.owns_lock() && w.stream)cudaStreamSynchronize(w.stream);
        if(!env->ExceptionCheck())env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),e.what());
        return -1;
    }
}
