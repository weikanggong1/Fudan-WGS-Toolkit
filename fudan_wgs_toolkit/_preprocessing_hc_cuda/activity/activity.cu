// Ordered GATK activity propagation. One thread updates one destination,
// preserving source order and the original FP64 rounding after every step.
#include "hc_runtime.h"
#include <jni.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <mutex>
#include <stdexcept>

namespace {
constexpr int activityElements=3*4096+4*50+1;
struct ActivityBuffer {
    std::mutex guard;
    cudaStream_t stream=nullptr;
    double* host=nullptr;
    double* mapped=nullptr;
    double* device=nullptr;
    ~ActivityBuffer() {
        if (stream) cudaStreamSynchronize(stream);
        if (host) cudaFreeHost(host);
        if (device) cudaFree(device);
        if (stream) cudaStreamDestroy(stream);
    }
};
ActivityBuffer activityBuffer;

void checkActivity(cudaError_t rc) {
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

__global__ void activityKernel(const double* block,double* result,int width,int rows,int outputs,int offset) {
    const int index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=outputs)return;
    const int stride=width/2;
    const int center=index-offset;
    const int target=width+2*rows+index;
    double sum=block[target];
    const int stop=min(rows,center+stride+1);
    for(int src=max(0,center-stride);src<stop;++src) {
        const int copies=int(block[width+2*src+1]);
        if(!copies)continue;
        const double term=__dmul_rn(block[width+2*src],block[center-src+stride]);
        for(int k=0;k<copies;++k)sum=__dadd_rn(sum,term);
    }
    result[target]=sum;
}
// One CTA covers an ordinary activity window. The vote after smoothing
// encodes the strict GATK threshold; each lane finds the first opposite
// classification, including across warp boundaries, without a second launch.
__global__ void classifyKernel(double* block,int width,int rows,int outputs,int offset,double threshold) {
    __shared__ double inputs[101+2*512];
    __shared__ unsigned flags[16];
    const int i=threadIdx.x;
    const int base=width+2*rows;
    for (int j=i;j<base;j+=blockDim.x)inputs[j]=block[j];
    __syncthreads();
    double sum=0;
    if(i<outputs) {
        const int r=width/2;
        const int center=i-offset;
        sum=block[base+i];
        const int stop=min(rows,center+r+1);
        for(int src=max(0,center-r);src<stop;++src) {
            const int copies=int(inputs[width+2*src+1]);
            if(!copies)continue;
            const double term=__dmul_rn(inputs[width+2*src],inputs[center-src+r]);
            for(int k=0;k<copies;++k)sum=__dadd_rn(sum,term);
        }
        block[base+i]=sum;
    }
    const unsigned mask=__ballot_sync(0xffffffffu,i<outputs && sum>threshold);
    if((i&31)==0)flags[i>>5]=mask;
    __syncthreads();
    if(i>=outputs)return;
    const int word=i>>5;
    const bool on=((mask>>(i&31))&1u)!=0;
    const unsigned invert=on?~0u:0u;
    unsigned opposite=(flags[word]^invert)&(~0u<<(i&31));
    int w=word;
    while(opposite==0 && (w+1)*32<outputs) {
        ++w;
        opposite=flags[w]^invert;
    }
    const int end=opposite?min(outputs,32*w+__ffs(opposite)-1):outputs;
    block[base+outputs+i]=on?end-i:i-end;
}

void failActivity(JNIEnv* env,const char* message) {
    if(!env->ExceptionCheck()) {
        jclass cls=env->FindClass("java/lang/IllegalStateException");
        if(cls)env->ThrowNew(cls,message);
    }
}
} // namespace

extern "C" JNIEXPORT void JNICALL Java_org_fudan_wgs_hc_ActivityBand_smooth(
        JNIEnv* env,jclass,jdoubleArray data,jint width,jint sources,jint targets,
        jint offset,jlong units,jdouble threshold,jboolean classify) {
    std::unique_lock<std::mutex> lock;
    try {
        if(!data || width<1 || width>101 || !(width&1) || sources<1 || sources>4096 ||
           targets<1 || offset<0 || units<1 ||
           (classify ? targets>512 || offset+sources>targets
                     : (targets>sources+width-1 || offset>width/2)))
            throw std::runtime_error("Invalid CUDA activity dimensions");
        const int base=width+2*sources;
        const int length=base+targets;
        const int results=classify?2*targets:targets;
        if(base+results>activityElements || env->GetArrayLength(data)<base+results)
            throw std::runtime_error("Invalid activity transfer buffer");
        auto& w=activityBuffer;
        lock=std::unique_lock<std::mutex>(w.guard);
        hc::device();
        constexpr size_t capacity=activityElements*sizeof(double);
        if(!w.stream)checkActivity(cudaStreamCreateWithFlags(&w.stream,cudaStreamNonBlocking));
        if(!w.device)checkActivity(cudaMalloc(&w.device,capacity));
        if(!w.host)checkActivity(cudaHostAlloc(&w.host,capacity,cudaHostAllocMapped));
        if(!w.mapped)checkActivity(cudaHostGetDevicePointer(&w.mapped,w.host,0));
        auto* host=w.host;
        env->GetDoubleArrayRegion(data,0,length,host);
        if(env->ExceptionCheck())return;
        // The one-block classifier stages every probability once in shared
        // memory. Its only other loads are each lane's starting value. In
        // multi-block smoothing, stage the overlapping input windows once.
        // Both kernels publish consecutive outputs to the mapped buffer.
        if (classify) {
            classifyKernel<<<1,(targets+31)&~31,0,w.stream>>>(w.mapped,width,sources,targets,offset,threshold);
        } else {
            checkActivity(cudaMemcpyAsync(w.device,host,length*sizeof(double),cudaMemcpyHostToDevice,w.stream));
            activityKernel<<<(targets+63)/64,64,0,w.stream>>>(w.device,w.mapped,width,sources,targets,offset);
        }
        checkActivity(cudaGetLastError());
        checkActivity(cudaStreamSynchronize(w.stream));
        env->SetDoubleArrayRegion(data,base,results,host+base);
        if(env->ExceptionCheck())return;
        hc::record(0,static_cast<uint64_t>(units),1,capacity);
    } catch(const std::exception& ex) {
        if(lock.owns_lock() && activityBuffer.stream)cudaStreamSynchronize(activityBuffer.stream);
        failActivity(env,ex.what());
    } catch(...) {
        if(lock.owns_lock() && activityBuffer.stream)cudaStreamSynchronize(activityBuffer.stream);
        failActivity(env,"CUDA activity update failed");
    }
}
