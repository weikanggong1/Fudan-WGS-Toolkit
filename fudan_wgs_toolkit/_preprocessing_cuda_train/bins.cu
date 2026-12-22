#include <jni.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <string>
#include <stdexcept>
#include <vector>
#include <memory>
#define JNI(name) Java_org_broadinstitute_hellbender_utils_recalibration_CudaBqsrBins_##name
using Count = unsigned long long;
struct Aggregate {
    cudaStream_t stream=nullptr;
    int4 *rows=nullptr;
    Count *counts=nullptr;
    int size=0, capacity=0;
    ~Aggregate(){
        if(stream)cudaStreamDestroy(stream);
        if(counts)cudaFree(counts);
        if(rows)cudaFree(rows);
    }
};
static void check(cudaError_t e){if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));}
static void fail(JNIEnv* env,const std::exception& ex){
    if(!env->ExceptionCheck())env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),ex.what());
}
// Inputs are checked immediately before packing. Each base contributes once
// to the quality row and once per available auxiliary covariate. Unsigned
// 64-bit integer additions are associative at whole-human-genome scale.
__device__ inline void tally(Count* dst,int idx,int error){
    atomicAdd(dst+idx*2,1ULL);
    if(error)atomicAdd(dst+idx*2+1,1ULL);
}
__global__ void accumulate(const int4* rows,int n,Count* counts,int contexts,int stride) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    int4 a=rows[i];
    int base=a.x*stride;
    tally(counts,base,a.w);
    if(a.y>=0)tally(counts,base+1+a.y,a.w);
    if(a.z>=0)tally(counts,base+1+contexts+a.z,a.w);
}
extern "C" JNIEXPORT jlong JNICALL JNI(open)(JNIEnv* env,jclass,jint bins,jint rows,jlong limit,jstring uuid) {
    try {
        if(!uuid || bins<1 || rows<1 || 16LL*(bins+static_cast<jlong>(rows))>limit)
            throw std::runtime_error("Invalid BQSR GPU memory budget");
        check(cudaSetDevice(0));
        cudaDeviceProp prop{};
        check(cudaGetDeviceProperties(&prop,0));
        std::string actual="GPU-";char b[3];
        for(int i=0;i<16;i++){
            if(i==4||i==6||i==8||i==10)actual+='-';
            snprintf(b,3,"%02x",static_cast<unsigned char>(prop.uuid.bytes[i]));actual+=b;
        }
        auto s=env->GetStringUTFChars(uuid,nullptr);
        if(!s)return 0;
        bool same=actual==s;env->ReleaseStringUTFChars(uuid,s);
        if(!same)throw std::runtime_error("Wrong BQSR GPU");
        std::unique_ptr<Aggregate> p(new Aggregate);
        p->size=bins;p->capacity=rows;
        check(cudaStreamCreateWithFlags(&p->stream,cudaStreamNonBlocking));
        check(cudaMalloc(&p->rows,16ULL*rows));
        check(cudaMalloc(&p->counts,16ULL*bins));
        check(cudaMemsetAsync(p->counts,0,16ULL*bins,p->stream));
        return reinterpret_cast<jlong>(p.release());
    } catch(const std::exception& ex){fail(env,ex);return 0;}
}
extern "C" JNIEXPORT void JNICALL JNI(count)(JNIEnv* env,jclass,jlong ref,jintArray data,jint n,jint contexts,jint stride) {
    try{
        auto p=reinterpret_cast<Aggregate*>(ref);
        if(!p || n<1 || n>p->capacity || 4*n>env->GetArrayLength(data))throw std::runtime_error("BQSR batch outside bounds");
        check(cudaSetDevice(0));
        std::vector<int4> host(n);
        env->GetIntArrayRegion(data,0,4*n,reinterpret_cast<jint*>(host.data()));
        if(env->ExceptionCheck())return;
        check(cudaMemcpyAsync(p->rows,host.data(),16ULL*n,cudaMemcpyHostToDevice,p->stream));
        accumulate<<<(n+255)/256,256,0,p->stream>>>(p->rows,n,p->counts,contexts,stride);
        check(cudaGetLastError());check(cudaStreamSynchronize(p->stream));
    }catch(const std::exception& ex){fail(env,ex);}
}
extern "C" JNIEXPORT jlongArray JNICALL JNI(finish)(JNIEnv* env,jclass,jlong ref) {
    try{
        check(cudaSetDevice(0));
        std::unique_ptr<Aggregate> p(reinterpret_cast<Aggregate*>(ref));
        if(!p)throw std::runtime_error("Missing BQSR accumulator");
        std::vector<jlong> dst(2ULL*p->size);
        check(cudaMemcpyAsync(dst.data(),p->counts,16ULL*p->size,cudaMemcpyDeviceToHost,p->stream));
        check(cudaStreamSynchronize(p->stream));
        auto result=env->NewLongArray(dst.size());
        if(result)env->SetLongArrayRegion(result,0,dst.size(),dst.data());
        return result;
    }catch(const std::exception& ex){fail(env,ex);return nullptr;}
}
