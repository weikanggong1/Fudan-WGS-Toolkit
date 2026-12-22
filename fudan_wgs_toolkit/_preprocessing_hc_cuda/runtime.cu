#include "hc_runtime.h"
#include <cuda_runtime.h>
#include <jni.h>
#include <array>
#include <atomic>
#include <mutex>
#include <stdexcept>
#include <cstring>
#include <cstdlib>
#include <cstdio>

namespace {
std::array<std::atomic<long long>,12> stages{};
char uuid[41]={};
std::once_flag ready;
void probe() {
    int n=0,id=-1;
    cudaDeviceProp prop{};
    if(cudaGetDeviceCount(&n)!=cudaSuccess || n!=1 ||
       cudaGetDevice(&id)!=cudaSuccess || id!=0 ||
       cudaGetDeviceProperties(&prop,0)!=cudaSuccess)
        throw std::runtime_error("HC requires a single visible CUDA device");
    char buf[41]="GPU-";
    for(int i=0,j=4;i<16;i++) {
        if(i==4 || i==6 || i==8 || i==10) buf[j++]='-';
        std::snprintf(buf+j,3,"%02x",static_cast<unsigned char>(prop.uuid.bytes[i]));
        j+=2;
    }
    const char *allowed=std::getenv("CUDA_VISIBLE_DEVICES");
    if(!allowed || std::strcmp(allowed,buf)) throw std::runtime_error("Incorrect CUDA device for HC");
    std::memcpy(uuid,buf,sizeof(uuid));
}
}
void hc::device() {
    std::call_once(ready,probe);
}
void hc::record(int stage, std::uint64_t units, std::uint64_t launches, std::uint64_t bytes) {
    if(stage<0 || stage>=4 || !units || !launches || !bytes || bytes>(128ULL<<20))
        throw std::runtime_error("Invalid CUDA HC counter or device allocation");
    const int off=stage*3;
    stages[off].fetch_add(units);
    stages[off+1].fetch_add(launches);
    long long peak=stages[off+2].load();
    while(peak<(long long)bytes && !stages[off+2].compare_exchange_weak(peak,(long long)bytes)) {}
}
extern "C" JNIEXPORT jlongArray JNICALL Java_org_fudan_wgs_hc_HcRuntime_snapshot(JNIEnv *env,jclass){
    jlong data[12];
    for(int i=0;i<12;i++) data[i]=stages[i].load();
    jlongArray output=env->NewLongArray(12);
    if(output)env->SetLongArrayRegion(output,0,12,data);
    return output;
}
extern "C" JNIEXPORT jstring JNICALL Java_org_fudan_wgs_hc_HcRuntime_deviceName(JNIEnv *env,jclass){
    return env->NewStringUTF(uuid);
}
