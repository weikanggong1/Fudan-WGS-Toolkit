#include <jni.h>
#include <cuda_runtime_api.h>
#include "pairhmm_cuda.h"
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Context {
    phmm_cuda_context* backend = nullptr;
    uint64_t max_device_bytes = 0;
    uint32_t max_batch_pairs = 0;
    int max_native_threads = 0;
    std::array<jfieldID,5> fields{};
    jfieldID hap_field = nullptr;
    std::vector<phmm_read> reads;
    std::vector<phmm_haplotype> haps;
    std::vector<double> results;
};
void fail(JNIEnv* env, const std::string& message) {
    if (!env->ExceptionCheck()) env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), message.c_str());
}
uint64_t setting(const char* name, uint64_t fallback, uint64_t maximum) {
    const char* raw = std::getenv(name);
    if (!raw) return fallback;
    std::size_t used = 0;
    unsigned long long value = std::stoull(raw, &used);
    if (used != std::string(raw).size() || value == 0 || value > maximum) throw std::runtime_error(std::string("Invalid bounded setting: ") + name);
    return value;
}
Context* context(jlong pointer) {
    if (!pointer) throw std::runtime_error("Missing CUDA PairHMM context");
    return reinterpret_cast<Context*>(static_cast<uintptr_t>(pointer));
}
std::string quoted(const std::string& value) {
    std::ostringstream out; out << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c >= 32 && c < 127) out << c;
        else out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << unsigned(c);
    }
    out << '"'; return out.str();
}
uint32_t copy_array(JNIEnv* env, jobject holder, jfieldID field, uint8_t*& cursor, const uint8_t* end) {
    auto array = static_cast<jbyteArray>(env->GetObjectField(holder, field));
    if (!array || env->ExceptionCheck()) throw std::runtime_error("Missing PairHMM byte array");
    const jsize length = env->GetArrayLength(array);
    if (length <= 0 || end - cursor < length) {
        env->DeleteLocalRef(array); throw std::runtime_error("PairHMM JNI host input bound exceeded");
    }
    env->GetByteArrayRegion(array, 0, length, reinterpret_cast<jbyte*>(cursor));
    env->DeleteLocalRef(array);
    if (env->ExceptionCheck()) throw std::runtime_error("Could not copy PairHMM input");
    cursor += length;
    return static_cast<uint32_t>(length);
}
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_intel_gkl_pairhmm_IntelPairHmm_createNative(JNIEnv* env, jclass, jint device, jint threads) {
    try {
        const char* visible = std::getenv("CUDA_VISIBLE_DEVICES");
        if (!visible || !*visible || std::string(visible).find(',') != std::string::npos) throw std::runtime_error("CUDA_VISIBLE_DEVICES must explicitly select one authorized GPU");
        if (device != 0) throw std::runtime_error("Single-visible-GPU adapter requires local device ordinal 0");
        std::unique_ptr<Context> owner(new Context);
        owner->max_device_bytes = setting("FNIT_PAIRHMM_MAX_DEVICE_BYTES", 2ULL << 30, 18ULL << 30);
        owner->max_batch_pairs = static_cast<uint32_t>(setting("FNIT_PAIRHMM_MAX_BATCH_PAIRS",256,65536));
        owner->max_native_threads = threads;
        char error[2048] = {};
        const int code = phmm_cuda_create(device, owner->max_device_bytes, owner->max_batch_pairs, &owner->backend, error, sizeof(error));
        if (code || !owner->backend) throw std::runtime_error(std::string("CUDA PairHMM create failed: ") + error);
        return static_cast<jlong>(reinterpret_cast<uintptr_t>(owner.release()));
    } catch (const std::exception& error) { fail(env,error.what()); return 0; }
}

extern "C" JNIEXPORT void JNICALL
Java_com_intel_gkl_pairhmm_IntelPairHmm_computePackedNative(JNIEnv* env, jclass, jlong pointer,
        jobjectArray java_reads, jobjectArray java_haps, jdoubleArray output, jlong payload_bytes) {
    try {
        Context* owner = context(pointer);
        const jsize nr = env->GetArrayLength(java_reads), nh = env->GetArrayLength(java_haps);
        const uint64_t pairs = static_cast<uint64_t>(nr) * static_cast<uint64_t>(nh);
        if (nr <= 0 || nh <= 0 || pairs > 16ULL * 1024 * 1024 || pairs != static_cast<uint64_t>(env->GetArrayLength(output))) throw std::runtime_error("Invalid bounded PairHMM output shape");
        if (payload_bytes<=0 || payload_bytes>128LL*1024*1024) throw std::runtime_error("PairHMM JNI host input bound exceeded");
        if (!owner->hap_field) {
            jclass rc=env->FindClass("org/broadinstitute/gatk/nativebindings/pairhmm/ReadDataHolder");
            if (!rc) throw std::runtime_error("Missing GATK read class");
            jclass hc=env->FindClass("org/broadinstitute/gatk/nativebindings/pairhmm/HaplotypeDataHolder");
            if (!hc) throw std::runtime_error("Missing GATK haplotype class");
            const char* names[] = {"readBases","readQuals","insertionGOP","deletionGOP","overallGCP"};
            for (size_t k=0;k<5;++k) {
                owner->fields[k]=env->GetFieldID(rc,names[k],"[B");
                if (!owner->fields[k]) throw std::runtime_error("GATK read field ABI mismatch");
            }
            owner->hap_field=env->GetFieldID(hc,"haplotypeBases","[B");
            if (!owner->hap_field) throw std::runtime_error("GATK haplotype field ABI mismatch");
            env->DeleteLocalRef(rc);env->DeleteLocalRef(hc);
        }
        char error[2048]={};
        uint8_t* cursor=phmm_cuda_stage_input(owner->backend,nr,nh,payload_bytes,error,sizeof(error));
        if (!cursor) throw std::runtime_error(std::string("Cannot stage PairHMM input: ")+error);
        const uint8_t* end=cursor+payload_bytes;
        auto& reads=owner->reads; auto& haps=owner->haps; auto& results=owner->results;
        reads.resize(nr); haps.resize(nh); results.resize(pairs);
        for (jsize i=0;i<nr;++i) {
            jobject holder=env->GetObjectArrayElement(java_reads,i);
            if (!holder) throw std::runtime_error("Null PairHMM read holder");
            uint8_t* base=cursor;
            uint32_t n=copy_array(env,holder,owner->fields[0],cursor,end);
            for(size_t k=1;k<5;++k)
                if(copy_array(env,holder,owner->fields[k],cursor,end)!=n)
                    throw std::runtime_error("Inconsistent PairHMM read array lengths");
            env->DeleteLocalRef(holder);
            reads[i]={base,base+n,base+2*n,base+3*n,base+4*n,n};
        }
        for(jsize i=0;i<nh;++i) {
            jobject holder=env->GetObjectArrayElement(java_haps,i);
            if(!holder) throw std::runtime_error("Null PairHMM haplotype holder");
            uint8_t* base=cursor;
            haps[i]={base,copy_array(env,holder,owner->hap_field,cursor,end)};
            env->DeleteLocalRef(holder);
        }
        if(cursor!=end) throw std::runtime_error("PairHMM payload length changed during JNI copy");
        phmm_stats call_stats{};
        if(phmm_cuda_compute(owner->backend,reads.data(),static_cast<uint32_t>(nr),haps.data(),static_cast<uint32_t>(nh),0,results.data(),&call_stats,error,sizeof(error))) throw std::runtime_error(std::string("CUDA PairHMM compute failed: ")+error);
        env->SetDoubleArrayRegion(output,0,static_cast<jsize>(pairs),results.data());
    } catch(const std::exception& error) { fail(env,error.what()); }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_intel_gkl_pairhmm_IntelPairHmm_statsNative(JNIEnv* env,jclass,jlong pointer) {
    try {
        Context* owner=context(pointer);phmm_stats stats{};
        if(phmm_cuda_get_stats(owner->backend,&stats)) throw std::runtime_error("Cannot read CUDA provider counters");
        cudaDeviceProp properties{};
        cudaError_t code=cudaGetDeviceProperties(&properties,stats.device_ordinal);
        if(code!=cudaSuccess) throw std::runtime_error(std::string("CUDA device evidence failed: ")+cudaGetErrorString(code));
        std::ostringstream uuid;
        for(unsigned char value:properties.uuid.bytes) uuid<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(value);
        std::ostringstream out;out<<std::setprecision(17)<<"{\"provider\":"<<quoted(phmm_cuda_provider())
            <<",\"device_ordinal\":"<<stats.device_ordinal<<",\"device_name\":"<<quoted(properties.name)<<",\"device_uuid_hex\":"<<quoted(uuid.str())
            <<",\"compute_calls\":"<<stats.compute_calls<<",\"input_pairs\":"<<stats.input_pairs<<",\"gpu_pairs\":"<<stats.gpu_pairs
            <<",\"gpu_kernel_launches\":"<<stats.gpu_kernel_launches<<",\"cpu_double_fallback_pairs\":"<<stats.cpu_double_fallback_pairs
            <<",\"gpu_double_fallback_pairs\":"<<phmm_cuda_gpu_double_pairs(owner->backend)
            <<",\"gpu_dp_cells\":"<<stats.gpu_dp_cells<<",\"h2d_bytes\":"<<stats.h2d_bytes<<",\"d2h_bytes\":"<<stats.d2h_bytes
            <<",\"gpu_kernel_milliseconds\":"<<stats.gpu_kernel_milliseconds<<",\"host_wall_milliseconds\":"<<stats.host_wall_milliseconds
            <<",\"owned_allocated_bytes\":"<<stats.owned_allocated_bytes<<",\"owned_peak_allocated_bytes\":"<<stats.owned_peak_allocated_bytes
            <<",\"invalid_gpu_result_pairs\":"<<stats.invalid_gpu_result_pairs
            <<",\"device_free_bytes_before\":"<<(stats.memory_snapshot_before_valid?std::to_string(stats.device_free_bytes_before):"null")
            <<",\"device_free_bytes_after\":"<<(stats.memory_snapshot_after_valid?std::to_string(stats.device_free_bytes_after):"null")
            <<",\"device_total_bytes\":"<<((stats.memory_snapshot_before_valid||stats.memory_snapshot_after_valid)?std::to_string(stats.device_total_bytes):"null")
            <<",\"max_device_bytes\":"<<owner->max_device_bytes<<",\"max_batch_pairs\":"<<owner->max_batch_pairs
            <<",\"requested_native_threads\":"<<owner->max_native_threads<<",\"precision\":\"FP32_with_counted_GKL_double_underflow_fallback\"}";
        return env->NewStringUTF(out.str().c_str());
    }catch(const std::exception& error){fail(env,error.what());return nullptr;}
}
extern "C" JNIEXPORT void JNICALL
Java_com_intel_gkl_pairhmm_IntelPairHmm_destroyNative(JNIEnv* env,jclass,jlong pointer) {
    try {std::unique_ptr<Context> owner(context(pointer));phmm_cuda_destroy(owner->backend);owner->backend=nullptr;}
    catch(const std::exception& error){fail(env,error.what());}
}
