#include "hc_runtime.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <jni.h>
#include <algorithm>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {
constexpr int block_size = 128;
constexpr int table_length = 80001;
constexpr int max_input = 2 * 1024 * 1024;
constexpr int max_results = 65536;
constexpr size_t table_bytes = table_length * sizeof(double);
constexpr size_t max_bytes = table_bytes + max_input * sizeof(double)
                           + max_results * (3*sizeof(int) + sizeof(double)) + 8;
static_assert(max_bytes < 128u * 1024 * 1024, "Genotyping workspace exceeds module limit");

void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

// Keep the same argument order, tolerance and bin boundaries as GATK 4.2.
// The correction table is sampled from the resident Java implementation.
__device__ __forceinline__ double log_pair(double a, double b, const double *table) {
    if (a > b) { double swap = a; a = b; b = swap; }
    if (a == -CUDART_INF) return b;
    const double delta = __dsub_rn(b,a);
    const double correction = delta < 8.0
        ? table[__double2int_rz(__dadd_rn(__dmul_rn(delta,10000.0),0.5))] : 0.0;
    return __dadd_rn(b,correction);
}

// One CTA per diploid genotype, one launch for all events in the batch.
// Per-read contributions are parallel. Serial accumulation in original read
// order is necessary at PL rounding boundaries.
__global__ void diploid(const double *values, const int *tasks, const double *table,
                        double log_two, double *output) {
    const int slot = blockIdx.x;
    const int x = tasks[3*slot], y = tasks[3*slot+1], reads = tasks[3*slot+2];
    __shared__ double part[block_size];
    double sum = 0.0;
    for (int base=0; base<reads; base+=block_size) {
        const int i = base + threadIdx.x;
        if (i < reads) {
            const double a = values[x+i];
            part[threadIdx.x] = x == y ? __dadd_rn(a,log_two) : log_pair(a,values[y+i],table);
        }
        __syncthreads();
        if (threadIdx.x == 0)
            for (int k=0; k<min(reads-base,block_size); ++k) sum = __dadd_rn(sum,part[k]);
        __syncthreads();
    }
    if (threadIdx.x == 0) output[slot] = __dsub_rn(sum,__dmul_rn(double(reads),log_two));
}

struct Workspace {
    std::mutex guard;
    cudaStream_t stream = nullptr;
    unsigned char *device = nullptr, *host = nullptr, *mapped = nullptr;
    size_t capacity = 0;
    ~Workspace() {
        if (stream) cudaStreamSynchronize(stream);
        if (device) cudaFree(device);
        if (host) cudaFreeHost(host);
        if (stream) cudaStreamDestroy(stream);
    }
    void reserve(JNIEnv *env, jdoubleArray jacobian, size_t required) {
        if (capacity >= required) return;
        if (!stream) check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        if (device) { check(cudaFree(device)); device=nullptr; }
        if (host) { check(cudaFreeHost(host)); host=nullptr; }
        capacity = 0;
        const size_t next = std::min(max_bytes, std::max<size_t>(1u<<20,2*required));
        check(cudaMalloc(&device,next));
        check(cudaHostAlloc(&host,next,cudaHostAllocMapped));
        check(cudaHostGetDevicePointer(&mapped,host,0));
        env->GetDoubleArrayRegion(jacobian,0,table_length,reinterpret_cast<jdouble*>(host));
        if (env->ExceptionCheck()) throw std::runtime_error("Missing GATK Jacobian corrections");
        check(cudaMemcpyAsync(device,host,table_bytes,cudaMemcpyHostToDevice,stream));
        capacity = next;
    }
};
} // namespace

extern "C" JNIEXPORT void JNICALL Java_org_fudan_wgs_hc_FudanDiploidBatch_evaluate(
        JNIEnv* env, jclass, jdoubleArray values, jint cells, jintArray layout, jint count,
        jdoubleArray jacobian, jdouble log_two, jdoubleArray result) {
    static Workspace w;
    std::unique_lock<std::mutex> lock;
    try {
        lock = std::unique_lock<std::mutex>(w.guard);
        if (!values || !layout || !result || !jacobian || cells<=0 || cells>max_input
                || count<=0 || count>max_results || env->GetArrayLength(values)<cells
                || env->GetArrayLength(layout)<3*count || env->GetArrayLength(result)<count
                || env->GetArrayLength(jacobian)!=table_length)
            throw std::invalid_argument("Invalid genotype batch shape");
        hc::device();
        const size_t task_offset = table_bytes + size_t(cells)*sizeof(double);
        const size_t end = task_offset + size_t(count)*3*sizeof(int);
        const size_t output_offset = (end + 7) & ~size_t(7);
        const size_t required = output_offset + size_t(count)*sizeof(double);
        if (required>max_bytes) throw std::invalid_argument("Invalid genotype workspace size");
        w.reserve(env,jacobian,required);
        auto* tasks = reinterpret_cast<jint*>(w.host + task_offset);
        env->GetIntArrayRegion(layout,0,3*count,tasks);
        if (env->ExceptionCheck()) throw std::runtime_error("Missing genotype task layout");
        uint64_t units = 0;
        for (int t=0; t<3*count; t+=3) {
            int x=tasks[t], y=tasks[t+1], r=tasks[t+2];
            if (x<0 || y<x || r<=0 || r>32768 || y>cells-r)
                throw std::invalid_argument("Invalid genotype likelihood offsets");
            units += r;
        }
        env->GetDoubleArrayRegion(values,0,cells,reinterpret_cast<jdouble*>(w.host+table_bytes));
        if (env->ExceptionCheck()) throw std::runtime_error("Missing read likelihoods");
        // Small batches fit in a short series of coalesced host reads. Stage
        // larger batches once in device memory for repeated allele accesses.
        unsigned char *input = w.mapped;
        if (units > 65536) {
            check(cudaMemcpyAsync(w.device+table_bytes,w.host+table_bytes,end-table_bytes,
                                  cudaMemcpyHostToDevice,w.stream));
            input = w.device;
        }
        diploid<<<count,block_size,0,w.stream>>>(reinterpret_cast<double*>(input+table_bytes),
            reinterpret_cast<int*>(input+task_offset),reinterpret_cast<double*>(w.device),
            log_two,reinterpret_cast<double*>(w.mapped+output_offset));
        check(cudaGetLastError());
        check(cudaStreamSynchronize(w.stream));
        env->SetDoubleArrayRegion(result,0,count,reinterpret_cast<jdouble*>(w.host+output_offset));
        if (env->ExceptionCheck()) throw std::runtime_error("Cannot return genotype likelihoods");
        hc::record(3,units,1,w.capacity);
    } catch (const std::exception& ex) {
        if (lock.owns_lock() && w.stream) cudaStreamSynchronize(w.stream);
        if (!env->ExceptionCheck()) env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),ex.what());
    }
}
