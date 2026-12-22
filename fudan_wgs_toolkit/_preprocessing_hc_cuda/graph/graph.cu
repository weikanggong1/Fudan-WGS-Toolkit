// One CUDA block per pending sequence, one launch per GATK assembly graph.
// Equality always checks the original bytes. The hash only selects a bucket.
#include "hc_runtime.h"
#include <cuda_runtime.h>
#include <jni.h>
#include <algorithm>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace {
constexpr size_t limit = size_t(128) << 20;
constexpr unsigned empty = 0xffffffffU;
constexpr int maxWindows = 4096;
static_assert(sizeof(unsigned) == sizeof(jint), "Expected 32-bit JNI integers");

void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

__host__ __device__ unsigned capacity(unsigned n) {
    unsigned v = 1;
    while (v < 2 * n) v <<= 1;
    return v;
}

__device__ __forceinline__ unsigned mix(unsigned h) {
    h ^= h >> 16;
    h *= 0x7feb352dU;
    h ^= h >> 15;
    return h;
}

__device__ __forceinline__ bool same(const unsigned char* a, const unsigned char* b, int k) {
    for (int i = 0; i < k; ++i) if (a[i] != b[i]) return false;
    return true;
}

__global__ void classifyGraph(const unsigned char* bases, const int* offsets, int k,
                              unsigned* graphEdges, unsigned mask, unsigned* labels,
                              unsigned* mapped) {
    const int row = blockIdx.x;
    const int start = offsets[row];
    const int windows = offsets[row + 1] - start;
    const int pos = start + row * (k - 1);
    const unsigned char* seq = bases + pos;
    const unsigned slots = capacity(windows);
    extern __shared__ unsigned table[];
    unsigned* chosen = table + slots;
    for (unsigned j = threadIdx.x; j < slots; j += blockDim.x) table[j] = empty;
    __syncthreads();
    for (int j = threadIdx.x; j < windows; j += blockDim.x) {
        const unsigned char* word = seq + j;
        unsigned hash = 2166136261U;
        for (int i = 0; i < k; ++i) hash = (hash ^ word[i]) * 16777619U;

        // Within one sequence choose the earliest matching offset, regardless
        // of warp order. This preserves the order of duplicate set insertion.
        unsigned local = mix(hash) & (slots - 1);
        for (;;) {
            unsigned owner = atomicCAS(table + local, empty, unsigned(j));
            if (owner == empty) break;
            if (same(word, seq + owner, k)) {
                atomicMin(table + local, unsigned(j));
                break;
            }
            local = (local + 1) & (slots - 1);
        }
        chosen[j] = local;
        unsigned code = 0;
        if (j + 1 < windows) {
            // Every equal (k+1)-mer gets the same opaque label throughout the
            // graph. Its numerical value never participates in a graph choice.
            unsigned s = mix((hash ^ word[k]) * 16777619U) & mask;
            for (;;) {
                unsigned owner = atomicCAS(graphEdges + s, empty, unsigned(pos + j));
                if (owner == empty) { code = unsigned(pos + j); break; }
                if (same(word, bases + owner, k + 1)) { code = owner; break; }
                s = (s + 1) & mask;
            }
        }
        labels[start + j] = code;
    }
    __syncthreads();
    // Keep the provisional edge keys on the device. The duplicate bit
    // can only be decided after every lane has published its first offset.
    // Publish each final word once, without a read from host memory.
    for (int j = threadIdx.x; j < windows; j += blockDim.x) {
        const unsigned flag = table[chosen[j]] != unsigned(j) ? 0x80000000U : 0;
        if (mapped) mapped[start+j] = labels[start+j] | flag;
        else if (flag) labels[start+j] |= flag;
    }
}

struct Workspace {
    cudaStream_t stream = nullptr;
    unsigned char* device = nullptr;
    size_t allocated = 0;
    static constexpr size_t pinned_limit = 1u << 20;
    jint* host = nullptr;
    unsigned* mapped = nullptr;
    std::vector<jint> large;
    jint* staging(size_t words) {
        if (words > pinned_limit / sizeof(jint)) {
            large.resize(words);
            return large.data();
        }
        if (!host) check(cudaHostAlloc(&host, pinned_limit, cudaHostAllocMapped));
        if (!mapped) check(cudaHostGetDevicePointer(&mapped, host, 0));
        return host;
    }
    std::mutex mutex;
    void reserve(size_t need) {
        if (need > limit) throw std::runtime_error("Graph buffer exceeds its memory limit");
        if (!stream) check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        if (allocated >= need) return;
        if (device) check(cudaFree(device));
        device = nullptr;
        allocated = 0;
        size_t bytes = 65536;
        while (bytes < need) bytes <<= 1;
        check(cudaMalloc(&device, bytes));
        allocated = bytes;
    }
    ~Workspace() {
        if (stream) cudaStreamSynchronize(stream);
        if (host) cudaFreeHost(host);
        if (device) cudaFree(device);
        if (stream) cudaStreamDestroy(stream);
    }
};

void run(JNIEnv* env, jbyteArray bases, jintArray offsets, jint k, jintArray output) {
    if (!bases || !offsets || !output || k <= 0 || k > 512)
        throw std::invalid_argument("Invalid graph inputs");
    const int rows = env->GetArrayLength(offsets) - 1;
    const int length = env->GetArrayLength(bases);
    const int windows = env->GetArrayLength(output);
    if (rows < 1 || windows < rows || size_t(windows) > limit / sizeof(unsigned)
            || int64_t(windows) + int64_t(rows) * (k - 1) != length)
        throw std::invalid_argument("Inconsistent graph dimensions");
    const size_t padded = (size_t(length) + 3) & ~size_t(3);
    const size_t header = padded + sizeof(jint) * (rows + 1);
    const unsigned slots = capacity(windows);
    const size_t required = header + sizeof(unsigned) * (size_t(slots) + windows);
    if (required > limit) throw std::invalid_argument("Graph exceeds dispatch bounds");
    hc::device();
    static Workspace data;
    std::lock_guard<std::mutex> guard(data.mutex);
    auto* host = data.staging(std::max(header / sizeof(jint), size_t(windows)));
    auto ends = host + padded / sizeof(jint);
    env->GetIntArrayRegion(offsets, 0, rows + 1, ends);
    if (env->ExceptionCheck()) return;
    if (ends[0] != 0 || ends[rows] != windows) throw std::invalid_argument("Bad graph endpoints");
    unsigned maximum = 0;
    for (int r = 0; r < rows; ++r) {
        int64_t n = int64_t(ends[r + 1]) - ends[r];
        if (n < 1 || n > maxWindows) throw std::invalid_argument("Bad graph row length");
        maximum = std::max(maximum, unsigned(n));
    }
    env->GetByteArrayRegion(bases, 0, length, reinterpret_cast<jbyte*>(host));
    if (env->ExceptionCheck()) return;
    data.reserve(required);
    auto edge = reinterpret_cast<unsigned*>(data.device + header);
    auto labels = edge + slots;
    // The copy of the input precedes all writes to host in this stream.
    // Larger returns retain the asynchronous bulk transfer.
    auto* mapped = (host == data.host && windows <= 16384) ? data.mapped : nullptr;
    try {
        check(cudaMemcpyAsync(data.device, host, header, cudaMemcpyHostToDevice, data.stream));
        check(cudaMemsetAsync(edge, 0xff, slots * sizeof(unsigned), data.stream));
        const size_t shared = (capacity(maximum) + maximum) * sizeof(unsigned);
        classifyGraph<<<rows, 128, shared, data.stream>>>(
            data.device, reinterpret_cast<const int*>(data.device + padded), k, edge, slots - 1, labels, mapped);
        check(cudaGetLastError());
        if (!mapped)
            check(cudaMemcpyAsync(host, labels, windows * sizeof(jint), cudaMemcpyDeviceToHost, data.stream));
        check(cudaStreamSynchronize(data.stream));
    } catch (...) {
        cudaStreamSynchronize(data.stream);
        throw;
    }
    env->SetIntArrayRegion(output, 0, windows, host);
    if (!env->ExceptionCheck()) hc::record(1, windows, 1, data.allocated);
}

void fail(JNIEnv* env, const char* message) {
    if (env->ExceptionCheck()) return;
    jclass type = env->FindClass("java/lang/IllegalStateException");
    if (type) env->ThrowNew(type, message);
}
} // namespace

extern "C" JNIEXPORT void JNICALL
Java_org_broadinstitute_hellbender_tools_walkers_haplotypecaller_readthreading_FudanGraphBatch_classify(
        JNIEnv* env, jclass, jbyteArray bases, jintArray offsets, jint k, jintArray output) {
    try {
        run(env, bases, offsets, k, output);
    } catch (const std::exception& e) {
        fail(env, e.what());
    } catch (...) {
        fail(env, "CUDA graph classification failed");
    }
}
