
#include <cuda_runtime.h>
#include <jni.h>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
enum Mode { CLIP = 0, GLOBAL = 1, LEADING = 2, IGNORE = 3 };
enum Step { MATCH = 0, INSERT = 1, ERASE = 2, SOFT = 3 };
struct Cell { int score, horizontal, width; };

__device__ __forceinline__ int boundary(int k, int open, int extend, int mode) {
    return k && (mode == GLOBAL || mode == LEADING) ? open + (k-1)*extend : 0;
}

// Trace records are signed jump lengths. All cells on one anti-diagonal
// occupy adjacent words. Only two columns of score exchange are live.
__global__ void __launch_bounds__(1024)
align_kernel(const unsigned char* sequences, int n, int m, int match, int miss,
             int open, int extend, int mode, short *trace, int *path, bool mapped) {
    const int col = threadIdx.x;
    const int pitch = m + 1;
    const bool live = col < m;
    const int neg = -1073741824;
    extern __shared__ Cell exchange[];
    // One block owns both inputs. For short pairs coalesce the host reads
    // once instead of submitting two DMA transfers for every alignment.
    if (mapped) {
        auto* local = reinterpret_cast<unsigned char*>(exchange + 2*pitch);
        for (int k=col; k<n+m; k+=blockDim.x) local[k]=sequences[k];
        __syncthreads();
        sequences = local;
    }
    const unsigned char b = live ? sequences[n+col] : 0;
    Cell *prior = exchange, *next = exchange + pitch;
    int upper = boundary(col+1,open,extend,mode);
    int corner = boundary(col,open,extend,mode);
    int vertical = neg, height = 0;
    int endpoint = 0, high = -2147483647;
    // Lane j visits (i,j) in increasing row order, receiving the left cell
    // from lane j-1 in the previous wave. All lanes join every barrier.
    for (int t=0; t<n+m-1; ++t) {
        const int row = t-col;
        if (live && static_cast<unsigned>(row) < static_cast<unsigned>(n)) {
            Cell left = col ? prior[col-1] : Cell{boundary(row+1,open,extend,mode),neg,0};
            int h = left.horizontal + extend;
            int width = left.width + 1;
            if (left.score + open > h) { h = left.score + open; width = 1; }
            vertical += extend;
            ++height;
            if (upper + open > vertical) { vertical = upper + open; height = 1; }
            const int diagonal = corner + (sequences[row] == b ? match : miss);
            // Diagonal wins ties, then horizontal. A tied gap extends.
            const bool straight = diagonal >= h && diagonal >= vertical;
            const int jump = straight ? 0 : (h >= vertical ? -width : height);
            upper = max(-100000000, max(diagonal, max(h, vertical)));
            trace[t*m + col] = static_cast<short>(jump);
            next[col] = Cell{upper,h,width};
            corner = left.score;
            if (col == m-1 && upper >= high) { high = upper; endpoint = row+1; }
        }
        __syncthreads();
        Cell* tmp = next; next = prior; prior = tmp;
    }
    // Each lane still holds its bottom-edge score. Select the endpoint and
    // reconstruct the reverse run list without transferring an N x M matrix.
    if (live) exchange[col].score = upper;
    if (col == m-1) exchange[m] = Cell{high,endpoint,0};
    __syncthreads();
    if (col != 0) return;

    int i = mode == GLOBAL ? n : exchange[m].horizontal;
    int j = m;
    int best = exchange[m].score;
    if (mode == CLIP || mode == IGNORE) {
        for (int c=1; c<=m; ++c) {
            const int score = exchange[c-1].score;
            if (score > best || (score == best && abs(n-c) < abs(i-j))) {
                best = score; i = n; j = c;
            }
        }
    }
    int runs = 0, state = MATCH, count = m-j;
    if (mode == CLIP && count) { path[2+runs++] = count*4 + SOFT; count = 0; }
    while (i > 0 && j > 0) {
        const int jump = trace[(i+j-2)*m + j-1];
        const int type = jump > 0 ? ERASE : (jump < 0 ? INSERT : MATCH);
        if (type != state && count) { path[2+runs++] = count*4 + state; count = 0; }
        state = type;
        count += jump ? abs(jump) : 1;
        i -= jump ? max(jump,0) : 1;
        j -= jump ? max(-jump,0) : 1;
    }
    if (mode == IGNORE) count += j;
    path[2+runs++] = count*4 + state;
    if (mode == CLIP && j) path[2+runs++] = j*4 + SOFT;
    if ((mode == GLOBAL || mode == LEADING) && (i || j))
        path[2+runs++] = i ? i*4 + ERASE : j*4 + INSERT;
    path[0] = runs;
    path[1] = mode == CLIP ? i : (mode == IGNORE ? i-j : 0);
}

void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void fail(JNIEnv *env, const std::exception& e) {
    if (!env->ExceptionCheck())
        env->ThrowNew(env->FindClass("java/lang/IllegalStateException"),e.what());
}

constexpr int RMAX = 8192, CMAX = 1024, MAX_SEQ = RMAX+CMAX;
constexpr size_t FIXED_BYTES = MAX_SEQ + (MAX_SEQ+4)*sizeof(int);
static_assert(FIXED_BYTES + size_t(MAX_SEQ)*CMAX*sizeof(short) <= 19u*1024*1024,
              "SW buffers exceed the per-JVM workspace reservation");
struct Device {
    cudaStream_t stream = nullptr;
    unsigned char *input = nullptr;
    short *trace = nullptr;
    int *path = nullptr;
    unsigned char *host_input = nullptr;
    int *host_path = nullptr;
    unsigned char *mapped_input = nullptr;
    int *mapped_path = nullptr;
    size_t capacity = 0;
    ~Device(){
        if(stream) cudaStreamSynchronize(stream);
        if(input) cudaFree(input);
        if(trace) cudaFree(trace);
        if(path) cudaFree(path);
        if(host_input) cudaFreeHost(host_input);
        if(host_path) cudaFreeHost(host_path);
        if(stream) cudaStreamDestroy(stream);
    }
    void init() {
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        check(cudaMalloc(&input,MAX_SEQ));
        check(cudaMalloc(&path,(MAX_SEQ+4)*sizeof(int)));
        check(cudaHostAlloc(&host_input,MAX_SEQ,cudaHostAllocMapped));
        check(cudaHostAlloc(&host_path,(MAX_SEQ+4)*sizeof(int),cudaHostAllocMapped));
        check(cudaHostGetDevicePointer(&mapped_input,host_input,0));
        check(cudaHostGetDevicePointer(&mapped_path,host_path,0));
    }
    void reserve(size_t entries) {
        if (entries <= capacity) return;
        if (trace) { check(cudaFree(trace)); trace = nullptr; capacity = 0; }
        size_t next = 65536;
        while (next < entries) next *= 2;
        next = std::min(next, size_t(MAX_SEQ)*CMAX);
        check(cudaMalloc(&trace,next*sizeof(short)));
        capacity = next;
    }
};
} // namespace

#define BIND(name) Java_com_intel_gkl_smithwaterman_IntelSmithWaterman_##name
extern "C" JNIEXPORT jstring JNICALL BIND(deviceUuid)(JNIEnv *env, jclass) {
    try {
        int count = 0;
        check(cudaGetDeviceCount(&count));
        if (count != 1) throw std::runtime_error("Expected exactly one visible CUDA device");
        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties,0));
        constexpr char hex[] = "0123456789abcdef";
        std::string uuid = "GPU-";
        for (int i=0; i<16; ++i) {
            if (i==4 || i==6 || i==8 || i==10) uuid += '-';
            const unsigned char b = properties.uuid.bytes[i];
            uuid += hex[b >> 4];
            uuid += hex[b & 15];
        }
        return env->NewStringUTF(uuid.c_str());
    } catch (const std::exception& ex) { fail(env,ex); return nullptr; }
}

extern "C" JNIEXPORT jlong JNICALL BIND(openCuda)(JNIEnv *env, jclass) {
    try {
        check(cudaSetDevice(0));
        std::unique_ptr<Device> d(new Device);
        d->init();
        return static_cast<jlong>(reinterpret_cast<uintptr_t>(d.release()));
    } catch (const std::exception& ex) { fail(env,ex); return 0; }
}

extern "C" JNIEXPORT jintArray JNICALL BIND(computeCuda)(JNIEnv *env, jclass, jlong ptr,
    jbyteArray ref, jbyteArray alt, jint match, jint miss, jint open, jint extend, jint mode) {
    Device* d = reinterpret_cast<Device*>(static_cast<uintptr_t>(ptr));
    try {
        if (!d || !ref || !alt || mode < CLIP || mode > IGNORE)
            throw std::invalid_argument("Invalid CUDA binding arguments");
        int n=env->GetArrayLength(ref), m=env->GetArrayLength(alt);
        if (n<1 || n>RMAX || m<1 || m>CMAX) throw std::invalid_argument("Bad alignment bounds");
        check(cudaSetDevice(0));
        d->reserve(size_t(n+m-1)*m);
        env->GetByteArrayRegion(ref,0,n,reinterpret_cast<jbyte*>(d->host_input));
        if(env->ExceptionCheck()) return nullptr;
        env->GetByteArrayRegion(alt,0,m,reinterpret_cast<jbyte*>(d->host_input+n));
        if(env->ExceptionCheck()) return nullptr;
        const bool mapped = n+m <= 2048;
        if (!mapped) check(cudaMemcpyAsync(d->input,d->host_input,n+m,cudaMemcpyHostToDevice,d->stream));
        const size_t shared = 2*(m+1)*sizeof(Cell) + (mapped ? n+m : 0);
        align_kernel<<<1,32*((m+31)/32),shared,d->stream>>>(
            mapped ? d->mapped_input : d->input,n,m,match,miss,open,extend,mode,
            d->trace,mapped ? d->mapped_path : d->path,mapped);
        check(cudaGetLastError());
        if (!mapped) check(cudaMemcpyAsync(d->host_path,d->path,(n+m+4)*sizeof(int),cudaMemcpyDeviceToHost,d->stream));
        check(cudaStreamSynchronize(d->stream));
        int runs = d->host_path[0];
        if(runs<1 || runs>n+m+2) throw std::runtime_error("Invalid CUDA traceback dimensions");
        jintArray ans=env->NewIntArray(runs+1);
        if(ans) env->SetIntArrayRegion(ans,0,runs+1,d->host_path+1);
        return ans;
    } catch (const std::exception &ex) {
        if(d && d->stream) cudaStreamSynchronize(d->stream);
        fail(env,ex);
        return nullptr;
    }
}

extern "C" JNIEXPORT jlong JNICALL BIND(releaseCuda)(JNIEnv *env,jclass,jlong ptr) {
    try {
        check(cudaSetDevice(0));
        std::unique_ptr<Device> d(reinterpret_cast<Device*>(static_cast<uintptr_t>(ptr)));
        if (!d) throw std::invalid_argument("Missing Smith-Waterman context");
        check(cudaStreamSynchronize(d->stream));
        // reserve() frees the old trace before growing. Capacity never shrinks,
        // so the final allocation equals the peak of the three device buffers.
        return static_cast<jlong>(FIXED_BYTES + d->capacity*sizeof(short));
    } catch (const std::exception& ex) { fail(env,ex); return 0; }
}
