#include "pairhmm_internal.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstring>
#include <memory>
#include <string>

namespace {
struct DeviceRead { uint64_t offset; uint32_t length; uint32_t reserved; };
struct DeviceHap { uint64_t offset; uint32_t length; uint32_t reserved; };
constexpr unsigned WARP = 32;
constexpr float MIN_ACCEPTED = 1e-28f;
constexpr uint32_t MAX_PINNED_RESULTS = 65536;
// A separate launch is useful for many low-probability cells, not sparse
// isolated failures. Both paths evaluate the same FP64 recurrence.
constexpr uint32_t MIN_DOUBLE_BATCH = 4;
constexpr uint64_t MIN_DOUBLE_CELLS = 65536;
void checked(cudaError_t result, const char *where) {
    if (result != cudaSuccess) throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(result));
}
uint64_t add_bytes(uint64_t a, uint64_t b) {
    if (b > UINT64_MAX - a) throw std::overflow_error("PairHMM allocation size overflow");
    return a + b;
}
template <typename T> void grow(T *&ptr, size_t &capacity, size_t required, uint64_t &owned, uint64_t &peak) {
    if (required <= capacity) return;
    if (ptr) { checked(cudaFree(ptr), "cudaFree old buffer"); owned -= capacity; ptr = nullptr; capacity = 0; }
    checked(cudaMalloc(reinterpret_cast<void **>(&ptr), required), "cudaMalloc buffer");
    capacity = required;
    owned += required; peak = std::max(peak, owned);
}
void add_stats(phmm_stats &a, const phmm_stats &b) {
    a.compute_calls += b.compute_calls; a.input_pairs += b.input_pairs;
    a.gpu_pairs += b.gpu_pairs; a.gpu_kernel_launches += b.gpu_kernel_launches;
    a.cpu_double_fallback_pairs += b.cpu_double_fallback_pairs;
    a.gpu_dp_cells += b.gpu_dp_cells; a.h2d_bytes += b.h2d_bytes; a.d2h_bytes += b.d2h_bytes;
    a.gpu_kernel_milliseconds += b.gpu_kernel_milliseconds;
    a.host_wall_milliseconds += b.host_wall_milliseconds;
    a.device_ordinal = b.device_ordinal;
    a.owned_allocated_bytes = b.owned_allocated_bytes;
    a.owned_peak_allocated_bytes = std::max(a.owned_peak_allocated_bytes, b.owned_peak_allocated_bytes);
    a.device_free_bytes_before = b.device_free_bytes_before;
    a.device_free_bytes_after = b.device_free_bytes_after;
    a.device_total_bytes = b.device_total_bytes;
    a.invalid_gpu_result_pairs += b.invalid_gpu_result_pairs;
    a.memory_snapshot_before_valid = b.memory_snapshot_before_valid;
    a.memory_snapshot_after_valid = b.memory_snapshot_after_valid;
}

/* One block per read-haplotype pair. Two anti-diagonals of each state are
 * stored in shared memory, indexed by read row; no full DP matrix. Each cell
 * uses GKL's three-state unbanded recurrence. Host log10 removes the original scale.
 * No tensor cores or reduced-precision arithmetic are used. */
template<class T>
__global__ void __launch_bounds__(1024) pairhmm_wavefront(const uint8_t *bytes, const DeviceRead *reads,
                                const DeviceHap *haps, uint32_t hap_count,
                                uint64_t first_pair, uint32_t batch_pairs,
                                const T *phred, const T *match_to_match,
                                uint32_t stride, T *scaled_results, const uint32_t *replay) {
    const uint32_t local_pair = blockIdx.x;
    if (local_pair >= batch_pairs) return;
    const uint64_t pair = first_pair + (std::is_same<T,double>::value ? replay[local_pair] : local_pair);
    const DeviceRead r = reads[pair / hap_count];
    const DeviceHap h = haps[pair % hap_count];
    const uint8_t *rb = bytes + r.offset;
    const uint8_t *q = rb + r.length, *iq = q + r.length;
    const uint8_t *dq = iq + r.length, *gq = dq + r.length;
    const uint8_t *hb = bytes + h.offset;
    // One read position per lane. Only the upper neighbour is exchanged
    // between lanes. The left and diagonal neighbours live in registers.
    const uint32_t row = threadIdx.x;
    const bool active = row < r.length;
    const uint32_t ri = active ? row : 0;
    const unsigned iqv = iq[ri] & 127u, dqv = dq[ri] & 127u;
    const unsigned hi = iqv > dqv ? iqv : dqv, lo = iqv > dqv ? dqv : iqv;
    const T pmm = match_to_match[hi * (hi + 1) / 2 + lo];
    const T pi = phred[iqv], pd = phred[dqv];
    const T gap = phred[gq[ri] & 127u], gapm = T(1) - gap;
    const T error = phred[q[ri] & 127u];
    const T eq = T(1) - error, ne = error / T(3);
    const uint8_t base = rb[ri];
    constexpr T scale = std::is_same<T,float>::value ? 0x1p120 : 0x1p1020;
    const T initial = scale / static_cast<T>(h.length);

    extern __shared__ double shared[];
    auto* states = reinterpret_cast<T*>(shared);
    T *in = states, *out = states + 3 * stride;
    if (row == 0) {
        in[0] = out[0] = in[stride] = out[stride] = T(0);
        in[2 * stride] = out[2 * stride] = initial;
    }
    __syncthreads();
    T diag_m = T(0), diag_i = T(0), diag_d = row == 0 ? initial : T(0);
    T left_m = T(0), left_d = T(0);
    T final_m = T(0), final_ins = T(0);
    // At t = row + col, the previous diagonal's entry at row-1
    // is (row-1,col). It has already been written for each valid cell.
    // Each lane keeps its old upper neighbour as (row-1,col-1); column
    // zero starts from the constant deletion boundary on the first row.
    // Both swaps are block-wide, including padding lanes and idle tails.
    const uint32_t last = r.length + h.length - 1;
    for (uint32_t t = 0; t < last; ++t) {
        const uint32_t col = t - row;
        if (active && col < h.length) {
            const T up_m = in[row], up_i = in[stride + row], up_d = in[2 * stride + row];
            const uint8_t ref = hb[col];
            const T emission = (base == ref || base == 'N' || ref == 'N') ? eq : ne;
            const T m = ((diag_m * pmm + diag_i * gapm) + diag_d * gapm) * emission;
            const T i = up_m * pi + up_i * gap;
            const T d = left_m * pd + left_d * gap;
            if (row + 1 == r.length) { final_m += m; final_ins += i; }
            out[row + 1] = m;
            out[stride + row + 1] = i;
            out[2 * stride + row + 1] = d;
            diag_m = up_m; diag_i = up_i; diag_d = up_d;
            left_m = m; left_d = d;
        }
        __syncthreads();
        T* tmp = in; in = out; out = tmp;
    }
    if (row + 1 == r.length) scaled_results[local_pair] = final_m + final_ins;
}
}

struct phmm_cuda_context {
    int device = 0;
    uint64_t max_bytes = 0;
    uint32_t max_pairs = 0;
    size_t max_shared = 0;
    cudaStream_t stream = nullptr;
    cudaEvent_t begin = nullptr, end = nullptr;
    uint8_t *bytes = nullptr;
    float *phred = nullptr, *mm = nullptr;
    size_t bytes_capacity = 0;
    uint64_t gpu_double_pairs = 0;
    bool double_tables_ready = false;
    uint64_t owned_bytes = 0, peak_owned_bytes = 0;
    // A context is single-stream and synchronous at the ABI boundary.
    // Reuse host arenas across the many small GATK active regions.
    // One final-row thread per block writes one value into mapped memory.
    // The host reads it only after synchronizing this context's stream.
    float* pinned = nullptr;
    float* mapped = nullptr;
    uint32_t pinned_results = 0;
    std::vector<uint8_t> host_input;
    std::vector<float> large_results;
    uint8_t* input(size_t size) {
        host_input.resize(size);
        return host_input.data();
    }
    phmm_stats total{};
    ~phmm_cuda_context() {
        cudaSetDevice(device);
        if (stream) cudaStreamSynchronize(stream);
        cudaFree(bytes); cudaFree(phred); cudaFree(mm);
        if (pinned) cudaFreeHost(pinned);
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
        if (stream) cudaStreamDestroy(stream);
    }
};

extern "C" const char *phmm_cuda_provider(void) { return "head-native-cuda-pairhmm-fp32-wavefront-packed-H2D-initfix-v1b"; }
extern "C" int phmm_cuda_create(int device, uint64_t max_bytes, uint32_t max_pairs,
                                phmm_cuda_context **output, char *error, size_t capacity) {
    if (output) *output = nullptr;
    try {
        if (!output || max_bytes < (1u << 20) || !max_pairs || device < 0)
            throw std::invalid_argument("Invalid context limits: require >=1MiB and nonzero max_batch_pairs");
        int count = 0; checked(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (device >= count) throw std::invalid_argument("Requested CUDA device ordinal is unavailable");
        checked(cudaSetDevice(device), "cudaSetDevice");
        std::unique_ptr<phmm_cuda_context> c(new phmm_cuda_context);
        c->device = device; c->max_bytes = max_bytes; c->max_pairs = max_pairs;
        cudaDeviceProp prop{}; checked(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
        c->max_shared = prop.sharedMemPerBlock;
        if (max_pairs > static_cast<uint32_t>(prop.maxGridSize[0])) throw std::invalid_argument("max_batch_pairs exceeds the device grid limit");
        size_t free_before = 0, total_before = 0;
        if (cudaMemGetInfo(&free_before, &total_before) == cudaSuccess) {
            c->total.device_free_bytes_before = free_before; c->total.device_total_bytes = total_before;
            c->total.memory_snapshot_before_valid = 1;
        }
        checked(cudaStreamCreateWithFlags(&c->stream, cudaStreamNonBlocking), "cudaStreamCreate");
        checked(cudaEventCreate(&c->begin), "cudaEventCreate begin");
        checked(cudaEventCreate(&c->end), "cudaEventCreate end");
        checked(cudaMalloc(reinterpret_cast<void **>(&c->phred), sizeof(phmm::float_tables().phred)), "cudaMalloc phred");
        c->owned_bytes += sizeof(phmm::float_tables().phred); c->peak_owned_bytes = c->owned_bytes;
        checked(cudaMalloc(reinterpret_cast<void **>(&c->mm), sizeof(phmm::float_tables().mm)), "cudaMalloc mm");
        c->owned_bytes += sizeof(phmm::float_tables().mm); c->peak_owned_bytes = c->owned_bytes;
        checked(cudaMemcpy(c->phred, phmm::float_tables().phred, sizeof(phmm::float_tables().phred), cudaMemcpyHostToDevice), "cudaMemcpy phred");
        checked(cudaMemcpy(c->mm, phmm::float_tables().mm, sizeof(phmm::float_tables().mm), cudaMemcpyHostToDevice), "cudaMemcpy mm");
        if (prop.canMapHostMemory && prop.unifiedAddressing) {
            // At most 1 MiB per JVM. Four bytes per FP32 result, four per
            // compacted index, and eight per replay result, all naturally aligned.
            c->pinned_results = std::min(max_pairs, MAX_PINNED_RESULTS);
            checked(cudaHostAlloc(&c->pinned,size_t(c->pinned_results)*16,cudaHostAllocMapped),
                    "allocate mapped PairHMM output");
            checked(cudaHostGetDevicePointer(&c->mapped,c->pinned,0),"map PairHMM output");
        }
        c->total.device_ordinal = device;
        c->total.owned_allocated_bytes = c->owned_bytes; c->total.owned_peak_allocated_bytes = c->peak_owned_bytes;
        size_t free_after = 0, total_after = 0;
        if (cudaMemGetInfo(&free_after, &total_after) == cudaSuccess) {
            c->total.device_free_bytes_after = free_after; c->total.device_total_bytes = total_after;
            c->total.memory_snapshot_after_valid = 1;
        }
        *output = c.release(); phmm::error_text(error, capacity, ""); return 0;
    } catch (const std::exception &e) { phmm::error_text(error, capacity, e.what()); return 1; }
}
extern "C" void phmm_cuda_destroy(phmm_cuda_context *context) { delete context; }
extern "C" int phmm_cuda_get_stats(const phmm_cuda_context *c, phmm_stats *out) {
    if (!c || !out) return 1;
    *out = c->total; return 0;
}

extern "C" uint64_t phmm_cuda_gpu_double_pairs(const phmm_cuda_context* c) {
    return c ? c->gpu_double_pairs : 0;
}

extern "C" uint8_t* phmm_cuda_stage_input(phmm_cuda_context* c, uint32_t nr, uint32_t nh,
                                           size_t payload, char* error, size_t capacity) {
    try {
        if (!c || !nr || !nh || !payload) throw std::invalid_argument("Invalid staging request");
        const uint64_t head = sizeof(DeviceRead)*uint64_t(nr) + sizeof(DeviceHap)*uint64_t(nh);
        const uint64_t total = add_bytes(head,payload);
        if (total > SIZE_MAX || total > c->max_bytes)
            throw std::invalid_argument("PairHMM staging exceeds the batch limit");
        return c->input(static_cast<size_t>(total)) + head;
    } catch (const std::exception& e) { phmm::error_text(error, capacity, e.what()); return nullptr; }
}

extern "C" int phmm_cuda_compute(phmm_cuda_context *c, const phmm_read *reads, uint32_t nr,
                                 const phmm_haplotype *haps, uint32_t nh, int use_double,
                                 double *output, phmm_stats *stats, char *error, size_t capacity) {
    phmm_stats call{};
    // Physical capacity is immutable; keep its already observed value even
    // when this call deliberately has no fresh whole-device free snapshot.
    call.device_total_bytes = c ? c->total.device_total_bytes : 0;
    // Owned allocations are counted exactly on every call. Device-wide driver
    // queries are diagnostics: sample on allocation growth and every 64 calls,
    // rather than adding two driver transactions to each tiny likelihood batch.
    bool sample_device_memory = c && ((c->total.compute_calls % 64) == 0);
    const auto started = std::chrono::steady_clock::now();
    auto finish = [&] {
        call.host_wall_milliseconds = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        if (c) {
            call.owned_allocated_bytes = c->owned_bytes; call.owned_peak_allocated_bytes = c->peak_owned_bytes;
            size_t free_bytes = 0, total_bytes = 0;
            if (sample_device_memory && cudaSetDevice(c->device) == cudaSuccess && cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
                call.device_free_bytes_after = free_bytes; call.device_total_bytes = total_bytes;
                call.memory_snapshot_after_valid = 1;
            }
            add_stats(c->total, call);
        }
        if (stats) *stats = call;
    };
    try {
        if (!c) throw std::invalid_argument("Null CUDA context");
        call.compute_calls = 1; call.device_ordinal = c->device;
        if (use_double) throw std::invalid_argument("CUDA provider implements FP32; useDoublePrecision=true is unsupported");
        const uint64_t pairs = static_cast<uint64_t>(nr) * nh;
        call.input_pairs = pairs;
        if (!pairs) { finish(); phmm::error_text(error, capacity, ""); return 0; }
        if (!reads || !haps || !output || pairs > SIZE_MAX / sizeof(double))
            throw std::invalid_argument("Null batch argument or overflowing output length");
        checked(cudaSetDevice(c->device), "cudaSetDevice compute");
        uint32_t maximum_read = 0;
        uint64_t packed_size = 0, read_bases = 0, hap_bases = 0;
        for (uint32_t r = 0; r < nr; ++r) {
            const auto &read = reads[r];
            if (!read.length || read.length > phmm::MAX_GPU_READ_LENGTH || !read.bases || !read.quals ||
                !read.insertion_gop || !read.deletion_gop || !read.overall_gcp)
                throw std::invalid_argument("CUDA read length must be 1..1024 and all Phred arrays must be present");
            for (uint32_t i = 0; i < read.length; ++i)
                if (!phmm::valid_base(read.bases[i])) throw std::invalid_argument("Read base outside A/C/G/T/N");
            maximum_read = std::max(maximum_read, read.length);
            read_bases += read.length;
            packed_size = add_bytes(packed_size, static_cast<uint64_t>(read.length) * 5);
        }
        for (uint32_t h = 0; h < nh; ++h) {
            if (!haps[h].length || !haps[h].bases || haps[h].length > INT32_MAX - phmm::MAX_GPU_READ_LENGTH)
                throw std::invalid_argument("Invalid haplotype length or null bases");
            for (uint32_t j = 0; j < haps[h].length; ++j)
                if (!phmm::valid_base(haps[h].bases[j])) throw std::invalid_argument("Haplotype base outside A/C/G/T/N");
            packed_size = add_bytes(packed_size, haps[h].length);
            hap_bases += haps[h].length;
        }
        const uint32_t stride = maximum_read + 1;
        const unsigned threads = ((maximum_read + WARP - 1) / WARP) * WARP;
        const size_t shared_bytes = static_cast<size_t>(6) * stride * sizeof(float);
        if (shared_bytes > c->max_shared) throw std::invalid_argument("Read length exceeds CUDA shared-memory capacity");
        const uint32_t limit = static_cast<uint32_t>(std::min<uint64_t>(c->max_pairs, pairs));
        const size_t read_bytes = static_cast<size_t>(nr) * sizeof(DeviceRead);
        const size_t hap_bytes = static_cast<size_t>(nh) * sizeof(DeviceHap);
        // Metadata and bases share one arena and one transfer. Both metadata
        // structures are 16 bytes; cudaMalloc provides the required alignment.
        const uint64_t data_offset = add_bytes(read_bytes, hap_bytes);
        packed_size = add_bytes(packed_size, data_offset);
        const size_t result_bytes = static_cast<size_t>(limit) * sizeof(float);
        // The tail of one device arena is reused by the two mutually
        // exclusive precisions. No result array is live across calls.
        const uint64_t result_offset = add_bytes(packed_size, 7) & ~uint64_t(7);
        const bool mapped = limit <= c->pinned_results;
        const uint64_t primary_size = mapped ? packed_size : add_bytes(result_offset, result_bytes);
        const uint64_t budget = c->max_bytes - sizeof(phmm::Tables<float>);
        if (primary_size > budget || primary_size > SIZE_MAX)
            throw std::runtime_error("PairHMM batch exceeds context-owned CUDA byte limit");
        const uint64_t both_size = add_bytes(result_offset,
            sizeof(phmm::Tables<double>) + uint64_t(limit)*sizeof(uint32_t) + 7);
        const bool allow_double_batch = mapped && limit >= MIN_DOUBLE_BATCH
            && shared_bytes*2 <= c->max_shared && both_size <= budget;
        const size_t required = allow_double_batch ? both_size : primary_size;
        const bool needs_growth = required > c->bytes_capacity;
        sample_device_memory = sample_device_memory || needs_growth;
        if (sample_device_memory) {
            size_t free_before = 0, total_before = 0;
            if (cudaMemGetInfo(&free_before, &total_before) == cudaSuccess) {
                call.device_free_bytes_before = free_before;
                call.device_total_bytes = total_before;
                call.memory_snapshot_before_valid = 1;
            }
        }
        if (needs_growth) {
            const size_t target = std::min<uint64_t>(budget,std::max<size_t>(required,512u<<10));
            grow(c->bytes, c->bytes_capacity, target, c->owned_bytes, c->peak_owned_bytes);
            c->double_tables_ready = false;
        }
        if (!allow_double_batch) c->double_tables_ready = false;
        uint8_t* packed = c->input(packed_size);
        auto* device_results = mapped ? c->mapped : reinterpret_cast<float*>(c->bytes + result_offset);
        auto* results = c->pinned;
        if (!mapped) {
            c->large_results.resize(limit);
            results = c->large_results.data();
        }
        size_t offset = static_cast<size_t>(data_offset);
        for (uint32_t r = 0; r < nr; ++r) {
            const auto &read = reads[r];
            const DeviceRead meta{offset, read.length, 0};
            std::memcpy(packed + sizeof(DeviceRead) * r, &meta, sizeof(meta));
            for (const uint8_t *array : {read.bases, read.quals, read.insertion_gop, read.deletion_gop, read.overall_gcp}) {
                if (packed + offset != array) std::memcpy(packed + offset, array, read.length);
                offset += read.length;
            }
        }
        for (uint32_t h = 0; h < nh; ++h) {
            const DeviceHap meta{offset, haps[h].length, 0};
            std::memcpy(packed + read_bytes + sizeof(DeviceHap) * h, &meta, sizeof(meta));
            if (packed + offset != haps[h].bases) std::memcpy(packed + offset, haps[h].bases, haps[h].length);
            offset += haps[h].length;
        }
        checked(cudaMemcpyAsync(c->bytes, packed, packed_size, cudaMemcpyHostToDevice, c->stream), "H2D packed metadata, bases and Phreds");
        call.h2d_bytes = packed_size;
        const float log10_initial = ::log10f(std::ldexp(1.0f, 120));
        for (uint64_t first = 0; first < pairs; first += limit) {
            const uint32_t count = static_cast<uint32_t>(std::min<uint64_t>(limit, pairs - first));
            checked(cudaEventRecord(c->begin, c->stream), "record kernel begin");
            pairhmm_wavefront<float><<<count, threads, shared_bytes, c->stream>>>(c->bytes,
                reinterpret_cast<const DeviceRead*>(c->bytes),
                reinterpret_cast<const DeviceHap*>(c->bytes + read_bytes),
                nh, first, count, c->phred, c->mm, stride, device_results, nullptr);
            checked(cudaGetLastError(), "launch PairHMM wavefront");
            ++call.gpu_kernel_launches;
            checked(cudaEventRecord(c->end, c->stream), "record kernel end");
            if (!mapped)
                checked(cudaMemcpyAsync(results, device_results, count * sizeof(float),
                        cudaMemcpyDeviceToHost, c->stream), "D2H scaled likelihoods");
            checked(cudaStreamSynchronize(c->stream), "synchronize PairHMM batch");
            float milliseconds = 0; checked(cudaEventElapsedTime(&milliseconds, c->begin, c->end), "kernel elapsed time");
            call.gpu_kernel_milliseconds += milliseconds; call.gpu_pairs += count;
            call.d2h_bytes += count * sizeof(float);
            auto* index = mapped ? reinterpret_cast<uint32_t*>(results + c->pinned_results) : nullptr;
            uint32_t pending = 0;
            uint64_t replay_cells = 0;
            uint64_t first_invalid = UINT64_MAX;
            for (uint32_t p = 0; p < count; ++p) {
                const uint64_t pair = first + p;
                const float scaled = results[p];
                if (!std::isfinite(scaled) || scaled < 0.0f) {
                    ++call.invalid_gpu_result_pairs;
                    if (first_invalid == UINT64_MAX) first_invalid = pair;
                } else if (scaled < MIN_ACCEPTED) {
                    if (allow_double_batch) {
                        index[pending++] = p;
                        replay_cells += uint64_t(reads[pair/nh].length)*haps[pair%nh].length;
                    } else {
                        ++call.cpu_double_fallback_pairs;
                        output[pair] = phmm::cpu_double(reads[pair/nh],haps[pair%nh]);
                    }
                } else output[pair] = static_cast<double>(::log10f(scaled) - log10_initial);
            }
            if (first_invalid != UINT64_MAX)
                throw std::runtime_error("GPU PairHMM produced NaN/Inf/negative probability at pair index " + std::to_string(first_invalid));
            if (pending < MIN_DOUBLE_BATCH || replay_cells < MIN_DOUBLE_CELLS) {
                for (uint32_t k=0; k<pending; ++k) {
                    const uint64_t pair = first + index[k];
                    ++call.cpu_double_fallback_pairs;
                    output[pair] = phmm::cpu_double(reads[pair/nh],haps[pair%nh]);
                }
                continue;
            }

            // Reuse the original device input. Only the indices of the low
            // pairs cross back to the device. The immutable FP64 table is
            // copied once and retained at the aligned end of this arena.
            const size_t tail = (c->bytes_capacity - sizeof(phmm::Tables<double>)) & ~size_t(7);
            auto* tables = reinterpret_cast<phmm::Tables<double>*>(c->bytes + tail);
            if (!c->double_tables_ready) {
                checked(cudaMemcpyAsync(tables,&phmm::double_tables(),sizeof(*tables),
                    cudaMemcpyHostToDevice,c->stream),"upload double tables");
                call.h2d_bytes += sizeof(*tables);
                c->double_tables_ready = true;
            }
            auto* ids = reinterpret_cast<uint32_t*>(c->bytes + result_offset);
            auto* host = reinterpret_cast<double*>(index + c->pinned_results);
            auto* doubles = reinterpret_cast<double*>(c->mapped + 2*c->pinned_results);
            checked(cudaMemcpyAsync(ids,index,pending*sizeof(uint32_t),cudaMemcpyHostToDevice,c->stream),
                    "upload low-probability pair indices");
            call.h2d_bytes += pending*sizeof(uint32_t);
            checked(cudaEventRecord(c->begin,c->stream),"record replay begin");
            pairhmm_wavefront<double><<<pending,threads,shared_bytes*2,c->stream>>>(c->bytes,
                reinterpret_cast<const DeviceRead*>(c->bytes),
                reinterpret_cast<const DeviceHap*>(c->bytes + read_bytes),
                nh,first,pending,tables->phred,tables->mm,stride,doubles,ids);
            checked(cudaGetLastError(),"launch double replay");
            ++call.gpu_kernel_launches;
            checked(cudaEventRecord(c->end,c->stream),"record replay end");
            checked(cudaStreamSynchronize(c->stream),"synchronize double replay");
            checked(cudaEventElapsedTime(&milliseconds,c->begin,c->end),"replay elapsed time");
            call.gpu_kernel_milliseconds += milliseconds;
            call.d2h_bytes += pending*sizeof(double);
            c->gpu_double_pairs += pending;
            for (uint32_t k=0; k<pending; ++k) {
                if (!std::isfinite(host[k]) || host[k] < 0.0) {
                    ++call.invalid_gpu_result_pairs;
                    throw std::runtime_error("Double replay produced an invalid scaled likelihood");
                }
                output[first + index[k]] = std::log10(host[k]) - std::log10(0x1p1020);
            }
        }
        call.gpu_dp_cells = read_bases * hap_bases;
        finish(); phmm::error_text(error, capacity, ""); return 0;
    } catch (const std::exception &e) {
        sample_device_memory = true; // Keep fresh device evidence on failure.
        if (c && c->stream) cudaStreamSynchronize(c->stream);
        finish(); phmm::error_text(error, capacity, e.what()); return 1;
    }
}
