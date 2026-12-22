#pragma once
// Read-level and base-level metrics for Picard's default, non-bisulfite mode.
// All batch data stay on the device. Only sufficient statistics leave the GPU.
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace multi11 {
using Count = unsigned long long;
constexpr int max_words = 1024;
__constant__ Count adapter_words[max_words];
__constant__ int adapter_count;

// The Java API supplies the installed adapter defaults at launch. Do not
// distribute any oligos as part of the executable or the source tree.
inline void load_adapters() {
    const char* data = std::getenv("FUDAN_QC_ADAPTERS");
    if (!data || !*data) throw std::runtime_error("QC adapter configuration missing");
    std::set<Count> words;
    const char* letters = "=ACMGRSVTWYHKDBN";
    const std::string all(data);
    for (size_t start = 0; start < all.size();) {
        auto end = all.find(',', start);
        if (end == std::string::npos) end = all.size();
        auto seq = all.substr(start, end - start);
        start = end + 1;
        if (seq.size() < 16 || seq.size() > 512 || seq.find_first_not_of("ACGTN") != std::string::npos)
            throw std::runtime_error("Invalid QC adapter format");
        for (size_t i = 0; i+16 <= seq.size(); i++) {
            int ns = 0;
            Count forward = 0, reverse = 0;
            for (int j = 0; j < 16; j++) {
                char ch = seq[i+j];
                ns += (ch == 'N');
                Count code = std::strchr(letters, ch) - letters;
                Count comp = code == 15 ? 15 : (8 / code);
                forward = (forward << 4) | code;
                reverse |= comp << (j * 4);
            }
            if (ns <= 1) { words.insert(forward); words.insert(reverse); }
        }
    }
    int count = static_cast<int>(words.size());
    if (!count || count > max_words) throw std::runtime_error("Unexpected number of QC adapter words");
    std::vector<Count> packed(words.begin(), words.end());
    CUDA_OK(cudaMemcpyToSymbol(adapter_words, packed.data(), count * sizeof(Count)));
    CUDA_OK(cudaMemcpyToSymbol(adapter_count, &count, sizeof(int)));
}

// Both strands of each 16-mer are already in the device table.
__device__ inline bool is_adapter(const Read& r, const uint8_t* data, bool rc) {
    if (r.len < 16) return false;
    const auto seq = reinterpret_cast<const uint8_t*>(cigar(r, data) + r.n_cigar);
    const int start = rc ? r.len - 16 : 0;
    Count word = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int j = i + start;
        word = (word << 4) | ((seq[j / 2] >> (4 - (j & 1) * 4)) & 15);
    }
    for (int i = 0; i < adapter_count; ++i) {
        Count x = word ^ adapter_words[i];
        x |= x >> 2;
        x |= x >> 1;
        x &= 0x1111111111111111ULL;
        if ((x & (x-1)) == 0) return true;
    }
    return false;
}

constexpr int nbin = 65536;
constexpr int slots = 1 << 23;
constexpr int stripes = 1024;
enum Counter {
    TOTAL, PF, NOISE, ALIGNED, ALIGNED_BP, HQ_READ, HQ_BP, HQ_Q20,
    MM, HQ_MM, INDELS, MAPPED_PAIR, IMPROPER, FORWARD, CHIMERA, TESTED,
    ADAPTER, SOFT, HARD, END_SOFT, END_READS, N_COUNTERS
};
struct Metrics {
    // Striping counters reduces same-address contention on large batches.
    Count scalar[N_COUNTERS][stripes];
    Count length[nbin], aligned[nbin], mismatches[nbin], bad[nbin];
};
struct Entry { Count key, count; };
struct Aggregate {
    int error;
    Metrics groups[3];
    Entry pairs[slots];
};

__device__ inline int field_size(uint8_t type) {
    switch (type) {
    case 'A': case 'c': case 'C': return 1;
    case 's': case 'S': return 2;
    case 'i': case 'I': case 'f': return 4;
    case 'd': return 8;
    default: return 0;
    }
}
__device__ inline uint32_t le_uint(const uint8_t* p, int width) {
    uint32_t v = 0;
    for (int i = 0; i < width; ++i)
        v |= uint32_t(p[i]) << (8*i);
    return v;
}
struct Tags { bool sa, noise, mate_mq, low_mq; };

__device__ inline bool tags(const Read& r, const uint8_t* data, Tags& result) {
    const auto p0 = reinterpret_cast<const uint8_t*>(cigar(r, data) + r.n_cigar);
    const uint8_t* p = p0 + (r.len + 1)/2 + r.len;
    const auto end = data + r.end;
    while (p < end) {
        if (end - p < 3) return false;
        const uint8_t a = *p++, b = *p++, t = *p++;
        if (a == 'S' && b == 'A') result.sa = true;
        if (t == 'Z' || t == 'H') {
            while (p < end && *p) ++p;
            if (p == end) return false;
            ++p;
        } else if (t == 'B') {
            if (end - p < 5) return false;
            auto width = field_size(p[0]);
            uint32_t n = le_uint(p + 1, 4);
            p += 5;
            if (!width || n > (end - p)/width) return false;
            p += uint64_t(n) * width;
        } else {
            int width = field_size(t);
            if (!width || end - p < width) return false;
            if ((a == 'X' && b == 'N') || (a == 'M' && b == 'Q')) {
                if (t != 'A' && t != 'f' && t != 'd') {
                    uint32_t v = le_uint(p, width);
                    if (a == 'X') result.noise = (v == 1);
                    else {
                        result.mate_mq = true;
                        result.low_mq = v < 20 || ((t=='c'||t=='s'||t=='i') && (p[width-1] & 128));
                    }
                } else if (a == 'M') return false;
            }
            p += width;
        }
    }
    return p == end;
}

// TLEN outliers can span hundreds of megabases. Store distinct (orientation,
// size) bins, including the tail used in median, MAD, widths and maximum.
__device__ inline void insert(Aggregate* out, unsigned int orientation, unsigned int size) {
    const Count key = (Count(orientation+1) << 32) | size;
    uint32_t index = (size ^ (orientation * 0x9e3779b9U)) * 0x85ebca6bU;
    index ^= index >> 16;
    for (int probe = 0; probe < 512; ++probe) {
        auto& e = out->pairs[(index + probe) & (slots-1)];
        Count observed = atomicCAS(&e.key, 0ULL, key);
        if (!observed || observed == key) {
            atomicAdd(&e.count, 1ULL);
            return;
        }
    }
    atomicExch(&out->error, 2);
}

__device__ inline void add(Metrics& m, int k, Count n = 1) {
    if (n) atomicAdd(&m.scalar[k][(blockIdx.x * blockDim.x + threadIdx.x) & (stripes-1)], n);
}
__global__ void collect(const Read* rows, int n, const uint8_t* data, const char* ref,
                        const int64_t* offsets, Aggregate* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Read r = rows[i];
    const auto f = r.flag;
    if (f & (BAM_FSECONDARY | BAM_FSUPPLEMENTARY)) return;
    if (r.len < 0 || r.len >= nbin || r.isize == INT32_MIN) {
        atomicExch(&out->error, 1); return;
    }
    const bool paired = f & BAM_FPAIRED, first = f & BAM_FREAD1;
    const bool pf = !(f & BAM_FQCFAIL), mapped = !(f & BAM_FUNMAP);
    const bool rev = f & BAM_FREVERSE;
    const bool hq = r.mapq >= 20;
    const bool both = paired && mapped && !(f & BAM_FMUNMAP);
    auto& m = out->groups[paired ? (first ? 0 : 1) : 2];
    add(m, TOTAL);
    const uint32_t* ops = cigar(r, data);
    int q = 0, matched = 0, mismatch = 0, q20 = 0;
    int hard = 0, soft = 0, indels = 0, end_soft = 0;
    int64_t pos = r.pos;
    if (!pf || !mapped) {
        for (int k = 0; k < r.len; ++k)
            if (base(r, data, k) == 'N') atomicAdd(&m.bad[rev ? r.len-1-k : k], 1ULL);
        if (!pf && !both) return;
    }
    bool seen_aligned = false;
    for (uint32_t c = 0; c < r.n_cigar; c++) {
        const int op = ops[c] & 15, span = ops[c] >> 4;
        if (op != BAM_CHARD_CLIP && op != BAM_CSOFT_CLIP) seen_aligned = true;
        if (op == BAM_CMATCH || op == BAM_CEQUAL || op == BAM_CDIFF) {
            if (q + span > r.len) { atomicExch(&out->error, 3); return; }
            if (pf && mapped) {
                const auto seq_off = offsets[r.tid];
                const int64_t len = offsets[r.tid+1] - seq_off;
                for (int j = 0; j < span && pos + j < len; ++j) {
                    const char call = base(r, data, q+j);
                    const char rb = ref[seq_off + pos + j];
                    bool diff = call != (rb == '.' ? 'N' : rb);
                    ++matched;
                    mismatch += diff;
                    q20 += qual(r, data, q+j) >= 20;
                    // Picard 2.25 uses the block-local index here.
                    if (diff || call == 'N') atomicAdd(&m.bad[rev ? r.len-1-j : j], 1ULL);
                }
            }
            pos += span;
            q += span;
        } else if (op == BAM_CINS) { q += span; ++indels; }
        else if (op == BAM_CDEL || op == BAM_CREF_SKIP) { pos += span; indels += (op == BAM_CDEL); }
        else if (op == BAM_CHARD_CLIP) hard += span;
        else if (op == BAM_CSOFT_CLIP) {
            soft += span; q += span;
            if (seen_aligned != rev) end_soft += span;
        } else if (op != BAM_CPAD) { atomicExch(&out->error, 3); return; }
        if (q > r.len) { atomicExch(&out->error, 3); return; }
    }

    int orientation = 0;
    unsigned int size = r.isize < 0 ? -r.isize : r.isize;
    if (both) {
        bool same = rev == bool(f & BAM_FMREVERSE);
        const bool fr = rev ? (r.mpos < pos - 1) : r.isize > 0;
        orientation = same ? 2 : (fr ? 0 : 1);
        if (!first && !(f & BAM_FDUP) && size) insert(out, orientation, size);
    }
    if (!pf) return;
    Tags t{};
    if (!tags(r, data, t)) { atomicExch(&out->error, 4); return; }
    add(m, PF); add(m, NOISE, t.noise);
    atomicAdd(&m.length[r.len], 1ULL);
    atomicAdd(&m.aligned[q-soft], 1ULL);
    if (!mapped || r.mapq == 0) add(m, ADAPTER, is_adapter(r, data, mapped && rev));
    add(m, HARD, hard);
    if (!mapped) return;
    add(m, ALIGNED); add(m, FORWARD, !rev);
    add(m, SOFT, soft); add(m, END_SOFT, end_soft); add(m, END_READS, end_soft != 0);
    add(m, ALIGNED_BP, matched); add(m, MM, mismatch); add(m, INDELS, indels);
    add(m, IMPROPER, paired && !(f & BAM_FPROPER_PAIR));
    add(m, MAPPED_PAIR, both);
    if (both ? (!t.mate_mq || (!t.low_mq && hq)) : hq) {
        add(m, TESTED);
        add(m, CHIMERA, t.sa || (both && (r.tid != r.mtid || size > 100000 || orientation != 0)));
    }
    if (hq) { add(m, HQ_READ); add(m, HQ_BP, matched); add(m, HQ_Q20, q20); add(m, HQ_MM, mismatch); }
    atomicAdd(&m.mismatches[hq ? mismatch : 0], 1ULL);
}

inline void write_stats(std::ostream& f, const Aggregate& a) {
    for (int g = 0; g < 3; ++g) {
        const auto& m = a.groups[g];
        f << "C " << g;
        for (const auto& col : m.scalar) {
            Count sum = 0;
            for (auto value : col) sum += value;
            f << ' ' << sum;
        }
        f << '\n';
        for (int j = 0; j < nbin; ++j) {
            if (m.length[j] || m.aligned[j] || m.mismatches[j] || m.bad[j])
                f << "H " << g << ' ' << j << ' ' << m.length[j] << ' ' << m.aligned[j]
                  << ' ' << m.mismatches[j] << ' ' << m.bad[j] << '\n';
        }
    }
    for (const auto& bin : a.pairs)
        if (bin.key) f << "I " << ((bin.key >> 32)-1) << ' ' << (bin.key & 0xffffffffULL)
                       << ' ' << bin.count << '\n';
    f << "END\n";
}
} // namespace multi11

class Multi {
    multi11::Aggregate* accum = nullptr;
public:
    explicit Multi(const std::vector<int64_t>&) {
        multi11::load_adapters();
        CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&accum), sizeof(*accum)));
        CUDA_OK(cudaMemset(accum, 0, sizeof(*accum)));
        CUDA_OK(cudaDeviceSynchronize());
    }
    Multi(const Multi&) = delete;
    Multi& operator=(const Multi&) = delete;
    ~Multi() { if (accum) cudaFree(accum); }
    void process(const Read* d_reads, int n, const uint8_t* d_data, const char* d_ref,
                 const int64_t* d_offsets, cudaStream_t stream) {
        if (!n) return;
        multi11::collect<<<(n+127)/128, 128, 0, stream>>>(d_reads, n, d_data, d_ref, d_offsets, accum);
        CUDA_OK(cudaGetLastError());
    }
    void finish(const std::string& prefix) {
        using namespace multi11;
        std::unique_ptr<Aggregate> a(new Aggregate);
        CUDA_OK(cudaMemcpy(a.get(), accum, sizeof(*accum), cudaMemcpyDeviceToHost));
        if (a->error) throw std::runtime_error("QC alignment/insert metrics rejected input or full hash table, error " + std::to_string(a->error));
        std::ofstream f;
        f.exceptions(std::ios::badbit | std::ios::failbit);
        f.open(prefix + ".multi.counts");
        write_stats(f, *a);
        f.close();
    }
};
