// Decode authenticated synthetic prepared row-delta zstd frames, in parallel
// batches called from Python. Only the stable libzstd C streaming ABI is used.
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <memory>
#include <vector>
#include <openssl/sha.h>
extern "C" {
struct ZSTD_DCtx_s;
using Ctx = ZSTD_DCtx_s;
struct Input { const void *src; size_t size, pos; };
struct Output { void *dst; size_t size, pos; };
Ctx *ZSTD_createDCtx(void);
size_t ZSTD_freeDCtx(Ctx *);
size_t ZSTD_initDStream(Ctx *);
size_t ZSTD_decompressStream(Ctx *, Output *, Input *);
size_t ZSTD_decompressDCtx(Ctx *, void *, size_t, const void *, size_t);
unsigned long long ZSTD_getFrameContentSize(const void *, size_t);
unsigned ZSTD_isError(size_t);
}

struct Frame { int64_t start, m, offset, bytes, nnz; };
struct Block {
    const int64_t *ptr;
    int32_t *index;
    uint8_t *state;
};
static inline bool valid_sha(const void *data, size_t bytes, const uint8_t *expected) {
    uint8_t buf[32];
    return SHA256(static_cast<const uint8_t *>(data), bytes, buf) && !memcmp(buf,expected,32);
}

// First decompress just the row offsets to size the destination arrays. This
// avoids a second uncompressed copy of the complete chromosome. The second
// pass validates every frame and recovers all selected indices and states.
extern "C" int frame_batch(int n, int begin, int end, const Frame *frames, const uint8_t *payload,
                const uint8_t *raw_sha, const uint8_t *compressed_sha, int32_t *length,
                const int32_t *mac, const int32_t *missing, const int32_t *dest_ptr,
                const int32_t *dest, const Block *blocks) {
    int f = begin;
    try {
        std::unique_ptr<Ctx, decltype(&ZSTD_freeDCtx)> ctx(ZSTD_createDCtx(), ZSTD_freeDCtx);
        if (!ctx) return -1;
        std::vector<uint32_t> storage;
        for (; f < end; ++f) {
            const Frame &r = frames[f];
            const uint8_t *src = payload+r.offset;
            const size_t hdr = size_t(r.m+1)*4, bytes_per_id=n<65536 ? 2 : 4, size = hdr + (bytes_per_id+1)*r.nnz;
            const size_t need = (blocks ? size : hdr);
            if (storage.size()*4 < need) storage.resize((need+3)/4);
            auto *p = storage.data();
            if (!blocks) {
                if (ZSTD_getFrameContentSize(src,r.bytes) != size ||
                    !valid_sha(src,r.bytes,compressed_sha+32*f)) return f+1;
                Input in{src,size_t(r.bytes),0};
                Output out{p,hdr,0};
                if (ZSTD_isError(ZSTD_initDStream(ctx.get())) ||
                    ZSTD_isError(ZSTD_decompressStream(ctx.get(),&out,&in)) ||
                    out.pos != hdr) return f+1;
            } else {
                if (ZSTD_decompressDCtx(ctx.get(),p,size,src,r.bytes) != size ||
                    !valid_sha(p,size,raw_sha+32*f)) return f+1;
            }
            if (p[0] != 0 || p[r.m] != r.nnz) return f+1;
            for (int j = 0; j < r.m; ++j) {
                const int v = r.start+j;
                if (p[j] > p[j+1] || p[j+1] > r.nnz) return f+1;
                const int len = int(p[j+1]-p[j]);
                if (len < missing[v] || len > n || len > mac[v]+missing[v]) return f+1;
                if (!blocks) { length[v]=len; continue; }
                if (length[v] != len) return f+1;
                auto *bytes = reinterpret_cast<uint8_t *>(p+r.m+1);
                auto *s = bytes+bytes_per_id*r.nnz+p[j];
                std::vector<uint32_t> unpacked;
                uint32_t *idx;
                if (n<65536) {
                    unpacked.resize(len);
                    for(int k=0;k<len;k++){
                        uint16_t sample;
                        memcpy(&sample,bytes+2*(p[j]+k),sizeof(sample));
                        unpacked[k]=sample;
                    }
                    idx=unpacked.data();
                } else idx=p+r.m+1+p[j];
                uint64_t last=0;
                int ac=0, na=0, invalid=0;
                for (int k=0; k<len; ++k) {
                    uint32_t delta=idx[k];
                    invalid |= ((k>0) & (delta==0)) | (s[k]<1) | (s[k]>3);
                    last += delta;
                    idx[k] = uint32_t(last);
                    na += (s[k]==3);
                    ac += s[k];
                }
                if (invalid || last >= unsigned(n) || ac-3*na!=mac[v] || na!=missing[v]) return f+1;
                for (int k=dest_ptr[v]; k<dest_ptr[v+1]; ++k) {
                    const int key=dest[k], col=key<0 ? -key-1 : key;
                    const Block &b=blocks[key<0];
                    const int64_t a=b.ptr[col];
                    if (b.ptr[col+1]-a != len) return f+1;
                    memcpy(b.index+a,idx,4*len);
                    memcpy(b.state+a,s,len);
                }
            }
        }
        return 0;
    } catch (...) { return f+1; }
}
