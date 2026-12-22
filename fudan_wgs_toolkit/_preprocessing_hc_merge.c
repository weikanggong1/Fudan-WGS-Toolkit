/* Validate batches of complete GATK records without converting or emitting text.
 * Unsupported spellings and malformed batches go to the scalar reader for its
 * exact integer/UTF-8 rules and diagnostics. No state is committed on failure.
 */
#include <stdint.h>
#include <string.h>

static int positive(const char *p, const char *end, uint64_t *result) {
    /* Coordinates in this fast path use 1..18 decimal digits. */
    if (p == end || end - p > 18) return 0;
    uint64_t n = 0;
    for (; p < end; ++p) {
        unsigned digit = (unsigned)(*p - '0');
        if (digit > 9) return 0;
        n = n * 10 + digit;
    }
    *result = n;
    return n != 0;
}

struct cursor {
    uint64_t index;
    uint64_t pos;
    uint64_t block_end;
    uint64_t rows;
};

int hc_scan(const char *p, size_t size, size_t max_line,
            const char *const *names, const size_t *widths,
            const uint64_t *lengths, size_t n_contigs,
            unsigned char *seen, struct cursor *state) {
    const char *stop = p + size;
    struct cursor s = *state;
    while (p != stop) {
        const char *nl = memchr(p, '\n', (size_t)(stop - p));
        if (!nl || (size_t)(nl + 1 - p) > max_line || *p == '#') return 0;
        const char *f[10];
        f[0] = p;
        for (int i = 1; i < 10; ++i) {
            const char *tab = memchr(f[i-1], '\t', (size_t)(nl - f[i-1]));
            if (!tab) return 0;
            f[i] = tab + 1;
        }
        if (memchr(f[9], '\t', (size_t)(nl - f[9]))) return 0;
        size_t len = (size_t)(f[1] - 1 - p);
        while (s.index < n_contigs &&
               (len != widths[s.index] || memcmp(p, names[s.index], len))) {
            ++s.index;
            s.pos = s.block_end = 0;
        }
        if (s.index == n_contigs) return 0;
        uint64_t pos;
        if (!positive(f[1], f[2]-1, &pos) || pos > lengths[s.index] ||
            pos < s.pos || pos <= s.block_end) return 0;
        const char *limit = f[8]-1;
        uint64_t end = 0;
        for (const char *q = f[7]; q < limit;) {
            const char *sep = memchr(q, ';', (size_t)(limit - q));
            const char *field_end = sep ? sep : limit;
            if (field_end - q >= 4 && !memcmp(q, "END=", 4)) {
                if (end || !positive(q+4, field_end, &end)) return 0;
            }
            q = field_end + 1;
        }
        if (end) {
            if (end < pos || end > lengths[s.index]) return 0;
        } else {
            size_t ref_len = (size_t)(f[4]-1-f[3]);
            if (!ref_len || ref_len-1 > lengths[s.index]-pos) return 0;
        }
        s.block_end = (f[5]-1-f[4] == 9 && !memcmp(f[4], "<NON_REF>", 9)) ? end : 0;
        s.pos = pos;
        ++s.rows;
        seen[s.index] = 1;
        p = nl + 1;
    }
    *state = s;
    return 1;
}
