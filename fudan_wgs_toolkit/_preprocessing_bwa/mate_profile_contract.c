/* Link both implementations in one executable without invoking alignment.
 * Rename the patched translation unit's public symbols to keep the original
 * mem_matesw resolvable only from the upstream static library. */
#include <stdint.h>
#include <stdio.h>
#ifndef BWA_PAIR_SOURCE
#error Explicit candidate source path required
#endif
#define mem_pestat candidate_mem_pestat
#define mem_matesw candidate_mem_matesw
#define mem_pair candidate_mem_pair
#define mem_sam_pe candidate_mem_sam_pe
#include BWA_PAIR_SOURCE
#undef mem_pestat
#undef mem_matesw
#undef mem_pair
#undef mem_sam_pe

typedef int rescue_api(const mem_opt_t *, const bntseq_t *, const uint8_t *,
                      const mem_pestat_t *, const mem_alnreg_t *, int,
                      const uint8_t *, mem_alnreg_v *);
typedef int cached_api(const mem_opt_t *, const bntseq_t *, const uint8_t *,
                      const mem_pestat_t *, const mem_alnreg_t *, int,
                      const uint8_t *, mem_alnreg_v *, mem_matesw_workspace_t *);
typedef void release_api(mem_matesw_workspace_t *);
extern rescue_api mem_matesw;

_Static_assert(__builtin_types_compatible_p(__typeof__(candidate_mem_matesw), rescue_api),
               "Unexpected patched mem_matesw signature");
_Static_assert(__builtin_types_compatible_p(__typeof__(mem_matesw_cached), cached_api),
               "Unexpected cached rescue signature");
_Static_assert(__builtin_types_compatible_p(__typeof__(mem_matesw_workspace_destroy), release_api),
               "Unexpected workspace release signature");

/* Volatile loads keep the symbol relocations even in optimized builds. */
static rescue_api *volatile upstream = &mem_matesw;
static rescue_api *volatile patched = &candidate_mem_matesw;
static cached_api *volatile cached = &mem_matesw_cached;
static release_api *volatile release_workspace = &mem_matesw_workspace_destroy;

int main(void) {
    if (!upstream || !patched || upstream == patched || !cached || !release_workspace)
        return 1;
    puts("BWA mem_matesw ABI: upstream and patched symbols linked");
    return 0;
}
