// Only diploid, synthetic ALT-minor CSCs produced by fullexport are accepted.
#include <cmath>
#include <cstdint>

extern "C" int unpack_csc(int n, int m, const int64_t *p, const int32_t *i,
                          const double *x, const double *maf, uint8_t *state,
                          int32_t *mac, int32_t *missing) {
    for (int j = 0; j < m; ++j) {
        int prev = -1, count = 0, absent = 0, bad = 0;
        const double fill = 2 * maf[j];
        if (!(fill > 0 && fill <= 1)) return j + 1;
        for (int64_t k = p[j]; k < p[j + 1]; ++k) {
            const int row = i[k];
            bad |= (row <= prev) | (row >= n);
            prev = row;
            const double value = x[k];
            const int one = value == 1, two = value == 2;
            const int miss = (value == fill) & !one;
            bad |= !(one | two | miss);
            state[k] = uint8_t(one + 2*two + 3*miss);
            count += one + 2*two;
            absent += miss;
        }
        // A mean of 1 is indistinguishable from a heterozygote. Any
        // ambiguous imputation also fails per-job original missing counts.
        if (bad || count <= 0 || count > n - absent ||
            std::abs((1. - (2.*(n-absent) - count)/(2.*(n-absent))) - maf[j]) > 1e-15)
            return j + 1;
        mac[j] = count;
        missing[j] = absent;
    }
    return 0;
}
