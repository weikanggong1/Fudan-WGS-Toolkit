"""Persistent synthetic sample propensities with exact per-variant missing counts.

A calibration contains population quantile boundaries and relative selection
weights only. The same population seed is used on every chromosome. In the
absence of calibration the eight strata below are deliberately artificial.
"""
from __future__ import annotations

import math
import numpy as np


_DEFAULT = {
    "quantile_edges": [i / 8 for i in range(9)],
    "weights": [0.40, 0.50, 0.62, 0.76, 0.90, 1.08, 1.48, 2.26],
}


def normalize_missingness(calibration):
    """Validate an optional aggregate missingness model without sample IDs."""
    if calibration is None:
        return None
    if not isinstance(calibration, dict) or set(calibration) != {"quantile_edges", "weights"}:
        raise ValueError("missingness requires only quantile_edges and weights")
    edges, weights = calibration["quantile_edges"], calibration["weights"]
    if (not isinstance(edges, list) or not isinstance(weights, list)
            or not 1 <= len(weights) <= 512 or len(edges) != len(weights) + 1):
        raise ValueError("missingness needs 1..512 weights and one extra quantile edge")
    if any(type(v) not in (int, float) or not 0 <= v <= 1000 or not math.isfinite(v)
           for v in edges + weights):
        raise ValueError("missingness values must be finite numbers in [0, 1000]")
    if edges[0] != 0 or edges[-1] != 1 or any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("missingness quantile edges must increase from 0 to 1")
    if min(weights) < 0.001 or any(a > b for a, b in zip(weights, weights[1:])):
        raise ValueError("missingness weights must be nondecreasing in [0.001, 1000]")
    return {"quantile_edges": list(map(float, edges)), "weights": list(map(float, weights))}


class MissingnessModel:
    """Select distinct synthetic individuals, sharing risk across loci.

    The constructor allocates O(n) storage once. For sparse calls, repeated
    categorical sampling keeps each individual's first arrival. For dense
    calls, independent exponential arrival times implement the same weighted
    sampling law without a potentially long rejection loop.
    """

    def __init__(self, n, seed, calibration=None):
        if type(n) is not int or n < 1 or type(seed) is not int or seed < 0:
            raise ValueError("n must be positive and seed nonnegative integers")
        spec = normalize_missingness(calibration) or _DEFAULT
        self.n = n
        # A fixed rank permutation preserves the individual effect even when
        # frame boundaries, generation order or chromosome workers change.
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0, 871]))
        labels = rng.permutation(n)
        stops = np.rint(n * np.asarray(spec["quantile_edges"])).astype(np.int64)
        weights = np.empty(n, dtype=np.float64)
        weights[labels] = np.repeat(spec["weights"], np.diff(stops))
        self._cdf = np.cumsum(weights)
        self._cdf /= self._cdf[-1]
        self._inverse = 1.0 / weights
        concentration = float(np.mean(weights**2) / np.mean(weights)**2)
        self._sparse_limit = max(1, int(0.1 * n / concentration))
        self._cdf.flags.writeable = self._inverse.flags.writeable = False

    def draw(self, size, rng):
        """Draw exactly size distinct np.int64 indices using the locus RNG."""
        if (not isinstance(size, (int, np.integer)) or isinstance(size, bool)
                or not 0 <= size <= self.n):
            raise ValueError("missing sample count must be an integer in [0,n]")
        size = int(size)
        if size == 0 or size == self.n:
            return np.arange(size, dtype=np.int64)
        if size == 1:
            return self._cdf.searchsorted(rng.random(1), side="right").astype(np.int64, copy=False)
        if size <= self._sparse_limit:
            # The extra draws reduce repeated allocations. Taking the first
            # distinct hits in arrival order avoids preferentially low IDs.
            batch = self._cdf.searchsorted(rng.random(size + size // 8), side="right")
            while True:
                _, first = np.unique(batch, return_index=True)
                if first.size >= size:
                    return batch[np.sort(first)[:size]].astype(np.int64, copy=False)
                more = self._cdf.searchsorted(rng.random(max(4, 2 * (size - first.size))), side="right")
                batch = np.concatenate((batch, more))
        times = rng.standard_exponential(self.n) * self._inverse
        chosen = np.argpartition(times, size - 1)[:size]
        return chosen.astype(np.int64, copy=True)
