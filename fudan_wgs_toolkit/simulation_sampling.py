"""Draw per-site synthetic counts from anonymous reference frequency bins.

The calibration contains marginal counts, not phased chromosomes or linked
donor genotypes. Sampling is local to a site. In particular the downsampling
step does not reconstruct a shared subsample of people across sites.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class _Sampling:
    entry: dict
    n: int
    reference_n: int
    called_people: np.ndarray
    minor_count: np.ndarray


def prepare_sampling(entry, n, reference_n):
    """Precompute floating-point source means for one normalized chromosome."""
    if type(n) is not int or type(reference_n) is not int or min(n, reference_n) < 1:
        raise ValueError("n and reference_n must be positive integers")
    bins = entry["frequency_bins"]
    called = np.asarray([b.get("called_alleles_mean", 2*reference_n*(1-b["missing_rate"]))
                         for b in bins], dtype=np.float64) / 2
    minor = np.asarray([b.get("minor_ac_mean", 2*c*b["maf"])
                        for b, c in zip(bins, called)], dtype=np.float64)
    if (not np.all(np.isfinite(called) & np.isfinite(minor)) or
            np.any((called > reference_n) | (minor > called) | (minor < 0))):
        raise ValueError("inconsistent mean called and minor counts")
    return _Sampling(entry, n, reference_n, called, minor)


def _draw_hypergeom(rng, successes, total, draws):
    """Draw from a finite population, including NumPy's very large-count edge."""
    if max(successes, total-successes) < 1_000_000_000:
        return rng.hypergeometric(successes, total-successes, draws)
    # NumPy caps each category below 10**9. In such profiles only, invert
    # a uniform variate using the SciPy distribution already in the toolkit.
    from scipy.stats import hypergeom
    return int(hypergeom.ppf(1.0-rng.random(), total, successes, draws))


def _row_streams(rows, keys):
    """Reuse one PCG64 object, starting each draw at an independent 128-bit state."""
    # The increment is fixed and odd. Any 128-bit state is valid for PCG64.
    # Reset the *whole* state (also the uint32 buffer) so previous rejection
    # draws cannot affect this row. Avoid rebuilding a SeedSequence per site.
    source = np.random.PCG64(0)
    rng = np.random.Generator(source)
    state = source.state
    for i in rows:
        state["state"]["state"] = (int(keys[i, 0]) << 64) | int(keys[i, 1])
        source.state = state
        yield i, rng


def _downsample(called, minor, n, reference_n, u, keys):
    """Draw called diploids, then draw minor copies among their called alleles."""
    # Fast paths for complete calls with 0 or 1 minor copy. These account
    # for much of the physical inventory in large sequencing cohorts.
    sampled = np.minimum(called, n)
    retained = ((minor == 1) & (u < n/reference_n)).astype(np.int64)
    complex_rows = (called > 0) & ((called < reference_n) | (minor > 1))
    for i, rng in _row_streams(np.flatnonzero(complex_rows), keys):
        c, k = int(called[i]), int(minor[i])
        take = n if c == reference_n else _draw_hypergeom(rng, c, reference_n, n)
        sampled[i] = take
        if k == 0 or take == 0:
            retained[i] = 0
        elif take == c:
            retained[i] = k
        elif k == 1:
            retained[i] = u[i] < take/c
        else:
            retained[i] = _draw_hypergeom(rng, k, 2*c, 2*take)
    return sampled, retained


def _expand(called, minor, n, reference_n, keys):
    """Retain the source and add independent binomial draws at empirical rates."""
    sampled, retained = called.copy(), minor.copy()
    for i, rng in _row_streams(np.flatnonzero(called > 0), keys):
        c, k = int(called[i]), int(minor[i])
        extra = rng.binomial(n-reference_n, c/reference_n)
        sampled[i] += extra
        if k and extra:
            retained[i] += rng.binomial(2*extra, k/(2*c))
    return sampled, retained


def sample_allele_counts(entry, indices, n, reference_n, seed, start, cache=None):
    """Return int64 (called allele number, folded MAC) for consecutive sites.

    indices selects one source frequency bin per site. start is the zero-based
    physical row within entry. Counts depend on seed, chromosome, site and the
    selected bin, independently of chunk boundaries or processing order.
    cache is the optional result of prepare_sampling for this same entry and N.

    Round reference means stochastically to whole called diploids and integer
    minor copies. Below reference N, missing calls are sampled without
    replacement among people and genotypes are exchangeable among called
    alleles. Above N, append binomial draws from empirical frequencies. Neither
    operation adds a minor copy to a site with zero reference copies.
    """
    if cache is None:
        cache = prepare_sampling(entry, n, reference_n)
    elif cache.entry is not entry or cache.n != n or cache.reference_n != reference_n:
        raise ValueError("sampling cache must match the chromosome entry and sample sizes")
    indices = np.asarray(indices)
    if indices.ndim != 1 or (indices.size and indices.dtype.kind not in "iu"):
        raise ValueError("indices must be a one-dimensional array of frequency bin indices")
    if np.any(indices < 0) or np.any(indices >= len(cache.called_people)):
        raise ValueError("frequency bin index out of range")
    if start < 0 or seed < 0:
        raise ValueError("seed and start must be nonnegative")
    if not indices.size:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    # Five fixed 64-bit words per physical row. Rejection sampling consumes a
    # variable number of variates, so it runs on a separate row-specific RNG.
    sequence = np.random.SeedSequence(int(seed), spawn_key=(813, int(entry["name"])))
    stream = np.random.PCG64(sequence).advance(5*int(start))
    words = stream.random_raw((len(indices), 5))
    u, v, w = ((words[:, :3] >> 11) * (1.0 / 2**53)).T
    c, k = cache.called_people[indices], cache.minor_count[indices]
    called = c.astype(np.int64)
    minor = k.astype(np.int64)
    # Couple rounding on a shared integer interval so that K <= C always
    # holds, even for a near-balanced bin. Both means remain unbiased.
    v = np.where(called == minor, u, v)
    called += u < (c-called)
    minor += v < (k-minor)
    if n < reference_n:
        called, minor = _downsample(called, minor, n, reference_n, w, words[:, 3:])
    elif n > reference_n:
        called, minor = _expand(called, minor, n, reference_n, words[:, 3:])
    an = 2*called
    return an, np.minimum(minor, an-minor)
