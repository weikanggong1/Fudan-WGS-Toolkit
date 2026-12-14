"""Numerical annotation scores from anonymous, aggregate SNV summaries.

A channel is always a function of its physical row, chromosome and seed.
The 11 scores are simulated weights, not calls from an annotation database.
"""
from __future__ import annotations

import hashlib
import math
from operator import index

import numpy as np
from scipy.special import ndtr, ndtri


FORMAT = "synthetic-wgs-annotations-v1"
_CHANNELS = 11


def _array(value, name):
    try:
        result = np.asarray(value)
        if result.dtype.kind not in "iuf" or not np.isfinite(result).all():
            raise ValueError
        result = result.astype(np.float64, copy=False)
        if not np.isfinite(result).all():
            raise ValueError
        return result
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must contain finite numbers") from exc


def _parameters(calibration):
    if not isinstance(calibration, dict) or calibration.get("format") != FORMAT:
        raise ValueError(f"annotations must use {FORMAT}")
    levels = _array(calibration.get("probabilities"), "probabilities")
    if (levels.ndim != 1 or not 2 <= levels.size <= 4096 or levels[0] < 0 or levels[-1] > 1
            or np.any(np.diff(levels) <= 0)):
        raise ValueError("probabilities must be strictly increasing in [0,1]")
    quantiles = _array(calibration.get("score_quantiles"), "score_quantiles")
    if (quantiles.shape != (_CHANNELS, len(levels)) or np.any(quantiles < 0)
            or np.any(np.diff(quantiles, axis=1) < 0)):
        raise ValueError("expected 11 nonnegative, nondecreasing PHRED curves")
    # The scorer forms 1 - pow(10, -score/10) in float64 before taking log10.
    if math.pow(10., -float(quantiles[1, 0])/10.) == 1.:
        raise ValueError("LocalDiversity scores must have a finite complementary PHRED")
    corr = _array(calibration.get("normal_correlation"), "normal_correlation")
    if (corr.shape != (_CHANNELS, _CHANNELS) or not np.allclose(corr, corr.T, atol=1e-10, rtol=0)
            or not np.allclose(corr.diagonal(), 1, atol=1e-10, rtol=0)):
        raise ValueError("normal_correlation must be symmetric with unit diagonal")
    try:
        factor = np.linalg.cholesky(corr)
    except np.linalg.LinAlgError as exc:
        raise ValueError("normal_correlation must be positive definite") from exc
    return levels, quantiles, corr, factor


def normalize_annotations(calibration):
    """Validate aggregate curves and Gaussian correlations, dropping unrelated fields."""
    if calibration is None:
        return None
    levels, quantiles, corr, _ = _parameters(calibration)
    return dict(format=FORMAT, probabilities=levels.tolist(), score_quantiles=quantiles.tolist(),
                normal_correlation=corr.tolist())


def _uniform(rows, stream, seed, chromosome):
    # Key the stream independently of the physical counter. Row offsets can
    # no longer undo a channel or chromosome change. SplitMix64 finalization.
    key = hashlib.blake2b(f"{seed:x}/{chromosome}/{stream}".encode("ascii"),
                          digest_size=8, person=b"WGS-annotation").digest()
    x = rows ^ np.uint64(int.from_bytes(key, "little"))
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    x ^= x >> np.uint64(31)
    # Use open-interval values to avoid infinite inverse normal scores.
    return ((x >> np.uint64(12)).astype(np.float64) + .5) * (2.0 ** -52)


def annotation_values(rows, channel, seed, chromosome, calibration=None):
    """Generate one deterministic score column for an arbitrary subset of variant rows.

    With calibration, SNVs have complete score vectors drawn from a Gaussian
    copula and marginal quantile curves. The variant association mode does not
    use numerical weights. Non-SNVs receive the same finite placeholders to
    keep the raw score matrix safe for complete-data weight readers. Their
    missingness is not simulated. Without calibration all rows retain the
    original artificial score range.
    """
    if isinstance(channel, (bool, np.bool_)) or isinstance(seed, (bool, np.bool_)):
        raise ValueError("invalid annotation channel or seed")
    try:
        channel, seed = index(channel), index(seed)
    except TypeError as exc:
        raise ValueError("annotation channel and seed must be integers") from exc
    if not 0 <= channel < _CHANNELS or seed < 0:
        raise ValueError("annotation channel must be 0..10 and seed must be nonnegative")
    rows = np.asarray(rows)
    if rows.ndim != 1 or (rows.size and (rows.dtype.kind not in "iu" or np.any(rows < 0))):
        raise ValueError("annotation rows must be a nonnegative integer vector")
    rows = rows.astype(np.uint64, copy=False)
    if calibration is None:
        u = _uniform(rows, channel, seed, chromosome)
        return .5 + np.floor(u * 34500.) / 1000.
    levels, curves, _, factor = _parameters(calibration)
    # A fixed accumulation order keeps results independent of chunking, BLAS,
    # thread counts, and whether the other channels were requested.
    z = np.zeros(len(rows), dtype=np.float64)
    for k, loading in enumerate(factor[channel, :channel+1]):
        if loading:
            z += loading * ndtri(_uniform(rows, k, seed, chromosome))
    scores = np.interp(ndtr(z), levels, curves[channel])
    if not np.isfinite(scores).all():
        raise ValueError("score quantile interpolation overflowed")
    return scores
