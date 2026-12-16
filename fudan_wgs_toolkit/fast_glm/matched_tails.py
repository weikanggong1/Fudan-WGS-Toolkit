"""PHRED-aware, independent-GLM STAAR 0.9.9 tails on preselected mask rows.

Inputs are in the original score units. The caller chooses the mask and does
any disruptive-missense recombination after these functions return. All
ordinary array outputs are FP64 NumPy arrays. Only eigenspectrum and covariance
products use CUDA when requested.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from threading import BoundedSemaphore

import numpy as np
from scipy.linalg import eigvalsh
from scipy.special import ndtr, stdtr

from . import fast_tails, native_evd
from ..masks import association_weights


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


# Each channel helper needs one extra full FP64 matrix. A nonblocking
# budget avoids creating a second large work queue behind the mask pool.
_SPLIT_MIN = 3800
_SPLIT_BYTES = 256 << 20


def _helper_budget():
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    default = min(9, available // 2)
    return BoundedSemaphore(int(os.environ.get("WGS_EVD_HELPERS", default)))


_slots = _helper_budget()


class EigenConvergenceError(np.linalg.LinAlgError):
    """A finite weighted matrix failed both the primary and recovery solve."""


def _convergence_failure(error):
    # A negative INFO identifies an argument or allocation error in LAPACKE.
    message = str(error).lower()
    if message.startswith("lapacke_dsyevd returned info="):
        return message.partition("=")[2].isdecimal() and int(message.partition("=")[2]) > 0
    return "failed to converge" in message or "did not converge" in message


def _retry_cpu(matrix):
    """Retry one intact FP64 lower triangle with LAPACK's alternate driver."""
    if not np.isfinite(matrix).all():
        raise ValueError("nonfinite weighted covariance")
    try:
        values = eigvalsh(matrix, lower=True, overwrite_a=True, check_finite=False, driver="evr")
    except np.linalg.LinAlgError as error:
        if not _convergence_failure(error):
            raise
        raise EigenConvergenceError("weighted spectrum did not converge on CPU retry") from error
    if values.shape != (len(matrix),):
        raise ArithmeticError("incomplete weighted spectrum on CPU retry")
    if not np.isfinite(values).all():
        raise EigenConvergenceError("nonfinite weighted spectrum on CPU retry")
    return values


def _record(audit, key, count=1):
    if audit is not None and count:
        audit[key] = audit.get(key, 0) + count


def _spectra(K, S, audit=None):
    spectra = np.empty_like(S.T, order="C")
    retried = []

    def solve(first, stop):
        # Each worker reuses its own scratch matrix across weights.
        tmp = np.empty_like(K, order="F")
        for j in range(first, stop):
            w = S[:, j]
            np.multiply(K, w[:, None], out=tmp)
            tmp *= w
            try:
                values = native_evd.symmetric_eigenvalues(tmp)
            except np.linalg.LinAlgError as error:
                if not _convergence_failure(error):
                    raise
                values = None
            if values is None or not np.isfinite(values).all():
                # DSYEVD may have destroyed its input even on failure.
                np.multiply(K, w[:, None], out=tmp)
                tmp *= w
                values = _retry_cpu(tmp)
                retried.append(j)
            spectra[j] = values

    width = S.shape[1]
    if (len(K) >= _SPLIT_MIN and width >= 4 and K.nbytes <= _SPLIT_BYTES
            and native_evd.backend().endswith("LAPACKE_dsyevd")
            and _slots.acquire(blocking=False)):
        try:
            # This worker already belongs to the mask pool. Do not submit
            # back into that pool and wait for a potentially occupied slot.
            with ThreadPoolExecutor(max_workers=1) as helper:
                other = helper.submit(solve, 0, width // 2)
                solve(width // 2, width)
                other.result()
        finally:
            _slots.release()
    else:
        solve(0, width)
    _record(audit, "cpu_evd_retry", len(retried))
    return spectra


def _cpu(K, B, S, audit=None):
    K = _numpy(K)
    if not np.isfinite(K).all():
        raise ValueError("nonfinite unscaled covariance")
    variance = np.einsum("ij,ij->j", B, K @ B)
    return _spectra(K, S, audit), variance, K.diagonal()


def _gpu_spectra(matrices, audit=None):
    """Isolate failed channels, preserving successful spectra and all zero modes."""
    import torch

    # A reduction checks every input without another full matrix allocation.
    if not torch.isfinite(torch.stack(torch.aminmax(matrices))).all().item():
        raise ValueError("nonfinite weighted covariance")
    try:
        values = torch.linalg.eigvalsh(matrices, UPLO="L").cpu().numpy()
    except torch.linalg.LinAlgError as error:
        if not _convergence_failure(error):
            raise
        values = None
    if values is None and len(matrices) > 1:
        # cuSOLVER reports only the first failed matrix. Keep all other
        # weights on the device, including the ones after the failure.
        _record(audit, "gpu_evd_split")
        return np.concatenate([_gpu_spectra(row[None], audit) for row in matrices])
    if values is None:
        values = np.full(matrices.shape[:2], np.nan)
    for j in np.flatnonzero(~np.isfinite(values).all(axis=1)):
        # Copy the exact weighted matrix. Keep the source intact even when
        # the fallback solver overwrites its Fortran-order scratch buffer.
        matrix = matrices[j].T.contiguous().cpu().numpy().T
        values[j] = _retry_cpu(matrix)
        _record(audit, "gpu_evd_fallback")
        del matrix
    return values


def _gpu(K, B, S, audit=None):
    import torch

    with torch.no_grad():
        device = K.device if getattr(K, "is_cuda", False) else torch.device("cuda")
        k = torch.as_tensor(K, device=device, dtype=torch.float64)
        b = torch.as_tensor(B, device=device, dtype=torch.float64)
        s = torch.as_tensor(S.T, device=device, dtype=torch.float64).contiguous()
        variance = (b * (k @ b)).sum(0)
        spectra = np.empty(s.shape, dtype=np.float64)
        # Bound the materialized W K W stack to 512 MiB or a single matrix.
        # cuSOLVER also needs workspace. No rank truncation.
        chunk = max(1, min(len(s), (512 << 20) // (8 * k.numel())))
        for j in range(0, len(s), chunk):
            w = s[j:j + chunk]
            tmp = k[None, :, :] * w[:, :, None]
            tmp.mul_(w[:, None, :])
            spectra[j:j + len(w)] = _gpu_spectra(tmp, audit)
            del tmp
        return spectra, variance.cpu().numpy(), k.diagonal().cpu().numpy()


def _acat_v(U, diagonal, phi, df, ultra, A, pooled):
    """Gaussian STAAR_O: a t-test per MAC>10 site plus one pooled rare burden.

    The pooled tail is the burden with B weights. Its ACAT weight is the
    arithmetic mean of the corresponding A weights over MAC<=10 sites.
    """
    if ultra.all():
        # A weighted Cauchy combination of just one pooled probability.
        return pooled
    common = ~ultra
    ssr = U[:, common]**2 / diagonal[common]
    remaining = df[:, None] * phi[:, None] - ssr
    if np.any(remaining < 0.) or not np.isfinite(remaining).all():
        raise ArithmeticError("invalid residual sum of squares in Gaussian ACAT-V")
    with np.errstate(divide="ignore"):
        z = np.sqrt((ssr / remaining) * (df[:, None] - 1.))
    p_single = 2. * stdtr(df[:, None] - 1., -z)
    weights = A[common]
    if ultra.any():
        weights = np.vstack((weights, A[ultra].mean(axis=0)))
    normalizer = weights.sum(axis=0)
    if not np.all(normalizer > 0.):
        raise ArithmeticError("nonpositive ACAT-V weights")
    weights /= normalizer
    common_score = fast_tails._score_cauchy(p_single)
    if ultra.any():
        score = common_score @ weights[:-1]
        score += fast_tails._score_cauchy(pooled) * weights[-1]
    else:
        score = common_score @ weights
    return fast_tails._sf_cauchy(score)


def _scaled_skat(q, eig, phi, mode, audit, use_gpu=False):
    # All weight channels for one trait must use identical score units.
    # Only rescale a trait if a channel would lose its entire spectrum.
    floor = eig.max(axis=1).min()
    if not np.isfinite(floor) or floor <= 0.:
        raise ArithmeticError("invalid unscaled SKAT spectrum")
    affected = np.flatnonzero(phi * floor < 1e-8)
    if len(affected):
        # Unit residual variance as long as the unscaled spectrum survives.
        # Very small PHRED weights may require larger units even when phi=1.
        target = 1. if floor >= 1e-8 else 1. / floor
        q = q.copy()
        q[affected] *= (target / phi[affected])[:, None]
        phi = phi.copy()
        phi[affected] = target
        if not np.isfinite(q).all() or not np.isfinite(phi).all():
            raise ArithmeticError("nonfinite rescaled SKAT inputs")
        if audit is not None:
            audit["scaled_traits"] = affected.tolist()
    if mode == "reference" and use_gpu:
        from .gpu_skat import skat
        return skat(q, eig, phi, audit)
    # Cap spectrum replication in the iterative root solver. Every call
    # still includes every eigenvalue of each weight channel.
    step = max(1, (64 << 20) // eig.nbytes)
    result = np.empty_like(q)
    for start in range(0, len(q), step):
        rows = slice(start, start + step)
        result[rows] = fast_tails._skat(q[rows], eig, phi[rows], mode, audit)
    return result


def continuous(U, K, phi, df, maf, n, anno, *, gpu=False, mode="reference",
               return_raw=False, audit=None):
    """Return [T,14] in fast_tails.FIELDS order for one independent GLM mask.

    U[T,M] is residuals.T @ G. K[M,M] is the unscaled projected Gram matrix.
    phi[T] is residual variance, df is residual degrees of freedom, scalar or
    [T]. maf[M] and final PHRED anno[M,A] must share the filtered variant axis.
    An empty [M,0] matrix or None uses the two unannotated Beta weights.
    return_raw=True additionally returns [T,6*(A+1)] grouped in SKAT, Burden,
    ACAT-V order. Within each method, the Beta(1,25) and Beta(1,1) groups
    contain the unannotated test followed by one test per PHRED channel.
    """
    U, phi, maf = map(_numpy, (U, phi, maf))
    if U.ndim != 2:
        raise ValueError("expected U[traits,variants]")
    t, m = U.shape
    if anno is None:
        anno = np.empty((m, 0))
    anno = _numpy(anno)
    df = np.broadcast_to(_numpy(df), (t,))
    if (not t or m < 2 or tuple(K.shape) != (m, m) or phi.shape != (t,)
            or maf.shape != (m,) or anno.ndim != 2 or anno.shape[0] != m
            or not np.isfinite(U).all() or not np.all(np.isfinite(phi) & (phi > 0))
            or not np.all((df > 1.) & (df <= n)) or not np.all((maf > 0.) & (maf < .01))
            or not np.all(anno >= 0.) or mode not in ("reference", "stable")):
        raise ValueError("invalid filtered GLM scores, covariance, frequencies, PHRED or mode")
    weights = association_weights(maf, anno)
    B, S, A = (weights[key] for key in ("B", "S", "A"))
    width = anno.shape[1] + 1
    # Original STAAR_sp passes as.integer(round(2*n*MAF)) to STAAR_O.
    ultra = np.rint((maf * 2.) * n) <= 10
    mixed = bool(ultra.any() and not ultra.all())
    full = np.column_stack((B, B * ultra[:, None])) if mixed else B
    if not np.all(np.any(full > 0., axis=0)):
        raise ArithmeticError("empty annotation weight column in full or pooled burden")
    eig, variance, diagonal = (_gpu if gpu else _cpu)(K, full, S, audit)
    if (not np.all(np.isfinite(variance) & (variance > 0.)) or not np.isfinite(eig).all()
            or not np.all(diagonal[~ultra] > 0.)):
        raise ArithmeticError("invalid projected variance or spectrum")
    skat = _scaled_skat((U * U) @ (S * S), eig, phi, mode, audit, use_gpu=gpu)
    burden = 2. * ndtr(-np.abs(U @ full) / np.sqrt(phi[:, None] * variance))
    pooled = burden[:, B.shape[1]:] if mixed else burden
    acat = _acat_v(U, diagonal, phi, df, ultra, A, pooled)
    raw = np.column_stack((skat, burden[:, :B.shape[1]], acat))
    grouped = raw.reshape(t, 6, width)
    out = np.empty((t, len(fast_tails.FIELDS)))
    out[:, :12:2] = grouped[:, :, 0]
    out[:, 1:12:2] = fast_tails.cct(grouped) if width > 1 else grouped[:, :, 0]
    out[:, 12] = fast_tails.cct(grouped[:, :, 0])
    out[:, 13] = fast_tails.cct(raw) if width > 1 else out[:, 12]
    return (out, raw) if return_raw else out


def binary_combine(P):
    """Return [T,5] in fast_tails.BINARY_FIELDS order, without new SPA calls.

    P[T,2*(A+1)] holds the raw burden probabilities, unannotated first in
    each Beta group. The native binary wrapper drops NAs and failed p=1
    values from the combinations, and returns 1 for an all-zero remainder.
    """
    P = _numpy(P)
    if (P.ndim != 2 or not P.shape[0] or P.shape[1] < 2 or P.shape[1] % 2
            or np.any((P < 0.) | (P > 1.))):
        raise ValueError("expected two equal groups of binary burden probabilities")
    if P.shape[1] == 2:
        return fast_tails.binary_combine(P)
    groups = P.reshape(len(P), 2, -1)
    out = np.empty((len(P), len(fast_tails.BINARY_FIELDS)))
    out[:, :4:2] = groups[:, :, 0]
    out[:, 1:4:2] = fast_tails.cct(groups, binary=True)
    out[:, 4] = fast_tails.cct(P, binary=True)
    return out
