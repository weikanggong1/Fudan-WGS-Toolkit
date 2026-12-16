"""Optional CUDA midpoint search for FP64 reference-mode SKAT.

The CPU normalizes the full thresholds and spectra, and evaluates the final
log sums, second derivative and normal survival function in reference order.
"""
import ctypes as ct
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from scipy.special import ndtr
import torch

from fudan_wgs_toolkit.fast_glm import fast_tails


@lru_cache(None)
def _kernel(device):
    src = Path(__file__).with_suffix(".cu").resolve()
    key = hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    arch = "sm_%d%d" % torch.cuda.get_device_capability(device)
    cache = Path(os.getenv("WGS_FAST_CACHE", Path.home()/".cache"/"fudan-wgs-fast"))
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = cache / f"skat_{arch}_{key}.so"
    if not target.is_file():
        with tempfile.TemporaryDirectory(dir=cache) as directory:
            tmp = Path(directory) / "kernel.so"
            subprocess.run(["nvcc", "-O3", "--shared", "--std=c++17", "--fmad=false",
                            "-arch="+arch, "-Xcompiler=-fPIC", str(src), "-o", str(tmp)],
                           check=True, env={**os.environ, "TMPDIR": directory})
            os.replace(tmp, target)
    fn = ct.CDLL(str(target)).run_skat
    fn.argtypes = [ct.c_void_p]*3 + [ct.c_int]*2 + [ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def _roots(a, target):
    device = torch.cuda.current_device()
    kernel = _kernel(device)
    rows, n = a.shape
    x = torch.empty(rows, device="cuda", dtype=torch.float64)
    spectrum = torch.as_tensor(a, device="cuda")
    scores = torch.as_tensor(target, device="cuda")
    rc = kernel(spectrum.data_ptr(), scores.data_ptr(), x.data_ptr(), n, rows,
                torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"SKAT CUDA kernel launch failed ({rc})")
    return x.cpu().numpy()


def _reference(q, eig, phi, audit):
    return fast_tails._skat(q, eig, phi, "reference", audit)


def _batch(q, eig, phi, audit):
    t, w = q.shape
    spec = np.multiply(phi[:, None, None], eig[None], order="C")
    spec[spec < 1e-8] = 0.
    a = spec.reshape(t*w, -1)
    scale = a.max(axis=1)
    if np.any(scale <= 0.) or not np.isfinite(scale).all():
        return _reference(q, eig, phi, audit)
    a /= scale[:, None]
    target = q.ravel() / scale
    try:
        x = _roots(a, target)
    except torch.cuda.OutOfMemoryError:
        x = None
    if x is None:
        del a, spec
        return _reference(q, eig, phi, audit)
    # The zero sentinel, central solutions and near-zero targets retain the
    # original code path. In particular, moments use unthresholded spectra.
    fallback = ((np.abs(x) <= fast_tails.CENTRAL) | (target <= 0.) |
                ~np.isfinite(x) | ~np.isfinite(target))
    x[fallback] = 0.
    tmp = a * (-2.*x)[:, None]
    tmp += 1.
    np.divide(a, tmp, out=a)
    k2 = 2.*np.einsum("ij,ij->i", a, a)
    np.log(tmp, out=tmp)
    sq = 2.*x*target + tmp.sum(axis=1)
    del tmp, a, spec
    fallback |= ~np.isfinite(sq) | (sq <= 0.) | ~np.isfinite(k2) | (k2 <= 0.)
    keep = ~fallback
    out = np.empty(t*w)
    if keep.any():
        root = np.copysign(np.sqrt(sq[keep]), x[keep])
        v = x[keep] * np.sqrt(k2[keep])
        out[keep] = ndtr(-root-np.log(v/root)/root)
        fallback[keep] = ~np.isfinite(out[keep])
    if fallback.any():
        # Fold phi into each original spectrum, independently of the cutoff.
        # A single reference call handles the ambiguous rows in input order.
        rows = np.flatnonzero(fallback)
        original = eig[rows % w] * phi[rows // w, None]
        out[rows] = _reference(q.ravel()[rows][None, :], original, np.ones(1), audit)[0]
    if audit is not None:
        count = int((~fallback).sum())
        audit["saddle"] = audit.get("saddle", 0) + count
        for name in ("near", "moment", "q_zero", "imhof"):
            audit.setdefault(name, 0)
        audit.setdefault("max_imhof_error", 0.)
        audit["gpu_skat"] = audit.get("gpu_skat", 0) + count
        audit["gpu_skat_retry"] = audit.get("gpu_skat_retry", 0) + t*w-count
    return out.reshape(t, w)


def skat(q, eig, phi, audit=None):
    """Return reference-mode SKAT P[T,W] for q[T,W], eig[W,M] and phi[T].

    Inputs must already be in the intended units, including any targeted
    low-variance rescaling. Small problems and CPU-only installs use SciPy.
    """
    q, eig, phi = (np.asarray(v, dtype=np.float64) for v in (q, eig, phi))
    if (q.ndim != 2 or eig.ndim != 2 or q.shape[1] != len(eig)
            or phi.shape != (len(q),) or not q.size or not eig.size):
        raise ValueError("inconsistent score, spectrum and variance axes")
    if (q.size * eig.shape[1] < 128 * 1024 or eig.shape[1] < 2
            or eig.shape[1] >= 2**30 or q.size >= 2**31
            or not torch.cuda.is_available() or not shutil.which("nvcc")):
        return _reference(q, eig, phi, audit)
    batch = max(1, (64 << 20) // eig.nbytes)
    out = np.empty_like(q)
    for start in range(0, len(q), batch):
        group = slice(start, start + batch)
        out[group] = _batch(q[group], eig, phi[group], audit)
    return out
