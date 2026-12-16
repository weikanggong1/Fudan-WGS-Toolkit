"""Batched FP64 test of signed scores in the original STAAR SPA units.

SPDX-License-Identifier: GPL-3.0-only
The source of the reference formula and iteration rules is STAAR 0.9.9
and STAARpipeline 0.9.9. Requires torch CUDA and nvcc (Linux).
"""
import ctypes
import hashlib
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import torch

P_FILTER_CUTOFF = 0.05
TOL = 2.0**-13
MAX_ITER = 1000


@lru_cache(None)
def _compiled(device_index, legacy=False, *, matched=False, rescue=False):
    src = Path(__file__).resolve().with_suffix(".cu")
    if rescue:
        src = src.with_name("spa_rescue.cu")
    path = Path(os.getenv("WGS_SPA_CACHE", os.getenv("WGS_FAST_CACHE", Path.home()/".cache"/"fudan-wgs-fast"))).resolve()
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    arch = "sm_%d%d" % torch.cuda.get_device_capability(device_index)
    key = hashlib.sha256(src.read_bytes()).hexdigest()[:20]
    if legacy:
        key += "_legacy"
    if matched:
        key += "_matched"
    target = path / f"staar_{arch}_{key}.so"
    if not target.is_file():
        with tempfile.TemporaryDirectory(dir=path) as directory:
            tmp = Path(directory) / "kernel.so"
            subprocess.run(["nvcc", "-O3", "--shared", "--std=c++17",
                            *(["-DSTAAR_LEGACY_OVERFLOW"] if legacy else []),
                            *(["-DSTAAR_MONOTONE"] if matched else []),
                            "-arch="+arch, "-Xcompiler=-fPIC", str(src),
                            "-o", str(tmp)], check=True,
                           env={**os.environ, "TMPDIR": directory})
            os.replace(tmp, target)
    launch = ctypes.CDLL(str(target)).run_spa
    launch.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*4 + [ctypes.c_void_p]
    launch.restype = ctypes.c_int
    return launch


def _evaluate(kernel, projected, mu, score, trait):
    k, n = projected.shape
    device = projected.device
    tails = torch.empty((k, 2), device=device, dtype=torch.float64)
    err = kernel(*(x.data_ptr() for x in (projected, mu, score, trait, tails)),
                 n, mu.shape[0], k, 512, torch.cuda.current_stream(device).cuda_stream)
    if err:
        raise RuntimeError(f"SPA CUDA kernel launch error {err}")
    return tails


def _matched_tails(tails, retry):
    # A one is a solver sentinel on the initial pass. On the adaptive
    # pass, a support endpoint may legitimately have mass one.
    invalid = ~torch.isfinite(tails) | (tails < 0.) | (tails >= 1.)
    positions = torch.where(invalid.any(dim=1))[0]
    if len(positions):
        tails[positions] = torch.where(invalid[positions], retry(positions), tails[positions])
    failed = (~torch.isfinite(tails) | (tails < 0.) | (tails > 1.)).any(dim=1)
    p = tails.sum(dim=1).clamp_max_(1.)
    return p.masked_fill_(failed, 1.), failed, invalid.any(dim=1) & ~failed


def spa_selected(projected, mu, score, trait, *, kind="single", mode="stable"):
    """Return FP64 p[K] and boolean failed[K] on the caller's CUDA stream.

    Pass only candidates selected by finite normal P < 0.05. All inputs
    must be on one CUDA device. The caller supplies 0-based trait[K] and
    fitted probabilities mu[T,N]. For a single, score[K] is (y-mu)'G,
    projected[K,N] is G - X(X'WX)^-1 X'WG transposed per selected trait.
    For a burden, replace G with G times the original vector of weights.
    Do not standardize scores or weights. The upstream solver uses absolute
    cutoffs in the original units. A failed tail gives p=1 and failed=True.
    In matched mode only, return a third flag vector for successful repairs.
    """
    if mode not in ("stable", "reference", "matched"):
        raise ValueError("invalid SPA mode")
    if kind not in ("single", "burden"):
        raise ValueError("kind must be 'single' or 'burden'")
    if projected.ndim != 2 or mu.ndim != 2:
        raise ValueError("expected projected[K,N] and mu[T,N]")
    k, n = projected.shape
    t = mu.shape[0]
    device = projected.device
    if (not projected.is_cuda or any(x.device != device for x in (mu, score, trait))
            or any(x.dtype != torch.float64 for x in (projected, mu, score))
            or trait.dtype not in (torch.int32, torch.int64)):
        raise ValueError("expected CUDA float64 inputs and integer trait on one device")
    if (n != mu.shape[1] or score.shape != (k,) or trait.shape != (k,)
            or not 0 < n < 2**31 or not 0 < t < 2**31 or k >= 2**30):
        raise ValueError("incompatible score, trait or sample dimensions")
    if not k:
        empty = torch.empty_like(score, dtype=torch.bool)
        return (torch.empty_like(score), empty, empty) if mode == "matched" else (torch.empty_like(score), empty)

    with torch.cuda.device(device):
        kernel = _compiled(device.index, mode=="reference", matched=mode=="matched")
        args = (projected.contiguous(), mu.contiguous(), score.contiguous(),
                trait.long().contiguous())
        tails = _evaluate(kernel, *args)
        if mode == "matched":
            def retry(positions):
                g, prob, stat, ids = args
                return _evaluate(_compiled(device.index, rescue=True), g.index_select(0, positions),
                                 prob, stat[positions], ids[positions])
            return _matched_tails(tails, retry)
        p = (tails[:, 0] + tails[:, 1]).clamp_max_(1.)
        failed = (tails[:, 0] == 1.) | (tails[:, 1] == 1.)
        return p, failed
