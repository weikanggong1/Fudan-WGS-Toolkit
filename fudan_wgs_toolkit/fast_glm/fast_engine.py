"""Batched independent GLM fits, sparse score tests and gene-mask assembly."""

from __future__ import annotations
import ctypes as ct
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, tempfile, subprocess, os, math
from types import SimpleNamespace
import numpy as np
import scipy.linalg as la
from scipy.special import expit
import torch

from .fast_spa import spa_selected
from . import fast_tails as tails


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fit(x, y, family):
    """Fit one GLM per column of aligned, preprocessed outcomes."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    require(
        x.ndim == y.ndim == 2
        and len(x) == len(y)
        and len(x) > x.shape[1] > 0
        and y.shape[1] > 0
        and np.isfinite(x).all()
        and np.isfinite(y).all()
        and np.all(x[:, 0] == 1.0),
        "expected finite aligned X and Y with an intercept",
    )
    n, p = x.shape
    t = y.shape[1]
    q, r = la.qr(x, mode="economic", check_finite=False)
    require(np.linalg.matrix_rank(r) == p, "covariates must be full rank")
    q = np.ascontiguousarray(q)
    binary = family == "binary"
    if binary:
        require(
            ((y == 0) | (y == 1)).all() and np.all(y.min(0) < y.max(0)),
            "need two binary values per trait",
        )

        def glm(j):
            # stats::glm binomial initialization and final working weights.
            z = y[:, j].copy()
            mu = (z + 0.5) / 2
            eta = np.log(mu / (1 - mu))
            dev = -2 * np.log(np.where(z == 1, mu, 1 - mu)).sum()
            for it in range(1, 101):
                w = mu * (1 - mu)
                if not np.all(w > 0):
                    raise RuntimeError("separated binary GLM")
                wx = q * w[:, None]
                cov = la.inv(q.T @ wx, check_finite=False)
                b = cov @ (q.T @ (w * eta + z - mu))
                eta = q @ b
                mu = expit(eta)
                new = -2 * np.log(np.where(z == 1, mu, 1 - mu)).sum()
                if abs(new - dev) / (0.1 + abs(new)) < 1.0e-8:
                    return mu, w, cov, dev, new, it
                dev = new
            raise RuntimeError("IRLS failed to converge")

        with ThreadPoolExecutor(max_workers=min(t, 8)) as pool:
            fitted = list(pool.map(glm, range(t)))
        mu = np.column_stack([a[0] for a in fitted])
        weights = np.column_stack([a[1] for a in fitted])
        cov = np.asarray([a[2] for a in fitted])
        residual = y - mu
        phi = np.ones(t)
        audit = [
            dict(iterations=v[5], deviance=float(v[4]), cases=int(y[:, j].sum()))
            for j, v in enumerate(fitted)
        ]
    else:
        require(family == "continuous", "invalid family")
        mu = q @ (q.T @ y)
        residual = y - mu
        phi = (residual**2).sum(0) / (n - p)
        require(np.all(phi > 0), "zero residual variance")
        weights = cov = None
        audit = [dict(dispersion=float(v), df=n - p) for v in phi]
    return SimpleNamespace(
        n=n,
        p=p,
        t=t,
        Q=q,
        residual=residual,
        phi=phi,
        mu=mu,
        weights=weights,
        cov=cov,
        binary=binary,
        audit=audit,
    )


@lru_cache(None)
def lib(gpu=True):
    src = Path(__file__).resolve().with_name("fast_sparse.cu" if gpu else "fast_cov.cpp")
    arch = "sm_%d%d" % torch.cuda.get_device_capability() if gpu else "cpu"
    cache = Path(os.getenv("WGS_FAST_CACHE", str(Path.home() / ".cache" / "fudan-wgs-fast")))
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = cache / (src.stem + "_" + arch + "_" + sha(src)[:18] + ".so")
    if not path.is_file():
        with tempfile.TemporaryDirectory(dir=cache) as d:
            tmp = Path(d) / "out.so"
            cmd = (
                ["nvcc", "-arch=" + arch, "-Xcompiler=-fPIC"]
                if gpu
                else ["g++", "-march=native", "-fopenmp-simd", "-fPIC"]
            )
            subprocess.run(
                cmd + ["-std=c++17", "-O3", "-shared", str(src), "-o", str(tmp)],
                check=True,
                env={**os.environ, "TMPDIR": d},
            )
            os.replace(tmp, path)
    h = ct.CDLL(str(path))
    P = ct.c_void_p
    I = ct.c_int
    if gpu:
        h.accum.argtypes = [P] * 9 + [I] * 6 + [P]
        h.scatter.argtypes = [P] * 6 + [I] * 2 + [P]
        h.burden_panel.argtypes = [P] * 9 + [I] * 2 + [P]
    else:
        h.cross_gram.argtypes = [I, I] + [P] * 4 + [I] + [P] * 3
        h.weighted_burdens.argtypes = [I] * 3 + [P] * 6
        h.check_columns.argtypes = [I, I] + [P] * 3
        h.check_single.argtypes = [I, I] + [P] * 5
    return h


def gpu_fit(m, *, build_features=True):
    """Prepare one model for sparse single sites or dense gene burdens.

    Fill the single-site feature matrix in place. Keeping a separate weighted
    design would cost another 8*N*T*P bytes for a binary batch.
    """
    q = torch.as_tensor(m.Q, device="cuda")
    y = torch.as_tensor(m.residual, device="cuda")
    if m.binary:
        W = torch.as_tensor(m.weights, device="cuda")
        cov = torch.as_tensor(m.cov, device="cuda")
        mu = torch.as_tensor(m.mu.T.copy(), device="cuda")
    else:
        W = torch.ones((m.n, 1), dtype=q.dtype, device="cuda")
        mu = cov = None

    feat = None
    if build_features:
        width = m.t + (m.p + 1) * W.shape[1]
        feat = torch.empty((m.n, width), dtype=q.dtype, device="cuda")
        residual, wx, weight = feat.split([m.t, m.p * W.shape[1], W.shape[1]], dim=1)
        residual.copy_(y)
        weight.copy_(W)
        y, W = residual, weight
        if m.binary:
            torch.mul(W.unsqueeze(2), q.unsqueeze(1), out=wx.view(m.n, m.t, m.p))
        else:
            wx.copy_(q)
    else:
        wx = (W.unsqueeze(2) * q.unsqueeze(1)).reshape(m.n, -1) if m.binary else q

    return SimpleNamespace(
        feat=feat,
        cov=cov,
        mu=mu,
        qt=q.T.contiguous(),
        phi=torch.as_tensor(m.phi, device="cuda"),
        wx=wx,
        W=W,
        y=y,
    )


def sparse_stats(block, a, b, gg, unit=2048):
    # Segment long columns for load balance. The last pass adds partials in order.
    lo, hi = map(int, block.ptr[[a, b]])
    p = block.ptr[a : b + 1] - lo
    parts = ((np.diff(p) + unit - 1) // unit).astype("i4")
    require(int(parts.sum()) < 2**31 and len(parts) == b - a, "sparse segment bound exceeded")
    starts = np.empty(b - a + 1, dtype="i4")
    starts[0] = 0
    np.cumsum(parts, out=starts[1:])
    task = np.repeat(np.arange(b - a, dtype=np.int32), parts)
    ptr, idx, state, maf, keys, offsets = (
        torch.tensor(x, device="cuda")
        for x in (p, block.idx[lo:hi], block.state[lo:hi], block.maf[a:b], task, starts)
    )
    width = gg.feat.shape[1]
    m = b - a
    work = torch.empty((len(task), width), device="cuda", dtype=torch.float64)
    out = torch.empty((m, width), device="cuda", dtype=torch.float64)
    args = ptr, idx, state, maf
    code = lib().accum(
        *(x.data_ptr() for x in (*args, gg.feat, keys, offsets, work, out)),
        width,
        width - gg.W.shape[1],
        gg.feat.shape[0],
        unit,
        len(task),
        m,
        torch.cuda.current_stream().cuda_stream,
    )
    require(code == 0, f"CUDA sparse cross launch failed ({code})")
    return out, args


def single_batch(g, m, gg, raw, batch=2048, kind="single", mode="matched"):
    require(
        mode == "matched" and batch > 0 and kind in ("single", "burden"),
        "invalid SPA configuration",
    )
    t = m.t
    S = raw[:, :t]
    if m.binary:
        u = raw[:, t:-t].reshape(-1, t, m.p).transpose(0, 1)
        proj = torch.bmm(u, gg.cov)
        V = raw[:, -t:] - (u * proj).sum(2).T
    else:
        cross = raw[:, t:-1]
        V = (raw[:, -1:] - (cross**2).sum(1, keepdim=True)) / gg.phi[None, :]
        S = S / gg.phi[None, :]
    if kind == "single":
        # A polymorphic call set can still have a constant dosage, or lie
        # entirely in the design span. Avoid testing cancellation noise.
        scale = raw[:, -t:] if m.binary else raw[:, -1:] / gg.phi[None, :]
        tolerance = 32 * (m.p + 1) * torch.finfo(V.dtype).eps * scale
        undefined = torch.isfinite(S) & torch.isfinite(V) & (V.abs() <= tolerance)
        V = V.masked_fill(undefined, 1.0)
        S = S.masked_fill(undefined, 0.0)
    se = torch.sqrt(V)
    norm = torch.special.erfc(torch.abs(S / se) * math.sqrt(0.5))
    out = norm.clone()
    failed = torch.zeros_like(out, dtype=torch.bool)
    repaired = torch.zeros_like(failed)
    if m.binary:
        variants, traits = torch.where(norm < 0.05)
        for k in range(0, len(variants), batch):
            rows = variants[k : k + batch].contiguous()
            cols = traits[k : k + batch].contiguous()
            # The R SPA test uses the residualized dosages and original score units.
            projected = torch.mm(-proj[cols, rows], gg.qt)
            if kind == "single":
                status = lib().scatter(
                    *(x.data_ptr() for x in (*g, rows, projected)),
                    len(rows),
                    m.n,
                    torch.cuda.current_stream().cuda_stream,
                )
                require(status == 0, "sparse scatter launch failed")
            else:
                projected.add_(g.index_select(0, rows))
            sp, err, restored = spa_selected(projected, gg.mu, S[rows, cols].contiguous(), cols)
            repaired[rows, cols] = restored
            del projected
            out[rows, cols] = sp
            failed[rows, cols] = err
    fields = (S, se, S / V, se.reciprocal(), out, norm, failed.to(S.dtype), repaired.to(S.dtype))
    values = torch.stack(fields, dim=-1)
    if kind == "single":
        # A zero score SE is an internal marker for an untestable dosage.
        values[:, :, 1].masked_fill_(undefined, 0.0)
    return values


def gene_pointers(block, job):
    a, b = job["start"], job["stop"]
    lo, hi = int(block.ptr[a]), int(block.ptr[b])
    return tuple(
        t.ctypes.data
        for t in (block.ptr[a : b + 1], block.idx[lo:hi], block.state[lo:hi], block.maf[a:b])
    )


def gene_gram(block, job, F):
    a, b = job["start"], job["stop"]
    m = b - a
    d = F.shape[1]
    k = np.empty((m, m), dtype=np.float64)
    sums = np.empty((m, d), dtype=np.float64)
    rc = lib(False).cross_gram(
        F.shape[0], m, *gene_pointers(block, job), d, F.ctypes.data, k.ctypes.data, sums.ctypes.data
    )
    require(rc == 0, f"invalid CSC or insufficient memory, Gram code {rc}")
    return k, sums


def gram_cpu(block, job, F, m):
    k, s = gene_gram(block, job, F)
    h = s[:, m.t :]
    k -= h @ h.T
    return k, s[:, : m.t].T


def merge_genes(block, m, arr, *, unavailable=()):
    ns = 2 if m.binary else 6
    cols = tails.BINARY_FIELDS if m.binary else tails.FIELDS
    names = list(cols)
    pairs = {(j["kind"], j["gene_name"], j["category"]): i for i, j in enumerate(block.jobs)}
    require(len(pairs) == len(block.jobs), "repeated mask identity")
    out = arr.copy()
    extra = {}
    paired = 0
    for i, j in enumerate(block.jobs):
        if j["category"] != "missense" or i in unavailable:
            continue
        q = pairs.get((j["kind"], j["gene_name"], "disruptive_missense"))
        fun = tails.binary_missense if m.binary else tails.missense
        out[i] = fun(arr[i], None if q is None else arr[q])
        extra[i] = np.ones((m.t, ns)) if q is None else arr[q, :, : 2 * ns : 2]
        paired += int(q is not None)
    valid = out
    if unavailable:
        keep = np.ones(len(out), dtype=bool)
        keep[list(unavailable)] = False
        require(np.isnan(out[~keep]).all(), "skipped tests must be missing")
        valid = out[keep]
    require(
        not valid.size or (np.isfinite(valid).all() and valid.min() >= 0 and valid.max() <= 1),
        "invalid gene P",
    )
    return out, names, extra, paired
