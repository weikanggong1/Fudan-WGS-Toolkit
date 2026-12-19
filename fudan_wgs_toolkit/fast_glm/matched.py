"""Independent, common-axis gene tests. No single-site scan or GRM."""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from threading import Lock

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from ..masks import association_weights
from . import fast_engine as engine, matched_tails
from .fast_engine import require
from .mask_limits import scan_guarded, validate_limits


def _validate_block(block, n):
    """Validate before passing any host pointers to native code."""
    require(0 < n < 2**31 - 512 and block.n == n, "sample axis mismatch")
    size = block.m
    require(0 < size < 2**31 and block.jobs, "expected a nonempty gene block")
    for key, dtype, length in (("ptr", "<i8", size+1), ("idx", "<i4", len(block.state)),
                               ("state", "u1", len(block.idx)), ("maf", "<f8", size)):
        x = getattr(block, key)
        require(x.dtype == dtype and x.flags.c_contiguous and x.flags.aligned
                and x.shape == (length,), "invalid CSC array: " + key)
    require(block.ptr[0] == 0 and block.ptr[-1] == len(block.idx)
            and np.all(block.ptr[1:] > block.ptr[:-1]), "invalid CSC pointers")
    require(np.all((block.maf > 0.) & (block.maf < .01)), "expected rare alleles")
    names = getattr(block, "annotation_names", ())
    anno = getattr(block, "anno", None)
    require(len(set(names)) == len(names) and all(isinstance(x, str) and x for x in names)
            and ((anno is None and not len(names)) or
                 (anno is not None and anno.shape == (size, len(names)))),
            "annotation matrix and column names differ")
    pos = 0
    for j in block.jobs:
        stop = j["stop"]
        require(j["kind"] in ("coding", "noncoding", "ncrna")
                and j["start"] == pos and pos + 2 <= stop <= size
                and stop - pos == j["m"], "invalid gene interval")
        pos = stop
    require(pos == size, "incomplete gene axis")


def _phred(g, j):
    if j["kind"] == "coding" or getattr(g, "anno", None) is None:
        return None
    phred = g.anno[j["start"]:j["stop"]]
    require(np.all(phred >= 0.), "negative or missing PHRED weight")
    if np.isinf(phred).any():
        names = g.annotation_names
        allowed = np.asarray([k == "aPC.LocalDiversity(-)" for k in names])
        require(np.isfinite(phred[:, ~allowed]).all(), "infinite input PHRED weight")
    return phred


def _free_cuda():
    free, _ = torch.cuda.mem_get_info()
    return free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()


def _heavy(g, j):
    nnz = int(g.ptr[j["stop"]] - g.ptr[j["start"]])
    return nnz > 2_500_000 and nnz * j["m"] > 180_000_000


def _dosages(g, a, b):
    """Build one bounded row tile of the transposed, imputed matrix."""
    matrix = torch.zeros((b-a, g.n), dtype=torch.float64, device="cuda")
    for first in range(a, b, 512):
        end = min(b, first + 512)
        lo, hi = int(g.ptr[first]), int(g.ptr[end])
        args = tuple(torch.as_tensor(v, device="cuda") for v in
                     (g.ptr[first:end+1] - lo, g.idx[lo:hi], g.state[lo:hi], g.maf[first:end]))
        rows = torch.arange(end-first, dtype=torch.int64, device="cuda")
        view = matrix[first-a:end-a]
        rc = engine.lib().scatter(*(v.data_ptr() for v in (*args, rows, view)), len(rows),
                                  g.n, torch.cuda.current_stream().cuda_stream)
        require(not rc, "CUDA dosage reconstruction failed")
    return matrix


def _dense_gram(g, j, features, t, *, retain_cuda=False):
    a, b = j["start"], j["stop"]
    m = b - a
    error = engine.lib(False).check_columns(g.n, m, *engine.gene_pointers(g, j)[:3])
    require(not error, "invalid sparse dosage column")
    # Avoid allocating the full N x M matrix for very large masks.
    budget = min(35 << 30, int(.45 * _free_cuda()))
    if 8 * m * (g.n + 2*m) <= budget:
        dosage = _dosages(g, a, b)
        sums = dosage @ features
        cross = sums[:, t:]
        k = torch.addmm(dosage @ dosage.T, cross, cross.T, alpha=-1.)
        return (k if retain_cuda else k.cpu().numpy()), sums[:, :t].T.cpu().numpy()
    step = min(m, budget // (16 * (g.n + m)))
    require(step > 0, "insufficient CUDA memory for one dosage tile")
    gram = np.empty((m, m))
    scores = np.empty((m, t))
    for start in range(0, m, step):
        end = min(m, start + step)
        x = _dosages(g, a + start, a + end)
        sums = x @ features
        scores[start:end] = sums[:, :t].cpu().numpy()
        for first in range(0, end, step):
            last = min(end, first + step)
            y = x if first == start else _dosages(g, a + first, a + last)
            cross = sums[:, t:] if first == start else y @ features[:, t:]
            tile = torch.addmm(x @ y.T, sums[:, t:], cross.T, alpha=-1.)
            gram[start:end, first:last] = tile.cpu().numpy()
            if first != start:
                gram[first:last, start:end] = gram[start:end, first:last].T
            del y, tile
        del x
    return gram, scores.T


def _continuous(g, m, pool, cutoff, cache, progress, skip_unconverged=False):
    if "host" not in cache:
        cache["host"] = np.ascontiguousarray(np.column_stack((m.residual, m.Q)))
    f = cache["host"]
    groups = sorted(range(len(g.jobs)), key=lambda i: -g.jobs[i]["m"])
    output = np.empty((len(groups), m.t, 14))
    raw = [None] * len(groups)
    scaled, totals = [], Counter()
    failed = []
    gpu_masks = 0

    def solve(i, k, u, gpu):
        job = g.jobs[i]
        audit = {}
        anno = _phred(g, job)
        try:
            values, tests = matched_tails.continuous(
                u, k, m.phi, m.n-m.p, g.maf[job["start"]:job["stop"]], m.n,
                anno, gpu=gpu, audit=audit, return_raw=True)
        except matched_tails.EigenConvergenceError:
            if not skip_unconverged:
                raise
            audit["unconverged"] = True
            values = np.full((m.t, 14), np.nan)
            width = 1 if anno is None else 1 + anno.shape[1]
            tests = np.full((m.t, 6 * width), np.nan)
        if progress is not None:
            progress(1)
        return i, values, tests, audit

    def cpu(i):
        k, u = engine.gram_cpu(g, g.jobs[i], f, m)
        return solve(i, k, u, False)

    def collect(result):
        i, output[i], raw[i], audit = result
        if audit.pop("unconverged", False):
            failed.append(i)
        scaled.extend((i, t) for t in audit.pop("scaled_traits", ()))
        totals.update(audit)

    # CPU workers return just probabilities. Large Gram matrices are always
    # consumed before building the next one on the selected CUDA stream.
    pending, large = [], []
    for i in groups:
        if g.jobs[i]["m"] > cutoff or _heavy(g, g.jobs[i]):
            large.append(i)
        else:
            pending.append(pool.submit(cpu, i))
    dense_masks = 0
    for i in large:
        job = g.jobs[i]
        gpu = job["m"] > cutoff and 5 * job["m"]**2 * 8 + (1 << 30) < .65 * _free_cuda()
        if _heavy(g, job):
            if "device" not in cache:
                cache["device"] = torch.as_tensor(f, device="cuda")
            k, u = _dense_gram(g, job, cache["device"], m.t, retain_cuda=gpu)
            dense_masks += 1
        else:
            k, u = engine.gram_cpu(g, job, f, m)
        if gpu:
            gpu_masks += 1
            collect(solve(i, k, u, True))
        else:
            pending.append(pool.submit(solve, i, k, u, False))
        del k, u
    for future in as_completed(pending):
        collect(future.result())
    return output, raw, dict(gpu_masks=gpu_masks, gpu_gram=dense_masks, scaled_pairs=sorted(scaled),
                             unconverged=sorted(failed),
                             tail_audit=dict(totals), repaired=[], spa_failed=0)


def _burden(g, job):
    maf = g.maf[job["start"]:job["stop"]]
    w = np.ascontiguousarray(association_weights(maf, _phred(g, job))["B"])
    require(np.isfinite(w).all() and (w > 0.).any(axis=0).all(), "invalid burden weights")
    out = np.empty((g.n, w.shape[1]), dtype=np.float64)
    rc = engine.lib(False).weighted_burdens(g.n, len(w), w.shape[1],
        *engine.gene_pointers(g, job), w.ctypes.data, out.ctypes.data)
    require(not rc, "invalid sparse burden input")
    return out.T


def _panels(g, limit):
    first = width = 0
    for i, job in enumerate(g.jobs):
        count = 2 if job["kind"] == "coding" else 2 * (1 + len(getattr(g, "annotation_names", ())))
        if i > first and width + count > limit:
            yield first, i
            first, width = i, 0
        width += count
    yield first, len(g.jobs)


def _prepare_panel(g, first, stop):
    """Only sparse arrays and column weights cross the PCIe link."""
    a = g.jobs[first]["start"]
    b = g.jobs[stop-1]["stop"]
    rc = engine.lib(False).check_columns(g.n, b-a, *engine.gene_pointers(
        g, {"start": a, "stop": b})[:3])
    require(not rc, "invalid sparse burden input")
    weights, sizes = [], []
    widths = np.empty(b-a, dtype="<i4")
    starts = np.empty_like(widths)
    for job in g.jobs[first:stop]:
        lo, hi = job["start"], job["stop"]
        w = np.ascontiguousarray(association_weights(g.maf[lo:hi], _phred(g, job))["B"])
        require(np.isfinite(w).all() and (w > 0.).any(axis=0).all(), "invalid burden weight")
        starts[lo-a:hi-a] = sum(sizes)
        widths[lo-a:hi-a] = w.shape[1]
        sizes.append(w.shape[1])
        weights.append(w.ravel())
    offsets = np.cumsum(widths, dtype=np.int64)
    require(offsets[-1] < 2**31 and g.n * sum(sizes) < 2**31, "burden panel too wide")
    host = (starts, widths, (offsets-widths).astype("<i4"),
            np.concatenate(weights).astype("<f8", copy=False))
    return a, b, host, sizes


def _cuda_burden(g, panel):
    a, b, host, sizes = panel
    lo, hi = int(g.ptr[a]), int(g.ptr[b])
    count = hi-lo
    require(0 < count < 2**31, "invalid burden event count")
    starts, widths, offsets, weights, lengths, idx, state, maf = (
        torch.as_tensor(arr, device="cuda") for arr in
        (*host, np.diff(g.ptr[a:b+1]), g.idx[lo:hi], g.state[lo:hi], g.maf[a:b]))
    columns = torch.repeat_interleave(torch.arange(b-a, dtype=torch.int32, device="cuda"),
                                      lengths, output_size=count)
    keys = torch.index_select(starts, 0, columns) * g.n + idx
    keys, order = torch.sort(keys, stable=True)
    result = torch.zeros((sum(sizes), g.n), device="cuda", dtype=torch.float64)
    args = keys, order, columns, state, maf, offsets, widths, weights, result
    rc = engine.lib().burden_panel(*(v.data_ptr() for v in args), g.n, count,
                                   torch.cuda.current_stream().cuda_stream)
    require(not rc, "CUDA sparse burden construction failed")
    return result, sizes


def _binary(g, m, pool, spa_batch, gg=None, gpu_burden=True, prefetch=5, progress=None):
    if gg is None:
        gg = engine.gpu_fit(m, build_features=False)
    free = _free_cuda()
    per_row = 8*g.n
    width = max(2, min(384, (1 << 30) // per_row, free // (8 * per_row),
                       (2**31-1)//g.n))
    batch = min(spa_batch, free // (6 * per_row), (2**31-1)//g.n)
    require(batch > 0, "insufficient CUDA memory for SPA")
    groups = iter(_panels(g, width))
    pending = deque()

    def fill():
        while len(pending) < prefetch:
            bounds = next(groups, None)
            if bounds is None:
                break
            a, b = bounds
            events = int(g.ptr[g.jobs[b-1]["stop"]] - g.ptr[g.jobs[a]["start"]])
            if gpu_burden and events < 2**31 and 64*events < free//4:
                pending.append((a, b, pool.submit(_prepare_panel, g, a, b), None))
            else:
                # Bound dense host preparation, even for memory-limited devices.
                pending.append((a, b, None, [pool.submit(_burden, g, j) for j in g.jobs[a:b]]))
                break

    output = np.empty((len(g.jobs), m.t, 5))
    raw = [None] * len(g.jobs)
    repaired, selected, accelerated = [], 0, 0
    fill()
    while pending:
        first, end, prepared, workers = pending.popleft()
        if prepared is not None:
            x, sizes = _cuda_burden(g, prepared.result())
            accelerated += end-first
            del prepared
        else:
            buf = [f.result() for f in workers]
            sizes = [len(v) for v in buf]
            panel = np.empty((sum(sizes), g.n), dtype=np.float64)
            np.concatenate(buf, out=panel)
            del workers, buf
            x = torch.as_tensor(panel, device="cuda")
            del panel
        fill()
        core = torch.cat((x @ gg.y, x @ gg.wx, x.square() @ gg.W), dim=1)
        stats = engine.single_batch(x, m, gg, core, batch=batch,
                                    kind="burden", mode="matched").cpu().numpy()
        del x, core
        if np.any(stats[:, :, 6]):
            raise ArithmeticError("unresolved burden SPA after adaptive bracketing")
        require(np.isfinite(stats).all(), "nonfinite burden result")
        selected += int((stats[:, :, 5] < .05).sum())
        pos = 0
        for i, count in enumerate(sizes, first):
            rows = stats[pos:pos+count]
            repaired.extend((i, int(channel), int(trait))
                            for channel, trait in np.argwhere(rows[:, :, 7] > 0.))
            raw[i] = rows[:, :, 4].T.copy()
            output[i] = matched_tails.binary_combine(raw[i])
            pos += count
        if progress is not None:
            progress(end-first)
    return output, raw, dict(gpu_burden_masks=accelerated, spa_selected=selected, spa_recovered=len(repaired),
                             repaired=repaired, spa_failed=0, scaled_pairs=[])


class GeneScanner:
    """Reuse one fitted model and one worker pool over ordered mask chunks.

    Construct and use in one thread and CUDA stream. The caller of this
    lower-level interface sets BLAS thread limits once around all streams.
    """

    def __init__(self, model, *, threads=8, spa_batch=768, eigen_cpu_max=2048,
                 gpu_burden=True, prefetch=5, skip_unconverged=False,
                 timeout_min_variants=20000, mask_timeout_s=None):
        require(threads > 0 and 0 < spa_batch <= 8192 and eigen_cpu_max >= 0
                and 1 <= prefetch <= 8, "invalid gene scan options")
        require(model.t > 0 and model.residual.shape == (model.n, model.t)
                and model.Q.shape == (model.n, model.p)
                and model.residual.dtype == model.Q.dtype == np.float64, "invalid prefit model")
        validate_limits(timeout_min_variants, mask_timeout_s)
        self.timeout_min_variants = timeout_min_variants
        self.mask_timeout_s = mask_timeout_s
        self._isolation_lock = Lock()
        self.model = model
        self.threads = threads
        self.batch = spa_batch
        self.cutoff = eigen_cpu_max
        self.gpu_burden = gpu_burden
        self.prefetch = prefetch
        require(type(skip_unconverged) is bool, "skip_unconverged must be boolean")
        self.skip_unconverged = skip_unconverged
        self.pool = None

    def __enter__(self):
        require(self.pool is None, "scanner is already active")
        engine.lib(False)
        self.cache = {}
        self.pool = ThreadPoolExecutor(max_workers=self.threads)
        return self

    def __exit__(self, *exc):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.cache.clear()
        self.pool = None

    def _scan_raw(self, block, progress=None):
        """One ordinary range, prior to merging dependent masks."""
        m = self.model
        if m.binary:
            if "gg" not in self.cache:
                self.cache["gg"] = engine.gpu_fit(m, build_features=False)
            return _binary(block, m, self.pool, self.batch, self.cache["gg"],
                           self.gpu_burden, self.prefetch, progress)
        return _continuous(block, m, self.pool, self.cutoff, self.cache, progress,
                           self.skip_unconverged)

    @torch.inference_mode()
    def scan(self, block, *, progress=None, on_mask=None):
        """Return merged tests, raw tests and audit fields in input order."""
        start = time.perf_counter()
        require(self.pool is not None, "use GeneScanner as a context manager")
        m = self.model
        _validate_block(block, m.n)
        guarded = [] if self.mask_timeout_s is None else [
            i for i, job in enumerate(block.jobs) if job["m"] >= self.timeout_min_variants]
        if guarded:
            values, raw, stats = scan_guarded(self, block, guarded, progress, on_mask)
        else:
            values, raw, stats = self._scan_raw(block, progress)
        skipped = set(stats.get("unconverged", ())) | set(stats.get("timed_out", ()))
        if skipped:
            # A combined missense test requires the original disruptive mask.
            lost = {(j["kind"], j["gene_name"]) for j in (block.jobs[i] for i in skipped)
                    if j["category"] == "disruptive_missense"}
            for i, j in enumerate(block.jobs):
                if j["category"] == "missense" and (j["kind"], j["gene_name"]) in lost:
                    skipped.add(i)
                    values[i].fill(np.nan)
                    raw[i].fill(np.nan)
        stats["skipped_indices"] = sorted(skipped)
        merged = engine.merge_genes(block, m, values, unavailable=skipped)
        require(all(np.isnan(v).all() if i in skipped else
                    np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 for i, v in enumerate(raw)),
                "invalid component probability")
        stats["compute_s"] = time.perf_counter() - start
        return merged, raw, stats


@torch.inference_mode()
def scan_genes(block, X, Y, family, *, threads=8, model=None,
               spa_batch=768, eigen_cpu_max=2048, gpu_burden=True,
               prefetch=5, progress=None, skip_unconverged=False,
               timeout_min_variants=20000, mask_timeout_s=None, on_mask=None):
    """Scan an ordered mask block on the current device, without a single-site scan.

    Supply float64-compatible arrays X[N,P] including the intercept and Y[N,T]
    after imputation and any requested phenotype transformation. Alternatively
    pass X=Y=None and a model from fast_engine.fit on the exact same sample and
    trait axes. Return (model, merged, raw, stats), where merged[0] is ordered
    [mask,trait,test]. With skip_unconverged=True, exhausted eigensolver
    retries yield NaN rows. Pass skipped=stats["skipped_indices"] to
    fast_io.publish_genes to preserve these rows as explicit missing values.
    Set mask_timeout_s to a positive time budget to isolate each mask with at
    least timeout_min_variants columns. Expired tests follow the same missing
    value convention. on_mask(event) receives start and end notifications.
    """
    require(family in ("continuous", "binary"), "unknown outcome family")
    require(threads > 0 and 0 < spa_batch <= 8192 and eigen_cpu_max >= 0,
            "invalid thread count, SPA batch size or eigensolver threshold")
    start = time.perf_counter()
    with threadpool_limits(1):
        if model is None:
            x = np.asarray(X, dtype=np.float64)
            y = np.asarray(Y, dtype=np.float64)
            require(x.ndim == y.ndim == 2 and len(x) == len(y) > x.shape[1]+1
                    and x.shape[1] > 0 and y.shape[1] > 0 and np.all(x[:, 0] == 1.)
                    and np.isfinite(x).all() and np.isfinite(y).all(), "invalid design matrices")
            _validate_block(block, len(x))
            model = engine.fit(x, y, family)
        else:
            require(X is None and Y is None, "supply design matrices or a prefit model")
            require(model.binary == (family == "binary") and model.t > 0
                    and model.residual.shape == (model.n, model.t)
                    and model.Q.shape == (model.n, model.p)
                    and model.residual.dtype == model.Q.dtype == np.float64, "invalid prefit model")
            _validate_block(block, model.n)
        fit_s = time.perf_counter()-start
        with GeneScanner(model, threads=threads, spa_batch=spa_batch, eigen_cpu_max=eigen_cpu_max,
                         gpu_burden=gpu_burden, prefetch=prefetch,
                         skip_unconverged=skip_unconverged, timeout_min_variants=timeout_min_variants,
                         mask_timeout_s=mask_timeout_s) as worker:
            merged, raw, stats = worker.scan(block, progress=progress, on_mask=on_mask)
    stats.update(fit_s=fit_s, compute_s=time.perf_counter()-start)
    return model, merged, raw, stats
