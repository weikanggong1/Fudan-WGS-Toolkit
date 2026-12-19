"""Batched single-variant score tests on the same GLM and sample axis as gene tests.

The output allele is the observed minor allele (REF iff flip, ALT on a tie).
Missing genotypes have dosage 2*MAF. The caller owns the batch directory
and publishes a completion receipt only after this function returns.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gzip
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from . import fast_engine as engine
from .fast_engine import require

FIELDS = ("Score", "Score_se", "Est", "Est_se", "pvalue", "normal_pvalue",
          "spa_failed", "spa_recovered")
_FILES = ("single.npy", "variants.csv.gz", "single.csv.gz")
_INT_MAX = 2**31 - 1


def _validate(block, model):
    """Check all buffer extents, orientations and counts before native access."""
    n, m = block.n, block.m
    require(0 < n == model.n <= _INT_MAX - 512 and 0 < m <= _INT_MAX and
            model.t > 0 and 0 < model.p < n, "invalid sample, trait or variant axis")
    require(model.residual.shape == (n, model.t) and model.Q.shape == (n, model.p)
            and model.residual.dtype == model.Q.dtype == np.float64,
            "invalid prefit model")
    for name, dtype, length in (("ptr", "<i8", m+1), ("idx", "<i4", len(block.state)),
                                ("state", "u1", len(block.idx)), ("maf", "<f8", m)):
        value = getattr(block, name)
        require(value.shape == (length,) and value.dtype == dtype
                and value.flags.c_contiguous and value.flags.aligned, "invalid CSC " + name)
    sizes = np.diff(block.ptr)
    require(block.ptr[0] == 0 and block.ptr[-1] == len(block.idx)
            and np.all((sizes > 0) & (sizes <= n)), "invalid CSC pointers")
    for name in ("mac", "missing", "row", "pos"):
        v = np.asarray(getattr(block, name))
        require(v.shape == (m,) and v.dtype.kind in "iu", "invalid variant " + name)
    require(1 <= int(block.chromosome) <= 22 and np.all(block.pos > 0)
            and np.all(block.row >= 0) and np.all(block.row[1:] > block.row[:-1]),
            "unexpected chromosome or variant ordering")
    mac = np.ascontiguousarray(block.mac, dtype=np.int64)
    missing = np.ascontiguousarray(block.missing, dtype=np.int64)
    require(np.all((missing >= 0) & (missing < n) & (mac > 0) & (mac <= n-missing)),
            "invalid minor allele or missing count")
    flip = np.asarray(block.flip)
    alt = np.asarray(block.alt_af)
    require(flip.shape == alt.shape == (m,) and np.array_equal(flip, alt > .5)
            and np.all((block.maf > 0.) & (block.maf <= .5))
            and np.allclose(block.maf, mac/(2.*(n-missing)), rtol=0., atol=1e-12)
            and np.allclose(alt, np.where(flip, 1.-block.maf, block.maf), rtol=0., atol=1e-12),
            "inconsistent ALT frequency, minor dosage orientation or MAF")
    rc = engine.lib(False).check_single(
        n, m, *(v.ctypes.data for v in (block.ptr, block.idx, block.state, mac, missing)))
    require(rc == 0, "invalid sparse genotype, sample order or allele count")
    return int(sizes.max())


def _variants(block):
    import pyarrow as pa

    ref, alt = (np.asarray(a, dtype=object) for a in block.alleles)
    m = block.m
    require(ref.shape == alt.shape == (m,) and np.all(ref != alt)
            and all(isinstance(a, str) and a and a not in (".", "0")
                    for allele in (ref, alt) for a in allele), "invalid biallelic labels")
    flip = np.asarray(block.flip, dtype=bool)
    return pa.table(dict(row=block.row, CHR=np.full(m, int(block.chromosome), dtype=np.int16),
                         POS=block.pos, REF=ref, ALT=alt, ALT_AF=block.alt_af, MAF=block.maf,
                         N=np.full(m, block.n, dtype=np.int32), MAC=block.mac,
                         missing=block.missing, flip=flip, effect_allele=np.where(flip, ref, alt)))


def _plan(model, features, longest, step, spa_batch):
    """Reserve room for sparse reductions, SPA projections and their rescue."""
    n, t, p = model.n, model.t, model.p
    width = (p+2)*t if model.binary else t+p+1
    require(features.shape == (n, width) and features.is_contiguous()
            and features.dtype == torch.float64 and (width+31)//32 <= 65535,
            "unsupported CUDA feature matrix")
    free, _ = torch.cuda.mem_get_info()
    available = free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    budget = int(.75*available) - (128 << 20) - step*(width*8*7 + 192*t + 32)
    event_bytes = 5 + (width*8+4+2047)//2048
    if model.binary:
        spa_batch = min(spa_batch, _INT_MAX//n, (budget-event_bytes*longest)//(3*n*8))
        require(spa_batch > 0, "insufficient GPU memory for one SPA projection")
        budget -= 3*n*8*spa_batch
    capacity = min(1 << 29, budget//event_bytes)
    require(capacity >= longest, "insufficient GPU memory for a sparse variant")
    return int(spa_batch), int(capacity)


def _format(values, binary, counts):
    """Replace solver failure sentinels by missing probabilities before publication."""
    require(values.dtype == np.float64 and values.shape[-1] == len(FIELDS)
            and np.isfinite(values).all() and np.all(values[:, :, 1] >= 0)
            and np.all(values[:, :, 3] > 0)
            and np.all((values[:, :, 4:6] >= 0) & (values[:, :, 4:6] <= 1))
            and np.all((values[:, :, 6:] == 0) | (values[:, :, 6:] == 1)),
            "invalid score, SE, P value or SPA flag")
    p, normal, failed, recovered = (values[:, :, j] for j in range(4, 8))
    selected = (normal < .05) & binary
    require(np.all(failed + recovered <= selected) and np.all((p == normal) | selected)
            and np.all(p[failed != 0] == 1.), "inconsistent SPA status")
    untestable = values[:, :, 1] == 0
    require(not np.any(untestable & selected), "SPA applied to a zero-variance test")
    counts["zero_variance"] += int(untestable.sum())
    values[untestable, :6] = np.nan
    p[failed != 0] = np.nan
    counts["spa_selected"] += int(selected.sum())
    counts["spa_failed"] += int(failed.sum())
    counts["spa_recovered"] += int(recovered.sum())
    counts["zero"] += int(np.count_nonzero(p == 0))
    counts["below_5e8"] += int(np.count_nonzero(p < 5e-8))


def _write_chunk(stream, axis, start, values, binary):
    import pyarrow as pa
    import pyarrow.csv as pcsv

    m, t, _ = values.shape
    base = axis.slice(start, m).take(np.repeat(np.arange(m, dtype=np.int32), t))
    data = {name: base[name] for name in base.column_names}
    data["trait_index"] = np.tile(np.arange(t, dtype=np.int32), m)
    matrix = values.reshape(m*t, len(FIELDS))
    for j, field in enumerate(FIELDS):
        arr = matrix[:, j]
        data[field] = arr.astype(bool) if j >= 6 else pa.array(arr, from_pandas=True)
    with np.errstate(divide="ignore"):
        data["pvalue_log10"] = pa.array(-np.log10(matrix[:, 4]), from_pandas=True)
    data["spa_selected"] = (matrix[:, 5] < .05) & binary
    data["zero_variance"] = np.isnan(matrix[:, 1])
    pcsv.write_csv(pa.table(data), stream, write_options=pcsv.WriteOptions(
        batch_size=32768, include_header=(start == 0)))


def _write_axis(path, table):
    import pyarrow.csv as pcsv
    with gzip.open(path, "wb", compresslevel=1) as stream:
        pcsv.write_csv(table, stream)


@torch.inference_mode()
def run_single(block, model, output, *, step=2048, spa_batch=768, threads=4):
    """Test a prefiltered minor-dosage CSC block using the current CUDA device.

    The variant metadata and each per-trait row include the effect allele.
    single.npy has shape [variant, trait, len(FIELDS)] in variant-major order,
    matching single.csv.gz. A failed SPA has a missing P, the original normal
    P, and spa_failed=1. The retry flag counts successful repairs only.
    Zero projected variance leaves all six statistics missing and sets
    zero_variance in the CSV. The two flag columns are zero in that case.
    """
    require(all(type(k) is int and k > 0 for k in (step, spa_batch, threads))
            and step <= _INT_MAX and spa_batch <= 8192, "invalid single-site batch options")
    output = Path(output)
    require(output.is_dir(), "single-site output directory is missing")
    longest = _validate(block, model)
    axis = _variants(block)
    gg = engine.gpu_fit(model)
    step = min(step, block.m, max(1, (1 << 18)//model.t))
    batch, capacity = _plan(model, gg.feat, longest, step, spa_batch)
    counts = dict(tests=int(block.m)*int(model.t), spa_selected=0, spa_failed=0,
                  spa_recovered=0, zero_variance=0, zero=0, below_5e8=0, fields=list(FIELDS),
                  dosage="minor allele", spa_batch=batch)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        root = Path(tmp)
        with (root/"single.npy").open("wb") as npy, \
                gzip.open(root/"single.csv.gz", "wb", compresslevel=1) as stream, \
                ThreadPoolExecutor(max_workers=min(threads, 2)) as pool:
            np.lib.format.write_array_header_2_0(npy, dict(
                descr="<f8", fortran_order=False, shape=(int(block.m), int(model.t), len(FIELDS))))
            axis_file = pool.submit(_write_axis, root/"variants.csv.gz", axis)
            pending = None
            a = 0
            while a < block.m:
                b = min(a + step, block.m)
                if block.ptr[b] - block.ptr[a] > capacity:
                    b = int(np.searchsorted(block.ptr, block.ptr[a]+capacity, side="right"))-1
                require(a < b, "empty single-variant batch")
                raw, packed = engine.sparse_stats(block, a, b, gg)
                values = engine.single_batch(packed, model, gg, raw, batch=batch).cpu().numpy()
                del raw, packed
                _format(values, model.binary, counts)
                npy.write(np.ascontiguousarray(values, dtype="<f8").data)
                if pending is not None:
                    pending.result()
                pending = pool.submit(_write_chunk, stream, axis, a, values, model.binary)
                a = b
            pending.result()
            axis_file.result()
        for name in _FILES:
            os.replace(root/name, output/name)
    counts["valid_tests"] = counts["tests"] - counts["spa_failed"] - counts["zero_variance"]
    return counts
