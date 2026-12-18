"""Isolate large masks without modifying the original merge or checkpoint axes."""
from __future__ import annotations

import math
from types import SimpleNamespace
import time

import numpy as np
import torch

from .fast_engine import require


def validate_limits(min_variants, seconds):
    require(type(min_variants) is int and min_variants >= 2, "expected a mask size of at least two")
    require(seconds is None or (type(seconds) in (float, int) and math.isfinite(seconds)
                                and seconds > 0), "expected a positive finite mask timeout")


def mask_view(block, first, stop):
    """Borrow the columns of a nonempty, contiguous range of masks."""
    jobs = block.jobs
    a, b = jobs[first]["start"], jobs[stop - 1]["stop"]
    left, right = int(block.ptr[a]), int(block.ptr[b])
    anno = getattr(block, "anno", None)
    return SimpleNamespace(
        n=block.n, m=b-a, chromosome=getattr(block, "chromosome", None),
        jobs=[dict(j, start=j["start"]-a, stop=j["stop"]-a) for j in jobs[first:stop]],
        ptr=block.ptr[a:b+1]-left, idx=block.idx[left:right], state=block.state[left:right],
        maf=block.maf[a:b], annotation_names=getattr(block, "annotation_names", ()),
        anno=anno[a:b] if anno is not None else None,
    )


def _add_stats(total, stats, first):
    for name, value in stats.items():
        if name in ("scaled_pairs", "repaired"):
            total[name].extend((i+first, *rest) for i, *rest in value)
        elif name == "unconverged":
            total[name].extend(i+first for i in value)
        elif name == "tail_audit":
            audit = total.setdefault(name, {})
            for key, count in value.items():
                if key.startswith("max_"):
                    audit[key] = max(audit.get(key, count), count)
                else:
                    audit[key] = audit.get(key, 0) + count
        else:
            total[name] = total.get(name, 0) + value


def scan_guarded(scanner, block, indices, progress, on_mask):
    """Reassemble raw results before any cross-mask combination is evaluated."""
    from .mask_worker import run_isolated

    m = scanner.model
    length = len(block.jobs)
    values = np.full((length, m.t, 5 if m.binary else 14), np.nan)
    raw = [None] * length
    total = dict(unconverged=[], repaired=[], scaled_pairs=[], timed_out=[],
                 guarded_masks=[], spa_failed=0)
    options = dict(threads=scanner.threads, eigen_cpu_max=scanner.cutoff,
                   spa_batch=scanner.batch, prefetch=scanner.prefetch,
                   gpu_burden=scanner.gpu_burden, skip_unconverged=scanner.skip_unconverged)

    def insert(first, stop, result):
        v, tests, stats = result
        require(v.shape == values[first:stop].shape and len(tests) == stop-first,
                "unexpected result dimensions from mask scan")
        values[first:stop] = v
        raw[first:stop] = tests
        _add_stats(total, stats, first)

    first = 0
    for i in indices:
        if first < i:
            insert(first, i, scanner._scan_raw(mask_view(block, first, i), progress))
        part = mask_view(block, i, i+1)
        event = dict(index=i, variants=int(part.m), timeout_s=scanner.mask_timeout_s)
        # Both streams may reach the same large set. Avoid simultaneous large
        # GPU allocations and never count time waiting for the other lane.
        with scanner._isolation_lock:
            device = torch.cuda.current_device() if torch.cuda.is_available() else None
            if device is not None:
                torch.cuda.empty_cache()
            if on_mask is not None:
                on_mask(dict(event, status="started"))
            start = time.monotonic()
            result = run_isolated(part, m, options, scanner.mask_timeout_s, device)
            elapsed = time.monotonic() - start
        if result is None:
            total["timed_out"].append(i)
            width = 1 if part.jobs[0]["kind"] == "coding" else 1+len(part.annotation_names)
            raw[i] = np.full((m.t, (2 if m.binary else 6)*width), np.nan)
            status = "timeout"
        else:
            insert(i, i+1, result)
            status = "unconverged" if result[2].get("unconverged") else "completed"
        event.update(status=status, elapsed_s=elapsed)
        total["guarded_masks"].append(event)
        if on_mask is not None:
            on_mask(event.copy())
        if progress is not None:
            progress(1)
        first = i+1
    if first < length:
        insert(first, length, scanner._scan_raw(mask_view(block, first, length), progress))
    return values, raw, total
