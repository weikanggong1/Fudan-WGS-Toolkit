"""Process isolation for one unusually large gene mask (Linux)."""
from __future__ import annotations

import json
import math
import mmap
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace


def _scratch():
    # Descriptors are private and unnamed. No sample data or model paths on argv.
    if hasattr(os, "memfd_create"):
        try:
            return os.fdopen(os.memfd_create("mask"), "w+b")
        except OSError:
            pass
    return tempfile.TemporaryFile(mode="w+b")


def _save_input(file, block, model, options):
    import numpy as np

    def pack(value):
        a = np.ascontiguousarray(value)
        if a.dtype.kind not in "fiub":
            raise TypeError("only numeric mask and model arrays are supported")
        offset = (file.tell() + 63) // 64 * 64
        file.seek(offset)
        if a.size:
            file.write(memoryview(a).cast("B"))
        return offset, a.shape, a.dtype.str

    # In particular never serialize the underlying chromosome, a full model
    # cache, phenotype labels, or the Python objects referenced by either.
    cols = ["Q", "residual", "phi"]
    if model.binary:
        cols.extend(("weights", "cov", "mu"))
    data = {name: pack(getattr(model, name)) for name in cols}
    sparse = {name: pack(getattr(block, name)) for name in ("ptr", "idx", "state", "maf")}
    if getattr(block, "anno", None) is not None:
        sparse["anno"] = pack(block.anno)
    offset = file.tell()
    header = dict(n=int(model.n), p=int(model.p), t=int(model.t), binary=bool(model.binary),
                  m=int(block.m), kind=block.jobs[0]["kind"],
                  channels=len(getattr(block, "annotation_names", ())),
                  data=data, sparse=sparse, options=options)
    file.write(json.dumps(header, allow_nan=False, default=lambda x: x.item()).encode())
    file.flush()
    return offset


def _unpack(buf, offset):
    import numpy as np

    def arrays(fields):
        return {k: np.ndarray(shape, dtype=dtype, buffer=buf, offset=start)
                for k, (start, shape, dtype) in fields.items()}

    h = json.loads(buf[offset:])
    model = SimpleNamespace(n=h["n"], p=h["p"], t=h["t"], binary=h["binary"],
                            **arrays(h["data"]))
    job = dict(m=h["m"], kind=h["kind"], start=0, stop=h["m"])
    block = SimpleNamespace(n=h["n"], m=h["m"], jobs=[job],
                            annotation_names=tuple(map(str, range(h["channels"]))),
                            **arrays(h["sparse"]))
    return block, model, h["options"]


def _execute(command, env, pass_fds, seconds):
    """Never wait on a pipe from a hung native solver or a descendant."""
    if seconds <= 0:
        return False
    deadline = time.monotonic() + seconds
    child = subprocess.Popen(command, env=env, pass_fds=pass_fds,
                             stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        code = child.wait(timeout=max(0., deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        return False
    finally:
        if child.returncode is None:
            # The isolated process owns its session. This also terminates any
            # compiler children, but never signals the chromosome worker.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait(timeout=10)
    if code:
        raise RuntimeError(f"isolated mask worker exited with status {code}")
    return True


def _environment(device):
    env = dict(os.environ)
    visible = env.get("CUDA_VISIBLE_DEVICES")
    if device is None:
        target = ""
    else:
        if type(device) is not int or device < 0:
            raise ValueError("expected a nonnegative visible CUDA index or None")
        choices = visible.split(",") if visible is not None else None
        if choices is not None and (device >= len(choices) or not choices[device].strip()):
            raise ValueError("CUDA device outside the visible set")
        target = str(device) if choices is None else choices[device].strip()
    env.update(CUDA_VISIBLE_DEVICES=target, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1")
    return env


def run_isolated(block, model, options, timeout_s, device):
    """Return raw single-mask outputs, or None exclusively on timeout.

    The budget includes staging, interpreter startup, computation, CUDA
    synchronization and child exit. Native code runs in a fresh interpreter.
    """
    import numpy as np

    if not sys.platform.startswith("linux"):
        raise RuntimeError("isolated mask timeouts require Linux")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("invalid mask timeout")
    if (len(block.jobs) != 1 or block.jobs[0]["start"] != 0
            or block.jobs[0]["stop"] != block.m or block.jobs[0]["m"] != block.m
            or block.n != model.n):
        raise ValueError("expected one rebased mask")
    deadline = time.monotonic() + timeout_s
    env = _environment(device)
    with _scratch() as source, _scratch() as result:
        offset = _save_input(source, block, model, options)
        fds = (source.fileno(), result.fileno())
        command = [sys.executable, "-B", str(Path(__file__).resolve()),
                   str(os.getpid()), str(offset), *map(str, fds)]
        if not _execute(command, env, fds, deadline - time.monotonic()):
            return None
        result.seek(0)
        values = np.load(result, allow_pickle=False)
        raw = np.load(result, allow_pickle=False)
        stats = json.loads(result.read())
    for key in ("scaled_pairs", "repaired"):
        if key in stats:
            stats[key] = [tuple(row) for row in stats[key]]
    return values, [raw], stats


def _child(parent, offset, source, result):
    import ctypes

    # Do this before importing the numerical runtime. Check for a parent that
    # already exited in the short window between exec and prctl.
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0):
        raise OSError(ctypes.get_errno(), "cannot configure mask worker parent-death signal")
    if os.getppid() != parent:
        raise SystemExit(1)
    for fd in (source, result):
        os.set_inheritable(fd, False)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    from fudan_wgs_toolkit.fast_glm.matched import GeneScanner, _validate_block

    torch.set_num_threads(1)
    buf = mmap.mmap(source, 0, access=mmap.ACCESS_COPY)
    block, model, options = _unpack(buf, offset)
    _validate_block(block, model.n)
    with torch.inference_mode(), threadpool_limits(1):
        with GeneScanner(model, **options) as scanner:
            values, raw, stats = scanner._scan_raw(block, progress=None)
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
    with os.fdopen(result, "wb") as out:
        np.save(out, values, allow_pickle=False)
        np.save(out, raw[0], allow_pickle=False)
        out.write(json.dumps(stats, allow_nan=False, default=lambda x: x.item()).encode())


if __name__ == "__main__":
    _child(*map(int, sys.argv[1:]))
