"""Run an ordered queue of autosomes, one isolated worker at a time per GPU."""
from __future__ import annotations

from collections import deque
import os
from pathlib import Path
import subprocess
import time


def dispatch_chromosomes(command, chromosomes, devices, log_directory, *, on_event=None,
                         continue_on_error=False):
    """Append one chromosome argument to command and set CUDA_VISIBLE_DEVICES.

    Each device is a physical ordinal or GPU UUID, as accepted by CUDA. The
    caller chooses input order and defines durable completion in the worker.
    Log files are appended across attempts. By default, a nonzero worker
    exit stops new assignments and lets in-flight chromosomes finish.
    With continue_on_error=True, the remaining queue runs once on available
    devices. Both modes raise RuntimeError listing failures after draining.
    Supervisor errors and interruptions still abort the queue immediately.
    """
    command = tuple(map(os.fspath, command))
    order = tuple(chromosomes)
    devices = tuple(map(str, devices))
    if not isinstance(continue_on_error, bool):
        raise ValueError("continue_on_error must be a boolean")
    if not command or not order or any(type(c) is not int or not 1 <= c <= 22 for c in order):
        raise ValueError("supply a command and integer autosomes in [1, 22]")
    if len(set(order)) != len(order):
        raise ValueError("duplicate chromosome")
    if not devices or len(set(devices)) != len(devices) or any(
            not d or "," in d or d.strip() != d for d in devices):
        raise ValueError("supply a distinct CUDA identifier per worker")
    root = Path(log_directory)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    pending = deque(order)
    running = {}
    finished = {}

    def report(event, device, chrom, code=None):
        if on_event:
            on_event(event, device, chrom, code)

    try:
        stop_assigning = False
        while running or (pending and not stop_assigning):
            for device, (chrom, proc) in list(running.items()):
                code = proc.poll()
                if code is not None:
                    del running[device]
                    finished[chrom] = code
                    if code != 0 and not continue_on_error:
                        stop_assigning = True
                    report("finished", device, chrom, code)
            for device in devices:
                if stop_assigning or not pending:
                    break
                if device in running:
                    continue
                chrom = pending.popleft()
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
                with (root / f"chr{chrom:02d}.log").open("ab") as log:
                    proc = subprocess.Popen(
                        [*command, str(chrom)], env=env, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT,
                    )
                running[device] = chrom, proc
                report("started", device, chrom)
            if running:
                time.sleep(0.25)
    finally:
        for _, proc in running.values():
            if proc.poll() is None:
                proc.terminate()
        for _, proc in running.values():
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    errors = {c: rc for c, rc in finished.items() if rc}
    if errors:
        raise RuntimeError(f"chromosome exit codes {errors}, pending {list(pending)}")
    return finished
