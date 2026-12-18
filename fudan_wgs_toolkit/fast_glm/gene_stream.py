"""Bounded, two-stream scheduling and complete-gene result checkpoints."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Lock

import torch
from threadpoolctl import threadpool_limits

from .fast_engine import require
from .matched import GeneScanner
from .mask_limits import mask_view, validate_limits


def gene_chunks(block, target=256):
    """Yield zero-copy views of contiguous masks, keeping each gene intact.

    The target is a soft limit. A gene with nonadjacent categories also
    keeps all intervening masks in the same chunk. The input owns the arrays.
    """
    require(type(target) is int and target > 0, "expected a positive mask limit")
    jobs = block.jobs
    require(bool(jobs), "empty gene block")
    keys = [(j["kind"], j["gene_name"]) for j in jobs]
    last = {key: i for i, key in enumerate(keys)}
    first = stop = 0
    while first < len(jobs):
        bound = min(first + target, len(jobs))
        while stop < bound:
            bound = max(bound, last[keys[stop]] + 1)
            stop += 1
        yield mask_view(block, first, stop)
        first = stop


class GenePipeline:
    """Run one serial lane per outcome family plus bounded async publication.

    Enter once per device. Call submit only from the producer thread.
    For each family supply a sequence of (load_model, iterable_of_chunks).
    Each chunk is (token, block). The token is passed unchanged to the writer
    and progress callback. Commit only after the context exits successfully.
    """

    def __init__(self, *, device=0, continuous_threads=8, binary_threads=3,
                 eigen_cpu_max=2048, spa_batch=768, gpu_burden=True, prefetch=5,
                 skip_unconverged=False, timeout_min_variants=20000, mask_timeout_s=None):
        validate_limits(timeout_min_variants, mask_timeout_s)
        self._isolation_lock = Lock()
        self.device = device
        self.options = dict(eigen_cpu_max=eigen_cpu_max, spa_batch=spa_batch,
                            gpu_burden=gpu_burden, prefetch=prefetch,
                            skip_unconverged=skip_unconverged, mask_timeout_s=mask_timeout_s,
                            timeout_min_variants=timeout_min_variants)
        self.threads = {"continuous": continuous_threads, "binary": binary_threads}
        self.active = False

    def __enter__(self):
        require(not self.active, "pipeline already entered")
        with ExitStack() as stack:
            stack.enter_context(threadpool_limits(1))
            self.writers = stack.enter_context(ThreadPoolExecutor(max_workers=2))
            self.lanes = {f: stack.enter_context(ThreadPoolExecutor(max_workers=1))
                          for f in self.threads}
            with torch.cuda.device(self.device):
                self.streams = {f: torch.cuda.Stream() for f in self.threads}
            self.pending = {f: deque() for f in self.threads}
            self.stack = stack.pop_all()
        self.active = True
        return self

    def submit(self, family, batches, write, progress=None, on_mask=None):
        """Queue a block. Keep at most two input blocks per family."""
        require(self.active and family in self.lanes, "inactive pipeline or unknown family")
        for queue in self.pending.values():
            while queue and queue[0].done():
                queue.popleft().result()
        queue = self.pending[family]
        if len(queue) >= 2:
            queue.popleft().result()
        task = self.lanes[family].submit(self._run, family, batches, write, progress, on_mask)
        queue.append(task)
        return task

    def _run(self, family, batches, write, progress, on_mask):
        pending = None
        with torch.cuda.device(self.device), torch.inference_mode(), torch.cuda.stream(self.streams[family]):
            for load_model, chunks in batches:
                model = load_model()
                require(model.binary == (family == "binary"), "model family mismatch")
                with GeneScanner(model, threads=self.threads[family], **self.options) as scanner:
                    scanner._isolation_lock = self._isolation_lock
                    for token, block in chunks:
                        callback = None
                        if progress is not None:
                            def callback(count, key=token):
                                progress(key, count)
                        notify = None
                        if on_mask is not None:
                            def notify(event, key=token):
                                on_mask(key, event)
                        result, raw, stats = scanner.scan(block, progress=callback, on_mask=notify)
                        if pending is not None:
                            pending.result()
                        # All output arrays are host-resident. The next scan can
                        # run while the writer compresses and hashes this chunk.
                        pending = self.writers.submit(write, token, block, model, result, raw, stats)
                        del result, raw, stats
                del model, scanner
            if pending is not None:
                pending.result()

    def __exit__(self, exc_type, value, traceback):
        try:
            if exc_type is None:
                for queue in self.pending.values():
                    for task in queue:
                        task.result()
        finally:
            self.stack.close()
            self.active = False
