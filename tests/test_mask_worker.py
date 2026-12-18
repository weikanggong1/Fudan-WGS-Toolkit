"""Synthetic single-mask subprocess and wall-clock timeout checks."""
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("threadpoolctl")
from fudan_wgs_toolkit.fast_glm import fast_engine, mask_worker as worker, matched
from fudan_wgs_toolkit.fast_glm.gene_stream import gene_chunks
from test_matched_genes import panel

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux subprocess isolation")
options = dict(threads=1, eigen_cpu_max=2048, spa_batch=128,
               gpu_burden=True, prefetch=2, skip_unconverged=True)


def test_native_sleep_timeout_stops_whole_session(tmp_path):
    # Both processes block inside libc. A thread deadline cannot cancel them.
    pidfile = tmp_path / "children"
    program = """
import ctypes, os, signal, subprocess, sys
signal.signal(signal.SIGTERM, signal.SIG_IGN)
child = subprocess.Popen([sys.executable, "-c", "import ctypes;ctypes.CDLL(None).sleep(60)"])
with open(sys.argv[1], 'w') as out:
    print(os.getpid(), child.pid, file=out)
ctypes.CDLL(None).sleep(60)
"""
    start = time.monotonic()
    assert not worker._execute([sys.executable, "-B", "-c", program, str(pidfile)],
                               os.environ.copy(), (), 1.5)
    assert time.monotonic() - start < 8
    pid, descendant = pidfile.read_text().split()
    assert not Path("/proc", pid).exists()
    for _ in range(100):
        # A terminated grandchild can remain a zombie briefly before init reaps it.
        try:
            state = Path("/proc", descendant, "stat").read_text().rsplit(") ", 1)[1][0]
        except FileNotFoundError:
            return
        if state in ("Z", "X"):
            return
        time.sleep(.01)
    pytest.fail("timeout left a live descendant")


def test_other_exit_is_not_a_timeout():
    with pytest.raises(RuntimeError, match="status 42"):
        worker._execute([sys.executable, "-B", "-c", "raise SystemExit(42)"],
                        os.environ.copy(), (), 10)


def test_visible_ids(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-test-a,GPU-test-b")
    assert worker._environment(1)["CUDA_VISIBLE_DEVICES"] == "GPU-test-b"
    assert worker._environment(None)["CUDA_VISIBLE_DEVICES"] == ""
    with pytest.raises(ValueError):
        worker._environment(2)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-test-a,GPU-test-b"


def test_short_deadline_closes_anonymous_files(monkeypatch, tmp_path):
    block, x, y, _ = panel()
    model = fast_engine.fit(x, y, "continuous")
    part = next(gene_chunks(block, 1))
    monkeypatch.delattr(worker.os, "memfd_create", raising=False)
    monkeypatch.setattr(worker.tempfile, "tempdir", str(tmp_path))
    assert worker.run_isolated(part, model, options, 0.005, None) is None
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="one rebased mask"):
        worker.run_isolated(block, model, options, 1, None)


@pytest.mark.skipif(not shutil.which("g++"), reason="native covariance requires g++")
def test_complete_mask_in_fresh_interpreter(monkeypatch):
    block, x, y, _ = panel()
    part = list(gene_chunks(block, 1))[1]
    model = fast_engine.fit(x, y, "continuous")
    # An oversized parent cache or unrelated value must never be serialized.
    model.unneeded = lambda: None
    monkeypatch.delattr(worker.os, "memfd_create", raising=False)
    with matched.GeneScanner(model, **options) as scanner:
        expected, tests, _ = scanner._scan_raw(part, progress=None)
    values, raw, stats = worker.run_isolated(part, model, options, 60, None)
    np.testing.assert_allclose(values, expected, rtol=1e-10, atol=1e-13)
    np.testing.assert_allclose(raw[0], tests[0], rtol=1e-10, atol=1e-13)
    assert stats["spa_failed"] == 0 and not stats["unconverged"]
