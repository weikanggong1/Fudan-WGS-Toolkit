"""Deadline semantics, indexing and integration with the public gene scanner."""
import csv
import gzip
import shutil
import sys
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("threadpoolctl")
from fudan_wgs_toolkit.fast_glm import fast_io, mask_worker, matched
from fudan_wgs_toolkit.fast_glm.gene_stream import GenePipeline
from test_matched_genes import panel

native = pytest.mark.skipif(sys.platform != "linux" or not shutil.which("g++"),
                            reason="requires Linux and g++")
gpu = pytest.mark.skipif(not (torch.cuda.is_available() and shutil.which("nvcc")),
                         reason="CUDA compiler and GPU required")


@pytest.mark.parametrize("threshold,limit", [(1, 4), (2.5, 10), (2, 0), (4, -1), (2, True),
                                              (2, np.inf), (2, np.nan)])
def test_require_valid_budget(threshold, limit):
    with pytest.raises(ValueError):
        GenePipeline(timeout_min_variants=threshold, mask_timeout_s=limit)


@native
@pytest.mark.parametrize("dependent", [False, True])
def test_deadline_keeps_original_rows(tmp_path, dependent):
    g, x, y, _ = panel()
    if dependent:
        g.jobs[1].update(kind="coding", gene_name="G", category="disruptive_missense")
    ref = matched.scan_genes(g, x, y, "continuous")[1][0]
    events, progress = [], []
    before = time.monotonic()
    model, result, raw, stats = matched.scan_genes(
        g, x, y, "continuous", timeout_min_variants=4, mask_timeout_s=.1,
        on_mask=events.append, progress=progress.append)
    assert time.monotonic()-before < 10
    assert stats["timed_out"] == [1] and not stats["unconverged"]
    assert stats["skipped_indices"] == ([0, 1] if dependent else [1])
    assert [a["status"] for a in events] == ["started", "timeout"]
    assert sum(progress) == 2 and stats["guarded_masks"] == events[1:]
    assert events[1]["index"] == 1 and events[1]["variants"] == 4
    if not dependent:
        np.testing.assert_array_equal(result[0][0], ref[0])
    meta = fast_io.publish_genes(tmp_path, g, model, result, raw, skipped=stats["skipped_indices"])
    assert meta["omnibus"] + meta["skipped_omnibus"] == 6
    with gzip.open(tmp_path/"genes.csv.gz", "rt") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 6
    assert sum(r["STAAR-O"]=="NA" for r in rows) == (6 if dependent else 3)


@native
def test_preserve_neighbors_and_original_audit_indices(monkeypatch):
    g, x, y, _ = panel()
    y[:, 1] *= 1e-7
    g.jobs.append(dict(g.jobs[0], gene_name="extra", id="extra", start=7, stop=10))
    g.m = 10
    g.ptr = np.r_[g.ptr, g.ptr[-1]+g.ptr[1:4]]
    n = g.ptr[3]
    for name, size in (("idx", n), ("state", n), ("maf", 3), ("anno", 3)):
        a = getattr(g, name)
        setattr(g, name, np.concatenate((a, a[:size])))
    _, ref, _, _ = matched.scan_genes(g, x, y, "continuous")
    monkeypatch.setattr(mask_worker, "run_isolated", lambda *args: None)
    _, result, _, stats = matched.scan_genes(
        g, x, y, "continuous", timeout_min_variants=4, mask_timeout_s=1)
    assert stats["scaled_pairs"] == [(0, 1), (2, 1)]
    np.testing.assert_array_equal(result[0][[0, 2]], ref[0][[0, 2]])
    assert np.isnan(result[0][1]).all()


@native
def test_completed_guarded_scan_and_error_propagation(monkeypatch):
    g, x, y, _ = panel()
    _, ref, expected, _ = matched.scan_genes(g, x, y, "continuous")
    _, result, raw, stats = matched.scan_genes(
        g, x, y, "continuous", timeout_min_variants=4, mask_timeout_s=90)
    np.testing.assert_allclose(result[0], ref[0], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(raw[1], expected[1], rtol=1e-12, atol=1e-15)
    assert stats["timed_out"] == [] and stats["guarded_masks"][0]["status"] == "completed"

    def other_error(*args):
        raise RuntimeError("invalid input")

    monkeypatch.setattr(mask_worker, "run_isolated", other_error)
    with pytest.raises(RuntimeError, match="invalid input"):
        matched.scan_genes(g, x, y, "continuous", timeout_min_variants=4, mask_timeout_s=90)


@native
@gpu
def test_binary_isolated_and_pipeline_expiry(tmp_path):
    g, x, y, _ = panel()
    y = (y > .9).astype(float)
    m, ref, _, _ = matched.scan_genes(g, x, y, "binary")
    _, result, _, stats = matched.scan_genes(
        g, None, None, "binary", model=m, timeout_min_variants=4, mask_timeout_s=90)
    np.testing.assert_allclose(result[0], ref[0], rtol=2e-11, atol=2e-14)
    assert stats["guarded_masks"][0]["status"] == "completed"
    events, written = [], []

    def write(token, block, model, values, raw, stats):
        assert token == "tile" and stats["timed_out"] == [1]
        written.append(fast_io.publish_genes(tmp_path, block, model, values, raw,
                                             skipped=stats["skipped_indices"]))

    with GenePipeline(timeout_min_variants=4, mask_timeout_s=.1) as pipeline:
        pipeline.submit("binary", [(lambda: m, [("tile", g)])], write,
                        on_mask=lambda key, e: events.append((key, e["status"])))
    assert written[0]["skipped_omnibus"] == 3 and written[0]["omnibus"] == 3
    assert events == [("tile", "started"), ("tile", "timeout")]
