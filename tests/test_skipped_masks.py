"""Synthetic failures must not silently become ordinary p-values."""
import csv
import gzip
import shutil
import sys

import numpy as np
import pytest

pytest.importorskip("torch")
from fudan_wgs_toolkit.fast_glm import fast_io, matched, matched_tails
from test_matched_genes import panel

pytestmark = pytest.mark.skipif(sys.platform != "linux" or not shutil.which("g++"),
                                reason="native sparse covariance requires Linux and g++")


@pytest.mark.parametrize("paired", [False, True])
def test_missing_spectrum_is_explicit(tmp_path, monkeypatch, paired):
    block, x, y, _ = panel()
    if paired:
        block.jobs[1].update(kind="coding", gene_name="G", category="disruptive_missense")
    _, expected, _, _ = matched.scan_genes(block, x, y, "continuous", threads=2)
    original = matched_tails.continuous

    def exhaust(u, *args, **kwargs):
        if u.shape[1] == 4:
            raise matched_tails.EigenConvergenceError("simulated convergence failure")
        return original(u, *args, **kwargs)

    monkeypatch.setattr(matched_tails, "continuous", exhaust)
    with pytest.raises(matched_tails.EigenConvergenceError):
        matched.scan_genes(block, x, y, "continuous")
    progress = []
    model, result, raw, stats = matched.scan_genes(
        block, x, y, "continuous", skip_unconverged=True, progress=progress.append)
    failed = [0, 1] if paired else [1]
    assert sum(progress) == 2
    assert stats["unconverged"] == [1] and stats["skipped_indices"] == failed
    assert np.isnan(result[0][failed]).all()
    if not paired:
        np.testing.assert_array_equal(result[0][0], expected[0][0])
    with pytest.raises(ValueError, match="skipped mask"):
        fast_io.publish_genes(tmp_path, block, model, result, raw)
    meta = fast_io.publish_genes(tmp_path, block, model, result, raw, skipped=failed)
    assert meta["omnibus"] == (0 if paired else 3)
    assert meta["omnibus"] + meta["skipped_omnibus"] == 6
    with gzip.open(tmp_path / "genes.csv.gz", "rt") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    assert [j for j, r in enumerate(rows) if r["STAAR-O"] == "NA"] == [
        j for j in range(6) if j % 2 in failed]
    assert all(None not in r for r in rows)


def test_unrelated_error_remains_fatal(monkeypatch):
    g, x, y, _ = panel()

    def fail(*args, **kwargs):
        raise ArithmeticError("invalid variance")

    monkeypatch.setattr(matched_tails, "continuous", fail)
    with pytest.raises(ArithmeticError, match="invalid variance"):
        matched.scan_genes(g, x, y, "continuous", skip_unconverged=True)
