"""Artificial, small CSC panels exercising gene-only execution."""
import csv
import gzip
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("threadpoolctl")
from fudan_wgs_toolkit.fast_glm import fast_engine, fast_io, fast_spa, fast_tails
from fudan_wgs_toolkit.fast_glm import matched, matched_tails
from fudan_wgs_toolkit.masks import association_weights

native = pytest.mark.skipif(sys.platform != "linux" or not shutil.which("g++"),
                            reason="requires Linux and g++")


def panel():
    n = 1200
    rng = np.random.default_rng(908)
    calls = np.zeros((n, 7), dtype="u1")
    for j, k in enumerate([5, 8, 12, 7, 12, 4, 3]):
        rows = rng.choice(n, k + 1, replace=False)
        calls[rows[:-1], j] = 1
        calls[rows[-1], j] = 3
    maf = (calls == 1).sum(0) / (2 * (n - 1))
    dense = np.where(calls == 3, 2 * maf, calls)
    columns, samples = np.nonzero(calls.T)
    ptr = np.r_[0, np.bincount(columns).cumsum()].astype("<i8")
    jobs = [dict(id="A", kind="coding", category="missense", gene_name="G", start=0, stop=3, m=3),
            dict(id="B", kind="noncoding", category="enhancer_dhs", gene_name="H", start=3, stop=7, m=4)]
    block = SimpleNamespace(n=n, m=7, chromosome="1", ptr=ptr,
                            idx=samples.astype("<i4"), state=calls[samples, columns], maf=maf,
                            jobs=jobs, annotation_names=["factor"], anno=rng.uniform(1., 12., (7, 1)))
    x = np.column_stack((np.ones(n), rng.normal(size=n)))
    return block, x, rng.normal(size=(n, 3)), dense


@native
def test_gene_only_shared_axis_and_output(tmp_path):
    block, x, y, dense = panel()
    y[:, 1] *= 1e-7
    m, answer, raw, stats = matched.scan_genes(block, x, y, "continuous", threads=2)
    assert stats["scaled_pairs"] == [(0, 1), (1, 1)]
    assert [z.shape for z in raw] == [(3, 6), (3, 12)]
    for i, job in enumerate(block.jobs):
        r = slice(job["start"], job["stop"])
        phred = None if i == 0 else block.anno[r]
        weights = association_weights(block.maf[r], phred)
        np.testing.assert_allclose(matched._burden(block, job), (dense[:, r] @ weights["B"]).T,
                                   rtol=2e-14, atol=1e-15)
        g = dense[:, r]
        k = g.T @ (g - m.Q @ (m.Q.T @ g))
        u = m.residual.T @ g
        normalized = u.copy()
        normalized[1] /= np.sqrt(m.phi[1])
        phi = m.phi.copy()
        phi[1] = 1.
        ref, subtests = matched_tails.continuous(normalized, k, phi, m.n - m.p, block.maf[r],
                                                 m.n, phred, return_raw=True)
        np.testing.assert_allclose(raw[i], subtests, atol=2e-9)
        np.testing.assert_allclose(answer[0][i], ref, atol=2e-9)
    reused = matched.scan_genes(block, None, None, "continuous", model=m, threads=1)
    np.testing.assert_array_equal(reused[1][0], answer[0])
    summary = fast_io.publish_genes(tmp_path, block, m, answer, raw)
    assert summary["omnibus"] == 6
    with gzip.open(tmp_path/"genes.csv.gz", "rt") as f:
        results = list(csv.DictReader(f))
    assert len(results) == 6
    assert results[0]["Burden(1,25)-factor"] == ""
    assert float(results[1]["Burden(1,25)-factor"]) == raw[1][0, 5]
    assert list(tmp_path.iterdir()) == [tmp_path/"genes.csv.gz"]


def test_scale_only_if_a_weight_loses_its_spectrum():
    eig = np.array([[.5, 1.], [1., 3.]])
    phi = np.array([1e-8, 1e-16, 1.])
    q = phi[:, None] * np.array([[.9, 3.5]])
    audit = {}
    got = matched_tails._scaled_skat(q, eig, phi, "reference", audit)
    assert audit["scaled_traits"] == [1]
    for i in [0, 2]:
        ref = fast_tails._skat(q[[i]], eig, phi[[i]], "reference", None)
        np.testing.assert_array_equal(got[i], ref[0])
    np.testing.assert_allclose(got[1], got[2], atol=1e-11)
    assert phi[1] == 1e-16 and q[1, 0] < 1e-14
    with pytest.raises(ArithmeticError):
        matched_tails._scaled_skat(q, np.zeros_like(eig), phi, "reference", {})


def test_adaptive_spa_only_replaces_failed_tail():
    tails = torch.tensor([[.02, .03], [1., .02], [.01, float("nan")],
                          [-1., .05]], dtype=torch.float64)

    def retry(rows):
        assert rows.tolist() == [1, 2, 3]
        return tails.new_tensor([[.1, .9], [.7, .1], [-1., .9]])

    p, failed, repaired = fast_spa._matched_tails(tails, retry)
    torch.testing.assert_close(p, tails.new_tensor([.05, .12, .11, 1.]))
    assert failed.tolist() == [False, False, False, True]
    assert repaired.tolist() == [False, True, True, False]


def test_invalid_block_and_prefit_families():
    block, x, y, _ = panel()
    model = fast_engine.fit(x, y, "continuous")
    with pytest.raises(ValueError, match="prefit"):
        matched.scan_genes(block, x, y, "continuous", model=model)
    with pytest.raises(ValueError, match="prefit"):
        matched.scan_genes(block, None, None, "binary", model=model)
    block.idx = block.idx.astype("<i8")
    with pytest.raises(ValueError, match="CSC"):
        matched.scan_genes(block, x, y, "continuous")


@native
def test_invalid_scatter_indices_are_rejected_before_cuda():
    block, x, y, _ = panel()
    block.idx[1] = block.idx[0]
    with pytest.raises(ValueError, match="sparse dosage"):
        matched._dense_gram(block, block.jobs[0], None, y.shape[1])


@native
@pytest.mark.skipif(not torch.cuda.is_available() or not shutil.which("nvcc"),
                    reason="requires CUDA and nvcc")
def test_binary_gene_only_and_adaptive_cuda():
    block, x, y, _ = panel()
    m, merged, raw, stats = matched.scan_genes(block, x, (y > 1.3).astype(float), "binary",
                                              threads=2, spa_batch=2)
    assert stats["spa_failed"] == 0
    assert merged[0].shape == (2, 3, 5)
    assert raw[1].shape == (3, 4)
    # Check the support endpoints of the adaptive solver independently.
    dose = torch.tensor([[1., -1., 0.]], device="cuda", dtype=torch.float64)
    mu = dose.new_tensor([[.2, .2, .4]])
    score = dose.new_tensor([1.])
    trait = torch.tensor([0], device=dose.device)
    kernel = fast_spa._compiled(dose.device.index, rescue=True)
    result = fast_spa._evaluate(kernel, dose, mu, score, trait)
    torch.testing.assert_close(result, dose.new_tensor([[.16, .16]]))
    # Exercise the normal search even if no simulated burden met the cutoff.
    p, failed, _ = fast_spa.spa_selected(dose, mu, score, trait, kind="burden", mode="matched")
    assert not failed.any() and torch.isfinite(p).all()


@native
@pytest.mark.skipif(not torch.cuda.is_available() or not shutil.which("nvcc"),
                    reason="requires CUDA and nvcc")
def test_tiled_dosage_matches_sparse_gram(monkeypatch):
    block, x, y, _ = panel()
    m = fast_engine.fit(x, y, "continuous")
    features = np.ascontiguousarray(np.column_stack((m.residual, m.Q)))
    job = block.jobs[1]
    k, u = fast_engine.gram_cpu(block, job, features, m)
    # Force one dosage column per tile, including a nonzero block offset.
    monkeypatch.setattr(matched, "_free_cuda", lambda: 48000)
    actual_k, actual_u = matched._dense_gram(block, job, torch.tensor(features, device="cuda"), m.t)
    np.testing.assert_allclose(actual_k, k, atol=2e-12)
    np.testing.assert_allclose(actual_u, u, atol=2e-12)
