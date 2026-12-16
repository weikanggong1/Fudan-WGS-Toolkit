"""Common-axis chunks, callback errors, and sparse CUDA reductions."""
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from fudan_wgs_toolkit.fast_glm import fast_engine, matched
from fudan_wgs_toolkit.fast_glm.gene_stream import GenePipeline, gene_chunks
from test_matched_genes import panel

gpu = pytest.mark.skipif(not (torch.cuda.is_available() and shutil.which("nvcc")),
                         reason="requires an NVIDIA GPU and CUDA compiler")


def test_gene_order_and_offsets():
    g, x, y, _ = panel()
    first, second = gene_chunks(g, 1)
    assert first.m == 3 and second.m == 4 and second.jobs[0]["start"] == 0
    assert np.shares_memory(second.idx, g.idx)
    assert np.array_equal(second.ptr, g.ptr[3:] - g.ptr[3])
    assert np.array_equal(second.anno, g.anno[3:])
    assert g.jobs[1]["start"] == 3
    g.jobs[1].update(kind="coding", gene_name="G", category="disruptive_missense")
    assert len(list(gene_chunks(g, 1))) == 1
    with pytest.raises(ValueError):
        list(gene_chunks(g, 0))


@gpu
def test_cuda_burden_order_and_channels():
    g, *_ = panel()
    for j in (0, 1):
        data, sizes = matched._cuda_burden(g, matched._prepare_panel(g, j, 2))
        want = np.vstack([matched._burden(g, mask) for mask in g.jobs[j:]])
        assert sum(sizes) == len(want)
        np.testing.assert_allclose(data.cpu().numpy(), want, rtol=1e-14, atol=1e-15)
    # Multiple ordered additions in every output row, including imputation.
    g.idx = np.tile(np.array([1, 2, 3], dtype="i4"), g.m)
    g.ptr = np.arange(g.m+1, dtype="i8")*3
    g.state = np.tile(np.array([1, 3, 2], dtype="u1"), g.m)
    data, _ = matched._cuda_burden(g, matched._prepare_panel(g, 0, 2))
    reference = np.vstack([matched._burden(g, mask) for mask in g.jobs])
    np.testing.assert_allclose(data.cpu().numpy(), reference, rtol=1e-14)
    g.idx[1] = g.n
    with pytest.raises(ValueError):
        matched._prepare_panel(g, 0, 2)


@gpu
def test_overlap_and_progress():
    g, x, y, _ = panel()
    models = {"binary": fast_engine.fit(x, (y > .9).astype(float), "binary"),
              "continuous": fast_engine.fit(x, y, "continuous")}
    got = {}
    progress = []
    def save(token, b, model, result, raw, stats):
        assert token not in got and model is models[token[0]]
        got[token] = result[0]
        if model.binary:
            assert stats["gpu_burden_masks"] == 1
    with GenePipeline(continuous_threads=2, binary_threads=1, eigen_cpu_max=0) as run:
        for f in models:
            todo = [((f, j), b) for j,b in enumerate(gene_chunks(g, 1))]
            run.submit(f, [(lambda f=f: models[f], todo)], save,
                       lambda k,n: progress.append((k, n)))
    assert len(got) == len(progress) == 4 and sum(n for _,n in progress) == 4
    for f, model in models.items():
        expected = matched.scan_genes(g, None, None, f, model=model, gpu_burden=False)[1][0]
        actual = np.concatenate([got[(f,j)] for j in range(2)])
        np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-11)


@gpu
def test_writer_error_reaches_caller():
    g,x,y,_ = panel()
    def broken(*args):
        raise OSError("write failed")
    with pytest.raises(OSError, match="write failed"):
        with GenePipeline() as run:
            run.submit("continuous", [(lambda: fast_engine.fit(x, y, "continuous"), [(1,g)])], broken)
