"""Regression checks for the independent, full-axis synthetic GLM path."""
import csv
import gzip
import json
import shutil
import sys

import numpy as np
import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("threadpoolctl")
torch = pytest.importorskip("torch")
from scipy.special import ndtr
from fudan_wgs_toolkit import generate_simulated_data, run_fast_wgs
from fudan_wgs_toolkit.cache_runtime import store
from fudan_wgs_toolkit.fast_glm import fast_engine as engine, fast_tails as tails
from fudan_wgs_toolkit.fast_glm.fast_index import FastIndex, axis_digest, build_prepared
from fudan_wgs_toolkit.simulation_profile import small_profile


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    if sys.platform != "linux" or not shutil.which("g++"):
        pytest.skip("native synthetic reader requires Linux and g++")
    folder = tmp_path_factory.mktemp("fast_glm")
    data = folder / "sim"
    # The stock small profile has no missing genotypes. Keep the full
    # phenotype axis and omit five diploid calls at every synthetic locus.
    profile = small_profile()
    chrom = next(c for c in profile["chromosomes"] if c["name"] == "21")
    for group in chrom["frequency_bins"]:
        group["missing_rate"] = 0.005
    generate_simulated_data(data, calibration_profile=profile, chromosomes=[21], n=1000,
        n_continuous_traits=2, n_binary_traits=2, phenotype_missing_rate=0.,
        covariate_missing_rate=0., seed=1729, chunk_size=73,
        memory_limit_gib=2, cpu_threads=2)
    path = folder / "cache"
    build_prepared(data / "prepared", path, workers=2)
    ix = FastIndex(path, verify=True)
    # Decode the original prepared calls independently of the new C++ reader.
    c = store.Container(data / "prepared" / "chr21")
    calls = np.zeros((ix.n, c.manifest["m"]), dtype=np.uint8)
    for i in range(len(c.index)):
        frame = c.read_frame(i)
        for col in range(frame["m"]):
            a,b = frame["offsets"][col:col+2]
            calls[frame["sample_index"][a:b], frame["start"]+col] = frame["state"][a:b]
    return data, path, ix, calls


def dense(calls, rows):
    g = calls[:, rows].astype(float)
    g[g == 3] = np.nan
    fill = np.nanmean(g, axis=0)
    return np.where(np.isnan(g), fill, g)


def test_index_diploid_calls_and_wrong_order(cohort):
    data, path, ix, calls = cohort
    assert ix.n == 1000 and ix.single.m > 0 and ix.gene.jobs
    np.testing.assert_array_equal((calls == 3).sum(axis=0), np.full(calls.shape[1], 5))
    with (data / "inputs/covariates.csv").open() as f:
        rows = list(csv.DictReader(f))
    fid, iid = ([r[k] for r in rows] for k in ("FID","IID"))
    assert ix.axis_sha256 == axis_digest(fid, iid)
    with pytest.raises(ValueError, match="axis"):
        FastIndex(path, axis_sha256=axis_digest(fid[::-1], iid[::-1]))
    for block in (ix.single, ix.gene):
        states = calls[:,block.row]
        p,idx,s,maf = block.slice(0,block.m)
        flat = np.zeros_like(states)
        flat[idx,np.repeat(np.arange(block.m),np.diff(p))] = s
        np.testing.assert_array_equal(flat,states)
        np.testing.assert_array_equal(block.missing,(states==3).sum(0))
        np.testing.assert_array_equal(block.mac,np.where(states==3,0,states).sum(0))
        np.testing.assert_allclose(maf,block.mac/(2*(ix.n-block.missing)),atol=2e-16,rtol=0)


def test_cpu_cross_products_against_dense(cohort):
    data, _, ix, calls = cohort
    x, y, *_ = engine.read_inputs(data/"inputs/continuous_phenotypes.csv",
                                  data/"inputs/covariates.csv",2)
    model = engine.fit(x,y,"continuous")
    residual = y-x@np.linalg.lstsq(x,y,rcond=None)[0]
    np.testing.assert_allclose(model.residual,residual,atol=2e-11)
    features = np.ascontiguousarray(np.column_stack([model.residual,model.Q]))
    block = ix.gene
    for job in block.jobs:
        sl = slice(job["start"],job["stop"])
        g = dense(calls,block.row[sl])
        projected = g-x@np.linalg.lstsq(x,g,rcond=None)[0]
        k,u = engine.gram_cpu(block,job,features,model)
        np.testing.assert_allclose(k,projected.T@projected,atol=2e-11)
        np.testing.assert_allclose(u,residual.T@g,atol=2e-11)
        burden = np.empty((2,ix.n))
        engine.burden_cpu(block,job,burden)
        w = 25*(1-block.maf[sl])**24
        np.testing.assert_allclose(burden,np.stack([g@w,g.sum(1)]),atol=2e-11)


def test_central_skat_analytic_survival_and_branch():
    # Two equal eigenvalues give a scaled chi-square with df=2.
    eig = np.ones((2,2))
    q = np.array([[2.,2.0004],[0.,1.9996]])
    audit = {}
    actual = tails._skat(q,eig,np.ones(2),"stable",audit)
    np.testing.assert_allclose(actual,np.exp(-q/2),rtol=0,atol=2e-11)
    assert audit["imhof"] == 3 and audit["q_zero"] == 1
    audit = {}
    original = tails._skat(q[:1,:1],eig[:1],np.ones(1),"reference",audit)
    assert audit["moment"] == 1
    assert original[0,0] == pytest.approx(np.exp(-1),abs=2e-12)


def test_central_skat_across_last_bisection_grid():
    h = .509995 / 2**26
    k = 2*np.floor(.010101/(2*h))
    t = -.01+(k+np.array([-.1,.1]))*h
    s = np.array([1.,.01])
    q = (s/(1-2*t[:,None]*s)).sum(1)
    p = tails._skat(q[:,None],s[None,:],np.ones(2),"stable",{})[:,0]
    assert 0 < p[0]-p[1] < 1e-8
    np.testing.assert_allclose(tails._skat(7*q[:,None],s[None,:],np.full(2,7.),"stable",{})[:,0],
                               p,rtol=0,atol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available() or not shutil.which("nvcc"),
                    reason="CUDA and nvcc required for the full scan")
def test_public_both_families_against_dense(cohort,tmp_path):
    data, path, ix, calls = cohort
    inputs, out = data/"inputs",tmp_path/"scan"
    cov = inputs/"covariates.csv"
    report = run_fast_wgs(data/"prepared",cov,out,continuous_csv=inputs/"continuous_phenotypes.csv",
                          binary_csv=inputs/"binary_phenotypes.csv",index_directory=path,
                          threads=2,step=37,spa_batch=8,save_csv=False)
    assert report["complete"] and not report["built_index"]
    assert set(report["families"]) == {"continuous","binary"}
    g = dense(calls,ix.single.row)
    for family,omnibus in (("continuous","STAAR-O"),("binary","STAAR-B")):
        d = out/family
        meta = json.loads((d/"complete.json").read_text())
        assert meta["complete"] and meta["gene"]["omnibus"] == 2*len(ix.gene.jobs)
        with gzip.open(d/"genes.csv.gz","rt") as f:
            genes = list(csv.DictReader(f))
        assert len(genes) == 2*len(ix.gene.jobs)
        assert all(0 <= float(r[omnibus]) <= 1 for r in genes)
        x,y,*_ = engine.read_inputs(inputs/f"{family}_phenotypes.csv",cov,2)
        model = engine.fit(x,y,family)
        arr = np.load(d/"single.npy")
        assert arr.shape == (ix.single.m,2,7)
        assert np.isfinite(arr).all() and not arr[:,:,6].any()
        for j in range(2):
            w = model.weights[:,j] if model.binary else np.ones(ix.n)
            xw = x*w[:,None]
            z = g-x@np.linalg.solve(x.T@xw,xw.T@g)
            v = (w[:,None]*z*z).sum(0)/model.phi[j]
            u = (g.T@model.residual[:,j])/model.phi[j]
            expected = np.column_stack([u,np.sqrt(v),u/v,1/np.sqrt(v)])
            np.testing.assert_allclose(arr[:,j,:4],expected,rtol=1e-8,atol=1e-10)
            normal = 2*ndtr(-np.abs(u)/np.sqrt(v))
            np.testing.assert_allclose(arr[:,j,5],normal,atol=1e-10)
            use = normal >= .05 if model.binary else np.ones(len(v),dtype=bool)
            np.testing.assert_allclose(arr[use,j,4],normal[use],atol=1e-10)
