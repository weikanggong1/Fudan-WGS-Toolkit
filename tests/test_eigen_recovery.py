"""Independent, synthetic checks for complete FP64 SKAT spectra on failures."""
import numpy as np
import pytest
from scipy.linalg import eigvalsh

torch = pytest.importorskip("torch")
pytest.importorskip("threadpoolctl")
from fudan_wgs_toolkit.fast_glm import matched_tails as tails


def matrices(device="cpu"):
    # Repeated eigenvalues and an exact structural zero. Only the lower
    # triangle is authoritative, including on a host retry.
    a = torch.diag_embed(torch.tensor([[1., 1., 0.], [1., 2., 2.], [3., 3., 0.]],
                                      dtype=torch.double, device=device))
    a[:, 0, 2] = 9.
    return a


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_failed_batch_isolated_to_single_matrix(monkeypatch, device):
    data = matrices(device)
    original = data.clone()
    solve = torch.linalg.eigvalsh
    expected = solve(data, UPLO="L").cpu().numpy()
    calls = []

    def fail_channel(x, *, UPLO):
        assert UPLO == "L" and x.dtype == torch.double
        calls.append(len(x))
        if (x[:, 2, 2] == 2).any():
            raise torch.linalg.LinAlgError("linalg.eigh: The algorithm failed to converge")
        return solve(x, UPLO=UPLO)

    monkeypatch.setattr(torch.linalg, "eigvalsh", fail_channel)
    audit = {}
    np.testing.assert_array_equal(tails._gpu_spectra(data, audit), expected)
    torch.testing.assert_close(data, original)
    assert calls == [3, 1, 1, 1]
    assert audit == {"gpu_evd_split": 1, "gpu_evd_fallback": 1}


def test_invalid_output_retries_only_bad_channel(monkeypatch):
    data = matrices()
    expected = torch.linalg.eigvalsh(data)
    result = expected.clone()
    result[1, 2] = float("nan")
    monkeypatch.setattr(torch.linalg, "eigvalsh", lambda *a, **k: result)
    audit = {}
    np.testing.assert_array_equal(tails._gpu_spectra(data, audit), expected.numpy())
    assert audit == {"gpu_evd_fallback": 1}


@pytest.mark.parametrize("error", [RuntimeError("device failed"), MemoryError("allocation failed"),
                                   torch.linalg.LinAlgError("illegal eigensolver argument")])
def test_other_errors_do_not_trigger_recovery(monkeypatch, error):
    def fail(*a, **k):
        raise error

    monkeypatch.setattr(torch.linalg, "eigvalsh", fail)
    audit = {}
    with pytest.raises(type(error), match=str(error)):
        tails._gpu_spectra(matrices(), audit)
    assert audit == {}


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_nonfinite_inputs_never_reach_solver(monkeypatch, bad):
    data = matrices()
    data[-1, 0, 0] = bad
    monkeypatch.setattr(torch.linalg, "eigvalsh", lambda *a, **k: pytest.fail("invalid solve"))
    with pytest.raises(ValueError, match="nonfinite weighted"):
        tails._gpu_spectra(data)
    with pytest.raises(ValueError, match="nonfinite weighted"):
        tails._retry_cpu(data[-1].numpy())


@pytest.mark.parametrize("output", ["error", "nan"])
def test_cpu_rebuilds_destroyed_scratch_matrix(monkeypatch, output):
    gram = np.array([[1., 1., 0.], [1., 1., 0.], [0., 0., 0.]])
    weights = np.array([[2., 1.], [1., 2.], [2., 2.]])
    expected = np.stack([eigvalsh(gram * w[:, None] * w) for w in weights.T])

    def fail(a):
        a.fill(-123.)
        if output == "error":
            raise np.linalg.LinAlgError("LAPACKE_dsyevd returned info=2")
        return np.full(len(a), np.nan)

    monkeypatch.setattr(tails.native_evd, "symmetric_eigenvalues", fail)
    audit = {}
    np.testing.assert_allclose(tails._spectra(gram, weights, audit), expected, atol=1.e-14)
    assert audit == {"cpu_evd_retry": 2}


def test_lapack_argument_failure_propagates(monkeypatch):
    def fail(a):
        raise np.linalg.LinAlgError("LAPACKE_dsyevd returned info=-5")

    monkeypatch.setattr(tails.native_evd, "symmetric_eigenvalues", fail)
    with pytest.raises(np.linalg.LinAlgError, match="info=-5") as problem:
        tails._spectra(np.eye(2), np.ones((2, 1)))
    assert not isinstance(problem.value, tails.EigenConvergenceError)


@pytest.mark.parametrize("output", ["error", "nan"])
def test_failed_alternate_driver_is_identifiable(monkeypatch, output):
    def fail(a, **kw):
        assert kw["driver"] == "evr" and kw["lower"] and a.dtype == np.float64
        if output == "error":
            raise np.linalg.LinAlgError("eigenvalues did not converge")
        return np.full(len(a), np.nan)

    monkeypatch.setattr(tails, "eigvalsh", fail)
    monkeypatch.setattr(torch.linalg, "eigvalsh", lambda a, **kw: a[:, :, 0] * float("nan"))
    with pytest.raises(tails.EigenConvergenceError, match="CPU retry"):
        tails._gpu_spectra(matrices()[:1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_recovery_preserves_complete_gene_pvalues(monkeypatch):
    rng = np.random.default_rng(14)
    x = rng.normal(size=(80, 7))
    data = (rng.normal(size=(3, 7)), x.T @ x, np.ones(3), 998,
            np.linspace(.001, .008, 7), 1000, rng.uniform(.5, 10., size=(7, 2)))
    expected = tails.continuous(*data, return_raw=True)

    def fail(*a, **k):
        raise torch.linalg.LinAlgError("linalg.eigh: The algorithm failed to converge")

    monkeypatch.setattr(torch.linalg, "eigvalsh", fail)
    audit = {}
    values = tails.continuous(*data, return_raw=True, gpu=True, audit=audit)
    for got, ref in zip(values, expected):
        np.testing.assert_allclose(got, ref, rtol=2.e-9, atol=1.e-11)
    assert audit["gpu_evd_split"] == 1 and audit["gpu_evd_fallback"] == 6
