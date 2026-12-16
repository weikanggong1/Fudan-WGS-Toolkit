"""Synthetic CPU checks for portable complete-spectrum solves."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.linalg import eigvalsh

pytest.importorskip("torch")
pytest.importorskip("threadpoolctl")
from fudan_wgs_toolkit.fast_glm import matched_tails, native_evd


@pytest.mark.parametrize("prefix", ["", "scipy_"])
def test_lp64_symbol_probe(prefix):
    def solve(order, vectors, triangle, n, matrix, leading, output):
        assert (order, vectors, triangle, n, leading) == (102, b"N", b"L", 2, 2)
        values = (ct.c_double * 2).from_address(output)
        values[:] = (1., 3.)
        return 0

    config = Mock(return_value=b"OpenBLAS 0.3.0")
    library = SimpleNamespace(**{prefix + "openblas_get_config": config,
                                 prefix + "LAPACKE_dsyevd": solve})
    assert native_evd._bind(library) is solve
    config.return_value = b"OpenBLAS 0.3.0 USE64BITINT"
    assert native_evd._bind(library) is None
    config.return_value = b"OpenBLAS 0.3.0"
    setattr(library, prefix + "LAPACKE_dsyevd", Mock(return_value=-1))
    assert native_evd._bind(library) is None
    assert native_evd._bind(SimpleNamespace()) is None


@pytest.mark.parametrize("fallback", [False, True])
def test_threaded_full_spectrum_uses_lower_triangle(monkeypatch, fallback):
    if fallback:
        monkeypatch.setattr(native_evd, "_native", lambda: None)
        assert native_evd.backend() == "scipy.linalg.eigvalsh"
    source = np.random.default_rng(419).normal(size=(53, 53))
    ref = eigvalsh(source, driver="evd", lower=True)

    def solve(_):
        return native_evd.symmetric_eigenvalues(np.asfortranarray(source))

    with ThreadPoolExecutor(3) as workers:
        for result in workers.map(solve, range(6)):
            np.testing.assert_allclose(result, ref, atol=1.e-12, rtol=1.e-12)


def test_invalid_buffers_and_lapack_failure(monkeypatch):
    readonly = np.eye(3, order="F")
    readonly.setflags(write=False)
    unaligned = np.ndarray((3, 3), dtype="f8", order="F", buffer=bytearray(73), offset=1)
    for a in (None, np.empty(2), np.empty((0, 0)), np.zeros((2, 3), order="F"),
              np.eye(3), np.eye(3, dtype="f4", order="F"), readonly, unaligned):
        with pytest.raises(ValueError):
            native_evd.symmetric_eigenvalues(a)
    monkeypatch.setattr(native_evd, "_native", lambda: lambda *args: 7)
    with pytest.raises(np.linalg.LinAlgError, match="info=7"):
        native_evd.symmetric_eigenvalues(np.eye(2, order="F"))


def test_channel_split_preserves_order_and_workspace(monkeypatch):
    rng = np.random.default_rng(431)
    x = rng.normal(size=(55, 22))
    gram = x.T @ x
    original = gram.copy()
    weights = rng.uniform(size=(22, 7))
    reference = matched_tails._spectra(gram, weights)
    monkeypatch.setattr(matched_tails, "_SPLIT_MIN", 1)
    monkeypatch.setattr(matched_tails, "_slots", threading.BoundedSemaphore(1))
    monkeypatch.setattr(native_evd, "backend", lambda: "LAPACKE_dsyevd")
    solve = native_evd.symmetric_eigenvalues
    threads = set()

    def track(a):
        threads.add(threading.get_ident())
        return solve(a)

    monkeypatch.setattr(native_evd, "symmetric_eigenvalues", track)
    result = matched_tails._spectra(gram, weights)
    assert len(threads) == 2
    np.testing.assert_array_equal(result, reference)
    np.testing.assert_array_equal(gram, original)
    with matched_tails._slots:
        threads.clear()
        np.testing.assert_array_equal(matched_tails._spectra(gram, weights), reference)
        assert len(threads) == 1


def test_channel_failure_releases_budget(monkeypatch):
    monkeypatch.setattr(matched_tails, "_SPLIT_MIN", 1)
    monkeypatch.setattr(matched_tails, "_slots", threading.BoundedSemaphore(1))
    monkeypatch.setattr(native_evd, "backend", lambda: "LAPACKE_dsyevd")
    main = threading.get_ident()

    def fail_on_helper(a):
        if threading.get_ident() != main:
            raise np.linalg.LinAlgError("failed helper")
        return np.linalg.eigvalsh(a)

    monkeypatch.setattr(native_evd, "symmetric_eigenvalues", fail_on_helper)
    with pytest.raises(np.linalg.LinAlgError, match="failed helper"):
        matched_tails._spectra(np.eye(4), np.ones((4, 4)))
    assert matched_tails._slots.acquire(blocking=False)
    matched_tails._slots.release()
