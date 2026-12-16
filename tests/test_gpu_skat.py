"""Reference-mode SKAT precision checks on generated full spectra."""
import shutil

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("threadpoolctl")
from fudan_wgs_toolkit.fast_glm import fast_tails
from fudan_wgs_toolkit.fast_glm import gpu_skat


def panel(n=2039):
    rng = np.random.default_rng(102)
    eig = np.sort(10. ** rng.uniform(-14., 5., (6, n)), axis=1)
    eig[0, :5] = [-.125, 0., np.nextafter(1e-8, 0.), 1e-8, np.nextafter(1e-8, 1.)]
    eig[1] = 0.
    eig[1, -1] = 1.
    eig[2] = 0.
    eig[2, -2:] = [1e-8, 1e-8]
    phi = 10. ** rng.uniform(0., 3., 32)
    phi[:6] = 1.
    raw = phi[:, None, None] * eig[None]
    raw[raw < 1e-8] = 0.
    q = raw.sum(2) * rng.uniform(.25, 2., (len(phi), len(eig)))
    q[0] = 0.
    q[1] = raw[1].sum(1)
    q[2] = np.nextafter(q[1], 0.)
    q[3] = np.nextafter(q[1], np.inf)
    q[4] = 30. * q[1]
    q[5] = .015 * q[1]
    return q, eig, phi


def compare(solver, args):
    reference, audit = {}, {}
    expected = fast_tails._skat(*args, "reference", reference)
    got = solver(*args, audit)
    np.testing.assert_array_equal(got, expected)
    assert all(audit[key] == value for key, value in reference.items())
    return audit


def test_retry_central_values_and_ties(monkeypatch):
    # Zero means an uncertified comparison. An exact or near-central root
    # also calls the unmodified reference method, including its raw moments.
    def retry(a, target):
        result = np.zeros_like(target)
        result[1::2] = fast_tails.CENTRAL
        return result
    monkeypatch.setattr(gpu_skat, "_roots", retry)
    args = panel()
    audit = compare(gpu_skat._batch, args)
    assert audit["gpu_skat_retry"] == args[0].size
    assert audit["moment"] and audit["q_zero"]


def test_no_device_and_out_of_memory(monkeypatch):
    args = panel()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    compare(gpu_skat.skat, args)

    def unavailable(a, target):
        raise torch.cuda.OutOfMemoryError("temporary workspace")

    monkeypatch.setattr(gpu_skat, "_roots", unavailable)
    compare(gpu_skat._batch, args)
    q, eig, phi = args
    eig.fill(0.)
    with pytest.raises(ArithmeticError, match="eigenvalues"):
        gpu_skat._batch(q, eig, phi, None)


@pytest.mark.skipif(not torch.cuda.is_available() or not shutil.which("nvcc"),
                    reason="requires CUDA and nvcc")
@pytest.mark.parametrize("n", [1024, 2039, 4401])
def test_cuda_reference_agreement(n):
    args = panel(n)
    audit = compare(gpu_skat.skat, args)
    assert audit["gpu_skat"] > 0
    assert audit["gpu_skat_retry"] > 0
    assert audit["gpu_skat"] + audit["gpu_skat_retry"] == args[0].size
