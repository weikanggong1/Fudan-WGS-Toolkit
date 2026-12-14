"""Tests for persistent, anonymous, exact-size missingness simulation."""
import json
import numpy as np
import pytest

from fudan_wgs_toolkit.simulation_missingness import MissingnessModel, normalize_missingness


def test_calibration_roundtrip():
    raw = {"quantile_edges": [0, 0.5, 1], "weights": [0.2, 1.8]}
    obj = normalize_missingness(raw)
    raw["weights"][0] = 0.8
    assert obj["weights"][0] == .2
    assert normalize_missingness(json.loads(json.dumps(obj))) == obj
    assert normalize_missingness(None) is None


@pytest.mark.parametrize("obj", [
    [], {}, {"quantile_edges": [0, 1], "weights": [1], "samples": []},
    {"quantile_edges": [0, 1], "weights": []},
    {"quantile_edges": [0, 0.5], "weights": [1]},
    {"quantile_edges": [0, 0.5, 0.5, 1], "weights": [1, 1, 1]},
    {"quantile_edges": [0, 0.5, 1], "weights": [2, 1]},
    {"quantile_edges": [0, 1], "weights": [0]},
    {"quantile_edges": [0, 1], "weights": [True]},
    {"quantile_edges": [0, 1], "weights": [float("nan")]},
    {"quantile_edges": [0, 1], "weights": [float("inf")]},
    {"quantile_edges": [0, 1], "weights": [2e9]},
    {"quantile_edges": [0, 1], "weights": ["0.8"]},
])
def test_reject_bad_aggregate(obj):
    with pytest.raises(ValueError):
        normalize_missingness(obj)


@pytest.mark.parametrize("n", [1, 7, 128, 10_000, 345_967])
def test_sparse_dense_and_endpoints(n):
    model = MissingnessModel(n, 42)
    rng = np.random.default_rng(6600)
    for count in {0, 1, n // 50, n // 2, n - 1, n}:
        hits = model.draw(np.int64(count), rng)
        assert hits.shape == (count,) and hits.dtype == np.int64
        assert len(np.unique(hits)) == count
        assert np.all((hits >= 0) & (hits < n))
    for count in [-1, n + 1, True, 0.5]:
        with pytest.raises(ValueError):
            model.draw(count, rng)


def test_sparse_does_not_draw_a_population_vector():
    class SparseRNG:
        def __init__(self):
            self._rng = np.random.default_rng(919)
        def random(self, n):
            assert n <= 128
            return self._rng.random(n)

    pop = MissingnessModel(345_967, seed=2)
    hits = pop.draw(32, SparseRNG())
    assert np.unique(hits).size == 32


def test_same_people_across_chromosomes_and_stable_locus_rng():
    profile = {"quantile_edges": [0, 0.5, 1], "weights": [0.25, 1.75]}

    def burdens(chromosome, seed):
        model = MissingnessModel(800, seed, profile)
        rng = np.random.default_rng(chromosome)
        counts = np.zeros(800, np.int64)
        for _ in range(1200):
            counts[model.draw(20, rng)] += 1
        return counts

    a = burdens(1, 1701)
    b = burdens(2, 1701)
    c = burdens(2, 1800)
    assert a.sum() == b.sum() == 24_000
    assert np.corrcoef(a, b)[0, 1] > .85
    assert abs(np.corrcoef(a, c)[0, 1]) < .2

    model = MissingnessModel(800, 1701, profile)
    for size in (1, 4, 75, 560):
        before = model.draw(size, np.random.default_rng(88))
        model.draw(799, np.random.default_rng(92))
        after = model.draw(size, np.random.default_rng(88))
        np.testing.assert_array_equal(before, after)


def test_uniform_and_skewed_person_weights():
    def estimate(weights, k):
        spec = {"quantile_edges": [0, .5, 1], "weights": weights}
        model = MissingnessModel(400, 171, spec)
        rng = np.random.default_rng(1)
        counts = np.zeros(400, dtype=int)
        for _ in range(1500):
            counts[model.draw(k, rng)] += 1
        # The rank permutation is independent of the locus-level draws.
        order = np.random.default_rng(np.random.SeedSequence([171, 0, 871])).permutation(400)
        return counts[order[200:]].sum() / counts.sum()

    assert .46 < estimate([1, 1], 10) < .54
    assert .85 < estimate([.2, 1.8], 10) < .93
    assert .63 < estimate([.2, 1.8], 260) < .77
