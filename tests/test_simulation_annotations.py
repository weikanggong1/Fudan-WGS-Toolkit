"""Check row addressing, aggregate calibration and production PHRED compatibility."""
import json

import numpy as np
import pytest

from fudan_wgs_toolkit._reference_weights import reference_annotation_weights
from fudan_wgs_toolkit.masks import annotation_phred_matrix
from fudan_wgs_toolkit.simulation_annotations import FORMAT, annotation_values, normalize_annotations


def _calibration():
    corr = np.eye(11)
    corr[0, 1] = corr[1, 0] = .8
    return dict(format=FORMAT, probabilities=[0., .25, .5, .75, 1.],
                score_quantiles=[[1.+i, 2.+i, 3.+i, 4.+i, 5.+i] for i in range(11)],
                normal_correlation=corr.tolist())


def test_annotation_profile_is_aggregate_and_roundtrips():
    normalized = normalize_annotations(dict(_calibration(), extra="ignored"))
    assert normalize_annotations(None) is None
    assert "extra" not in normalized
    assert normalize_annotations(json.loads(json.dumps(normalized, allow_nan=False))) == normalized


@pytest.mark.parametrize("change", [
    lambda p: p.update(format="unknown"),
    lambda p: p.update(probabilities=[0., .5, .5, .75, 1.]),
    lambda p: p.update(probabilities=[0., .2, .5, .9, 1.1]),
    lambda p: p["score_quantiles"].pop(),
    lambda p: p["score_quantiles"][0].__setitem__(3, float("inf")),
    lambda p: p["score_quantiles"][1].__setitem__(0, 0.),
    lambda p: p["score_quantiles"][1].__setitem__(0, 1e-30),
    lambda p: p["score_quantiles"][2].__setitem__(3, -1.),
    lambda p: p["score_quantiles"][3].reverse(),
    lambda p: p["normal_correlation"][2].__setitem__(1, .9),
    lambda p: p["normal_correlation"][0].__setitem__(0, 2.0),
    lambda p: p.update(normal_correlation=np.ones((11, 11)).tolist()),
])
def test_malformed_profile_is_rejected(change):
    p = _calibration()
    change(p)
    with pytest.raises(ValueError):
        normalize_annotations(p)


@pytest.mark.parametrize("profile", [None, _calibration()])
def test_rows_are_addressed_independently_of_chunk_order_and_other_channels(profile):
    rows = np.arange(4097)
    order = np.array([3809, 5, 3, 3, 74, 382])
    def read(x, seed=2**100):
        return annotation_values(x, 1, seed, "13", profile)
    complete = read(rows)
    assert complete.dtype == np.float64 and np.isfinite(complete).all()
    np.testing.assert_array_equal(complete[order], read(order))
    np.testing.assert_array_equal(complete, np.concatenate([read(part) for part in np.array_split(rows, 13)]))
    assert read(rows[:0]).shape == (0,)
    assert not np.array_equal(complete, read(rows, 0))
    if profile is None:
        assert np.all((complete >= .5) & (complete < 35.))


@pytest.mark.parametrize("profile", [None, _calibration()])
def test_no_known_exact_shift_reuse_across_channels_or_chromosomes(profile):
    rows = np.arange(8192, dtype=np.int64)
    for k in range(11):
        a = annotation_values(rows, k, 1729, "2", profile)
        b = annotation_values(rows+31, k, 1729, "1", profile)
        assert np.mean(a == b) < .002
        if k:
            c = annotation_values(rows+12289, k-1, 1729, "2", profile)
            assert np.mean(a == c) < .002


def test_marginals_and_joint_distribution_follow_profile():
    p = _calibration()
    rows = np.arange(40000)
    x = np.stack([annotation_values(rows, i, 1729, "1", p) for i in range(11)])
    np.testing.assert_allclose(x.mean(axis=1), np.arange(11)+3, atol=.03)
    np.testing.assert_allclose(x.std(axis=1), 4/np.sqrt(12), atol=.02)
    c = np.corrcoef(x)
    assert abs(c[0, 1] - 6/np.pi*np.arcsin(.8/2)) < .02
    assert abs(c[0, 2]) < .02


def test_complete_phred_scoring_in_snv_and_variant_modes():
    rows = np.arange(256)
    p = _calibration()
    names = ["CADD", "aPC.LocalDiversity", "aPC.Epigenetics"] + [
        f"Synthetic.Score{k:02d}" for k in range(1, 9)]
    scores = {name: annotation_values(rows, i, 17, "2", p)
              for i, name in enumerate(names)}
    phred, _ = annotation_phred_matrix(scores, names, variant_type="SNV")
    assert phred.shape == (256, 12) and np.isfinite(phred).all()
    weights = reference_annotation_weights(np.full(256, .003), phred, device="cpu")
    assert all(np.isfinite(w.numpy()).all() for w in weights)
    variant, _ = annotation_phred_matrix(scores, names, variant_type="variant")
    assert variant.shape == (256, 0)


def test_reject_invalid_inputs():
    for rows, channel, seed in [([-1], 0, 1), ([.3], 0, 1), ([[1]], 0, 1),
                                ([1], -1, 1), ([1], 11, 1), ([1], 0, -1)]:
        with pytest.raises(ValueError):
            annotation_values(rows, channel, seed, "1")
