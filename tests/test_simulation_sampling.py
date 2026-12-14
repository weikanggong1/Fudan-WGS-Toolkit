"""Anonymous bin-level sampling tests. No external profile or raw calls required."""
import math

import numpy as np
import pytest

from fudan_wgs_toolkit.simulation_sampling import prepare_sampling, sample_allele_counts


def _entry():
    return dict(name="3", frequency_bins=[
        dict(maf=0, missing_rate=0),
        dict(maf=.0005, missing_rate=0),
        dict(maf=.001, missing_rate=0),
        dict(maf=.25, missing_rate=.25),
        dict(maf=0, missing_rate=1),
        dict(maf=.5, missing_rate=.5, called_alleles_mean=999., minor_ac_mean=499.5),
        dict(maf=.0005, missing_rate=.3, called_alleles_mean=1400., minor_ac_mean=1.),
    ])


@pytest.mark.parametrize("n", [128, 999, 1000, 3000])
def test_indexed_counts_ignore_chunk_boundaries_and_order(n):
    entry = _entry()
    indices = np.tile(np.arange(7), 31)
    cache = prepare_sampling(entry, n, 1000)
    row = 2**33 + 7
    a, k = sample_allele_counts(entry, indices, n, 1000, 912, row)
    assert a.dtype == k.dtype == np.dtype("int64")
    assert np.all((a % 2 == 0) & (0 <= k) & (2*k <= a) & (a <= 2*n))
    assert not np.any(k[indices == 0])
    assert not np.any(a[indices == 4])
    for offset in reversed(range(0, len(indices), 11)):
        section = slice(offset, offset+11)
        x, y = sample_allele_counts(entry, indices[section], n, 1000, 912, row+offset, cache)
        np.testing.assert_array_equal(x, a[section])
        np.testing.assert_array_equal(y, k[section])
    other = sample_allele_counts(entry, indices, n, 1000, 913, row, cache)
    assert np.any(a != other[0]) or np.any(k != other[1])


def test_reference_count_rounding_preserves_means_and_diploidy():
    entry = _entry()
    a, k = sample_allele_counts(entry, np.arange(5), 1000, 1000, 123, 0)
    np.testing.assert_array_equal(a, [2000, 2000, 2000, 1500, 0])
    np.testing.assert_array_equal(k, [0, 1, 2, 375, 0])
    # Half-integer means must not turn into a half-missing genotype per site.
    a, k = sample_allele_counts(entry, np.full(20000, 5), 1000, 1000, 123, 25)
    assert set(a) == {998, 1000} and np.all(a == 2*k)
    assert abs(float(a.mean()) - 999) < .03
    entry["frequency_bins"].append(dict(maf=.001, missing_rate=0, minor_ac_mean=2.25))
    _, k = sample_allele_counts(entry, np.full(20000, 7), 1000, 1000, 123, 25)
    assert set(k) == {2, 3}
    assert abs(float(k.mean()) - 2.25) < .02


@pytest.mark.parametrize("index", [1, 6])
def test_singletons_survive_in_proportion_to_people_sampled(index):
    n, size = 200, 40000
    a, k = sample_allele_counts(_entry(), np.full(size, index), n, 1000, 73, 0)
    p = n/1000
    assert set(k) == {0, 1}
    assert abs(k.mean()-p) < 6*math.sqrt(p*(1-p)/size)
    if index == 6:
        c = a/2
        assert abs(c.mean()-n*.7) < .25
        expected_variance = n*.7*.3*(1000-n)/999
        assert abs(c.var() / expected_variance - 1) < .05


def test_two_minor_copies_have_finite_population_probabilities():
    n, size = 250, 40000
    a, k = sample_allele_counts(_entry(), np.full(size, 2), n, 1000, 73, 100)
    assert np.all(a == 2*n)
    p0 = (2000-2*n)*(2000-2*n-1)/(2000*1999)
    p2 = (2*n)*(2*n-1)/(2000*1999)
    observed = np.bincount(k, minlength=3)/size
    np.testing.assert_allclose(observed, [p0, 1-p0-p2, p2], atol=.009)


def test_expansion_preserves_reference_and_adds_binomial_draws():
    a, k = sample_allele_counts(_entry(), np.full(30000, 6), 3000, 1000, 17, 21)
    assert np.all(a >= 1400) and np.all(k >= 1)
    assert abs(a.mean() - 4200) < 2
    assert abs(k.mean() - 3) < .06


def test_empty_input_bad_indices_and_wrong_cache():
    entry = _entry()
    a, k = sample_allele_counts(entry, [], 128, 1000, 9, 0)
    assert a.size == k.size == 0
    cache = prepare_sampling(entry, 128, 1000)
    with pytest.raises(ValueError, match="cache"):
        sample_allele_counts(entry, [1], 129, 1000, 9, 0, cache)
    for bad in ([-1], [len(entry["frequency_bins"])], [.1], [[0, 1]]):
        with pytest.raises(ValueError):
            sample_allele_counts(entry, bad, 128, 1000, 9, 0)
