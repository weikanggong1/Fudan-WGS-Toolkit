"""Joint simulation contracts on artificial profiles only."""
import json
from pathlib import Path
import numpy as np
import pytest

from fudan_wgs_toolkit import generate_simulated_data
from fudan_wgs_toolkit.cache_runtime import store
from fudan_wgs_toolkit.cache_runtime.portable import PortableMetadataReader
from fudan_wgs_toolkit.simulation_ld import LocalLinkage, alleles, normalize_linkage
from fudan_wgs_toolkit.simulation_missingness import MissingnessModel
from fudan_wgs_toolkit.simulate_prepared import (
    _position, _sampled_frames, _Metadata, _FrequencyStream, resolve_distribution_profile)
from fudan_wgs_toolkit.simulation_profile import small_profile


def _dist():
    counts = np.zeros((3, 7, 11), dtype=int)
    counts[:, 0, -1] = 1
    return dict(format="synthetic-wgs-distributions-v1",
                linkage=dict(transitions=counts.tolist(), snv_counts=[1]*12, non_snv=0),
                missingness=dict(quantile_edges=[0, .5, 1], weights=[.2, 1.8]))


def test_perfect_positive_phase_has_exact_margins_and_long_gap_resets():
    n = 5000
    chain = LocalLinkage(n, 7, "1", MissingnessModel(n, 7), _dist()["linkage"])
    rng = np.random.default_rng(117)
    def draw(pos):
        idx, value = chain.draw(pos, 2*n, 3000, True, rng)
        assert value.sum() == 3000
        v = np.zeros(n, dtype=int)
        v[idx] = value
        return v
    a, b, c = draw(1), draw(240), draw(1000000)
    assert np.array_equal(a, b)
    assert abs(np.corrcoef(a, c)[0, 1]) < .08
    assert chain.links == 1


def test_signed_phase_masks_and_counts():
    spec = _dist()["linkage"]
    spec["transitions"] = np.flip(np.array(spec["transitions"]), axis=2).tolist()
    chain = LocalLinkage(2000, 7, "1", MissingnessModel(2000, 7), spec)
    rng = np.random.default_rng(452)
    v = []
    for pos in (1, 201):
        i, x = chain.draw(pos, 3970, 1985, True, rng)
        assert np.all(np.diff(i) > 0)
        assert (x == 3).sum() == 15 and x[x < 3].sum() == 1985
        dosage = np.zeros(2000)
        dosage[i] = x
        v.append(dosage)
    valid = (v[0] < 3) & (v[1] < 3)
    assert np.corrcoef(v[0][valid], v[1][valid])[0, 1] < -.97


@pytest.mark.parametrize("key,bad", [("transitions", []), ("snv_counts", [0]*12),
                                     ("non_snv", -1), ("snv_counts", [float("nan")]*12)])
def test_invalid_calibration(key, bad, tmp_path):
    value = _dist()
    value["linkage"][key] = bad
    dest = tmp_path/"unsafe"
    with pytest.raises(ValueError):
        generate_simulated_data(dest, preset="small", distribution_profile=value)
    assert not dest.exists()


def test_reject_wrong_schema_and_empty_calibration():
    for data in [{}, dict(format="synthetic-wgs-distributions-v1"),
                 dict(_dist(), unexpected="x")]:
        with pytest.raises(ValueError):
            resolve_distribution_profile(data)


def test_scaled_positions_are_strict_and_mask_bounds_use_identical_positions(tmp_path):
    profile = small_profile()
    e = profile["chromosomes"][20]
    e["position_span"] = 50000
    path = tmp_path/"dist.json"
    path.write_text(json.dumps(_dist()))
    r = generate_simulated_data(tmp_path/"sample", calibration_profile=profile, chromosomes=[21],
                                distribution_profile=path, variant_scale=.5, cpu_threads=1)
    root = Path(r["prepared_directory"])
    with PortableMetadataReader(root/"chr21"/"metadata", root/"chr21") as md:
        pos = md.read_field("position")
        assert np.all(np.diff(pos) > 0)
        intervals = json.loads((root/"catalogs/chr21.promoters.json").read_text())
        assert intervals and all(left in pos and right in pos for _, left, right in intervals)
        jobs = json.loads((root/"catalogs/chr21.genes.json").read_text())["jobs"]
        for job in jobs:
            if job["kind"] == "coding":
                assert job["arguments"]["start"] in pos and job["arguments"]["end"] in pos
    binding = r["calibration"]["distribution"]
    assert binding["artificial_components"] == ["annotations"]
    assert binding["sha256"] == store.Container(root/"chr21").manifest["binding"]["distribution_sha256"]
    assert r["chromosome_reports"][0]["half_missing_calls"] == 0


def test_large_window_inventory_is_io_chunk_independent():
    m = 33031
    e = dict(name="3", variants=m, frequency_bins=[
        dict(count=m-3000, maf=.001, missing_rate=.03),
        dict(count=2000, maf=.3, missing_rate=.0),
        dict(count=1000, maf=.2, missing_rate=.001)])
    meta = _Metadata("3", m, np.empty((200, 2)), [], 452, 7*m, 2*m)
    def run(chunk):
        freq = _FrequencyStream([m-3000, 2000, 1000], [True, False, False], 50, 507)
        chain = LocalLinkage(200, 452, "3", MissingnessModel(200, 452))
        seq = list(_sampled_frames(e, freq, 200, 1000, 452, meta, chain, chunk))
        assert all(len(x[0]) == chunk for x in seq[:-1])
        return [np.concatenate(arrays) for arrays in zip(*seq)]
    first, second = run(167), run(1024)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(np.bincount(first[0]), [m-3000, 2000, 1000])
    assert np.all(first[1] % 2 == 0)
    assert np.all(np.diff(first[3]) > 0)
    assert not np.any(first[5] & (first[2] < .05*first[1]))


def test_stochastic_loss_of_all_singletons_does_not_publish_complete(tmp_path):
    profile = small_profile()
    profile["reference_n"] = 1000000
    profile["chromosomes"] = [dict(name="9", variants=1, masks=[],
        frequency_bins=[dict(count=1, maf=5e-7, missing_rate=0)])]
    root = tmp_path/"no_calls"
    with pytest.raises(ValueError, match="after sampling"):
        generate_simulated_data(root, n=128, calibration_profile=profile, seed=1729)
    assert not (root/"prepared"/"COMPLETE").exists()
    assert not (root/"simulation.json").exists()


def test_scaled_coordinates_and_substitutions_are_stable():
    i = np.arange(3245)
    p = _position(i, 3245, 2_000_000, 7, "2", 1_000_000)
    assert p[0] >= 1 and p[-1] <= 2_000_000 and np.all(np.diff(p) > 0)
    assert np.median(np.diff(p)) <= 3
    assert p[1024]-p[1023] > 50000
    a = alleles(i, 452, "2", None, 0)
    assert len(set(a)) == 13
    np.testing.assert_array_equal(a[20:64], alleles(i[20:64], 452, "2", None, 0))
    assert normalize_linkage(_dist()["linkage"]) == _dist()["linkage"]

def test_calibrated_generator_cross_chunk_and_report(tmp_path):
    profile = small_profile()
    distributions = _dist()
    reports = []
    for index, (chunk, threads) in enumerate([(37, 1), (151, 2)]):
        run = generate_simulated_data(tmp_path/str(index), n=800, chromosomes=[1, 2],
            calibration_profile=profile, distribution_profile=distributions,
            seed=27, cpu_threads=threads, chunk_size=chunk, memory_limit_gib=2)
        states = []
        for report in run["chromosome_reports"]:
            reader = store.Container(Path(run["prepared_directory"])/("chr"+report["chromosome"]))
            dosage = np.zeros((1024, 800), dtype=np.uint8)
            total_an = total_mac = 0
            for j in range(len(reader.index)):
                f = reader.read_frame(j)
                for i, (first, last) in enumerate(zip(f["offsets"], f["offsets"][1:])):
                    dosage[f["start"]+i, f["sample_index"][first:last]] = f["state"][first:last]
                total_an += int(f["called_alleles"].sum())
                total_mac += int((f["called_alleles"]-f["reference_alleles"]).sum())
            assert sum(report["generated_bin_minor_ac_sum"]) == total_mac
            assert sum(report["generated_bin_called_alleles_sum"]) == total_an
            assert report["genotype_model"] == "diploid-local-v2"
            assert report["linked_common_pairs"] > 0
            states.append(dosage)
        reports.append(states)
    for a, b in zip(*reports):
        np.testing.assert_array_equal(a, b)
