"""Opt-in gene routing on artificial metadata and the real batched reader."""
from contextlib import contextmanager
from pathlib import Path
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fudan_wgs_toolkit import phewas_run
from fudan_wgs_toolkit.masks import association_weights
from fudan_wgs_toolkit.phewas_runtime import runtime
from fudan_wgs_toolkit.phewas_runtime.shared_state import SharedStateBroker
from test_phewas_batched_runtime import Repository, descriptor, model_for
from test_phewas_public_options import api_inputs
from test_phewas_shared_state import MetadataReader, make_cache


@pytest.mark.parametrize("method", ["full", "fastskat", "liu"])
def test_configuration_roundtrip_and_resume(api_inputs, monkeypatch, method):
    monkeypatch.setattr(phewas_run, "_implementation_sha256", lambda: "same-source")
    cache = api_inputs["cache_directory"]
    baseline = phewas_run.build_configuration(cache, long_mask_method=method)
    assert baseline["analysis_options"]["variant_type"] == "SNV"
    options = dict(gene_variant_type="phewas", long_mask_method=method)
    expected = phewas_run.build_configuration(cache, **options)
    assert expected["chromosomes"] == baseline["chromosomes"]
    jobs = expected["chromosomes"][0]["jobs"]
    assert {job["kind"] for job in jobs} == {"individual", "coding", "noncoding", "ncrna"}
    assert all(job["arguments"]["variant_type"] == "variant" for job in jobs if job["kind"] == "individual")
    assert next(j for j in jobs if j["kind"] == "coding")["arguments"]["include_ptv"]
    plan = phewas_run.prepare_phewas_run(**api_inputs, **options)
    persisted = json.loads((api_inputs["output_directory"]/"plan.private.json").read_text())
    assert persisted["configuration"] == expected == plan["configuration"]
    assert expected["analysis_options"]["variant_type"] == "phewas"
    resumed = phewas_run.prepare_phewas_run(**api_inputs, resume=True, **options)
    assert resumed["configuration"] == expected
    with pytest.raises(ValueError, match="resume plan"):
        phewas_run.prepare_phewas_run(**api_inputs, resume=True, long_mask_method=method)


@pytest.mark.parametrize("binary", [False, True])
def test_prepared_public_entry_preserves_mixed_policy(tmp_path, monkeypatch, binary):
    from fudan_wgs_toolkit import prepared_association, run
    from fudan_wgs_toolkit.continuous_run import run_WGS_continuous
    from test_continuous_prepared import continuous_fixture, cpu_single_control
    from test_prepared_association import fixture
    root, phenotype, covariate, _ = (fixture if binary else continuous_fixture)(tmp_path)
    cpu_single_control(monkeypatch)
    output = tmp_path/"result"
    reached = []

    def before_fitting(plan, *args, **kwargs):
        reached.append(plan)
        raise RuntimeError("prepared dispatch reached")

    monkeypatch.setattr(prepared_association, "_fit_models", before_fitting)
    api = run.run_WGS_all_binanry if binary else run_WGS_continuous
    with pytest.raises(RuntimeError, match="prepared dispatch reached"):
        api(phenotype, covariate, root, output_directory=output, device=["cuda:0"],
            analyses=("individual",), chromosomes=[21], cpu_threads=1, grm="none",
            gene_variant_type="phewas", single_mac_cutoff=1)
    saved = json.loads((output/"plan.private.json").read_text())
    assert saved["configuration"] == reached[0]["configuration"]
    assert saved["configuration"]["analysis_options"]["variant_type"] == "phewas"
    assert all(j["arguments"]["variant_type"] == "variant"
               for c in saved["configuration"]["chromosomes"] for j in c["jobs"])


@pytest.mark.parametrize("mode", ["SNV", "Indel", "variant"])
def test_existing_modes_are_uniform(mode):
    c = dict(analysis_options=dict(variant_type=mode), annotation_names=["A"])
    profiles = runtime._job_profiles(c, c["analysis_options"])
    assert all(opt.variant_type == mode and conf is c for opt, conf in profiles.values())
    assert len({id(opt) for opt, _ in profiles.values()}) == 1


def test_partial_annotations_are_allowed_only_for_snv_gene_jobs(monkeypatch, tmp_path):
    from fudan_wgs_toolkit.cache_runtime import portable
    from fudan_wgs_toolkit.run import _annotation_coverage
    from test_identity_public_run import PositionMetadata

    class Partial(PositionMetadata):
        manifest = {"annotation_coverage": dict(n_variants=2, matched_variants=1,
            missing_snv=0, missing_non_snv=1, allow_missing_non_snv=True)}

        def read_field(self, name):
            return np.array([True, False]) if name == "annotation_available" else super().read_field(name)

    monkeypatch.setattr(portable, "PortableMetadataReader", Partial)
    entry = dict(metadata_directory=tmp_path, container_directory=tmp_path)
    _annotation_coverage(entry, gene_variant_type="phewas", analyses=("individual", "noncoding", "ncrna"))
    with pytest.raises(ValueError, match="requires complete"):
        _annotation_coverage(entry, gene_variant_type="phewas", analyses=("coding", "ncrna"))


class Metadata(MetadataReader):
    def __init__(self):
        super().__init__(512, 9)
        self.values = {
            "position": np.arange(1, 10),
            "qc": ["PASS"]*9, "chromosome": ["21"]*9, "variant.id": np.arange(9),
            "GENCODE.Category": ["exonic"]*3 + ["UTR3"]*3 + ["ncRNA_exonic"]*3,
            "GENCODE.EXONIC.Category": ["stopgain", "frameshift deletion", "stoploss"] + [""]*6,
            "MetaSVM": [""]*9, "GENCODE.Info": ["A"]*9,
            "CADD": np.arange(1., 10.), "aPC.LocalDiversity": np.arange(2., 11.),
        }
        self.weight_rows = []

    def read_field(self, name, indices=None):
        x = np.asarray(self.values[name])
        if name in ("CADD", "aPC.LocalDiversity"):
            self.weight_rows.append(np.asarray(indices))
        return x if indices is None else x[indices]

    def read_ref_alt(self, rows):
        return np.array(["A"]*9)[rows], np.array(["C", "AT", "G"]*3)[rows]


def config(method="full"):
    names = ["CADD", "aPC.LocalDiversity"]
    fields = ["GENCODE.Category", "GENCODE.EXONIC.Category", "MetaSVM", "GENCODE.Info", *names]
    return dict(analysis_options=dict(variant_type="phewas", long_mask_threshold=1,
            long_mask_method=method, wrapper_semantics="base", annotation_block_size=2),
        annotation_catalog={x:x for x in fields}, annotation_names=names, qc_path="qc")


def states():
    g = np.zeros((9, 512), dtype=np.uint8)
    g[np.arange(9), np.arange(9)] = 1
    return g


@pytest.mark.parametrize("method", ["full", "fastskat", "liu"])
def test_mixed_mask_selection_index_and_weight_preparation(tmp_path, method):
    c = config(method)
    c["_resolved_annotation_catalog"] = c["annotation_catalog"]
    frozen = copy.deepcopy(c)
    profiles = runtime._job_profiles(c, c["analysis_options"])
    assert profiles["noncoding"] is profiles["ncrna"]
    assert profiles["coding"][0].variant_type == "variant"
    assert profiles["noncoding"][0].variant_type == "SNV"
    metadata = Metadata()
    with SharedStateBroker(metadata, make_cache(tmp_path/"cache", states()), device="cpu") as broker:
        with broker.reader_view(np.arange(512)) as view:
            model = model_for(view._axis.samples)

            def make(kind, structural=None):
                settings, effective = profiles[kind]
                assert settings.long_mask_method == method and settings.long_mask_threshold == 1
                return runtime._thin_pipeline(view, model, view._axis.samples, settings, effective, structural)

            coding = make("coding")
            snv = make("noncoding")
            rna = make("ncrna", snv)
            assert coding._annotation_indexes is not snv._annotation_indexes
            assert rna._annotation_indexes is snv._annotation_indexes
            selected = []

            def capture(sets):
                selected.extend(sets)
                return [[None] for _ in sets]

            coding._run_mask_sets = capture
            coding.coding("21", "A", 1, 3, category="ptv", include_ptv=True)
            assert [list(x) for x in selected] == [[0, 1, 2]]
            unweighted = runtime._prepare_shared_gene(coding, selected[0], broker)
            assert metadata.weight_rows == []
            assert unweighted["annotations"].shape == (3, 0) and unweighted["names"] == []
            weights = association_weights(unweighted["maf"], unweighted["annotations"])
            assert all(w.shape == (3, 2) for w in weights.values())
            index = snv.prepare_annotation_index("21", categories=["UTR"], include_ncrna=True)
            assert index.variant_type == "SNV" and ("21", "SNV") in snv._annotation_indexes
            for pipeline, category, expected in [(snv, "UTR", [3,5]), (rna, "ncRNA", [6,8])]:
                rows = index.indices("A", category)
                assert rows.tolist() == expected
                ready = runtime._prepare_shared_gene(pipeline, rows, broker)
                assert ready["names"] == ["CADD", "aPC.LocalDiversity", "aPC.LocalDiversity(-)"]
                assert ready["annotations"].shape == (2, 3)
                assert association_weights(ready["maf"], ready["annotations"])["B"].shape == (2, 8)
            assert metadata.weight_rows and all(not set(r).intersection([1,4,7]) for r in metadata.weight_rows)
    assert c == frozen


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native TF32 dispatch requires CUDA")
@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("threshold", [1, 5000])
@pytest.mark.parametrize("exclude", [False, True])
def test_cuda_dispatch_switches_back_and_forth(tmp_path, binary, threshold, exclude):
    c = config()
    c["analysis_options"]["long_mask_threshold"] = threshold
    jobs = [dict(kind="coding", arguments=dict(gene_name="A", start=1, end=3, category="ptv", include_ptv=True)),
            dict(kind="noncoding", arguments=dict(gene_name="A", category="UTR")),
            dict(kind="ncrna", arguments=dict(gene_name="A"))]
    c["chromosomes"] = [dict(name="21", jobs=[*jobs, jobs[0]])]
    if exclude:
        import hashlib
        path = tmp_path / "drop.npy"
        np.save(path, np.array([1], dtype="<i8"))
        c["chromosomes"][0]["excluded_variant_rows"] = dict(
            file=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    frozen = copy.deepcopy(c)
    rows = np.arange(512)
    metadata = Metadata()
    if binary:
        from fudan_wgs_toolkit.phewas_models import prepare_phewas_model
        x = np.column_stack((np.ones(len(rows)), np.linspace(-1., 1., len(rows))))
        rng = np.random.default_rng(11)
        models = [prepare_phewas_model(rng.binomial(1, .25, len(rows)).astype(float),
                  metadata.sample_ids(), x, family="binomial", device="cuda:0",
                  association_mode="tf32", use_spa=True) for _ in range(2)]
        repo = Repository([descriptor(j, rows, "binomial") for j in range(2)],
                          [m.model for m in models])

        @contextmanager
        def spa(index, device):
            yield models[index].spa_model

        repo.acquire_spa = spa
    else:
        repo = Repository([descriptor(j, rows) for j in range(2)],
                          [model_for(rows, 1.+j/5, "cuda:0") for j in range(2)])

    @contextmanager
    def factory(*args):
        container = make_cache(tmp_path/"cache", states())
        try:
            yield dict(metadata=metadata, container=container)
        finally:
            container.close()

    saved = []
    writer = SimpleNamespace(write=lambda *args, **kw: saved.append(args), finish=lambda: {})
    report = runtime.run_batched_configuration(c, model_repository=repo, reader_factory=factory,
        writer=writer, device="cuda:0", memory_limit_gib=2., cpu_threads=1, trait_batch_size=2)
    assert c == frozen
    assert report["association_rows"] == dict(individual=0, coding=4, noncoding=2, ncrna=2)
    for kind, _, _, records in saved:
        record, = records
        assert record["#SNV"] == (3 if kind=="coding" and not exclude else 2)
        assert ("Burden(1,25)-CADD" in record) == (kind!="coding")
        assert "Burden(1,25)" in record and "Burden(1,1)" in record

def test_exclusions_bound_to_cache(api_inputs, tmp_path, monkeypatch):
    import hashlib
    from fudan_wgs_toolkit.phewas_qc import filtered_labels
    data = phewas_run._dataset(None)
    root, _, _, entries, _ = data
    entry = entries[0]
    f = root / "rows.npy"
    meta = Path(entry['container_directory']) / 'manifest.json'
    meta.write_text('{"m":9}')
    np.save(f, np.array([0, 3], dtype="<i8"))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    entry["excluded_variant_rows"] = dict(file=f.name, sha256=sha(f), genotype_manifest_sha256=sha(meta))
    conf = phewas_run.build_configuration(root, gene_variant_type="phewas")
    bound = conf["chromosomes"][0]["excluded_variant_rows"]
    labels = np.array(["PASS"] * 9)
    assert np.flatnonzero(filtered_labels(labels, bound) != "PASS").tolist() == [0, 3]
    assert np.all(labels == "PASS")
    np.save(f, np.array([4, 3], dtype="<i8"))
    with pytest.raises(ValueError, match="checksum"):
        filtered_labels(labels, bound)
    for vals in ([0, 0], [4, 3], [-1], [9]):
        np.save(f, np.array(vals, dtype="<i8"))
        entry["excluded_variant_rows"]["sha256"] = sha(f)
        with pytest.raises(ValueError, match="sorted unique"):
            phewas_run.build_configuration(root)
    meta.write_text('{"m":11}')
    with pytest.raises(ValueError, match="another genotype"):
        phewas_run.build_configuration(root)
