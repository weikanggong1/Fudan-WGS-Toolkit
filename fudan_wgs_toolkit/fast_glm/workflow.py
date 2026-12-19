"""Chromosome scans with resumable, authenticated per-batch results."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import partial
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import blocks, design
from .fast_engine import require
from .blocks import _log as log
from .fast_io import digest, publish_genes, write_json
from .gene_stream import gene_chunks, GenePipeline
from .mask_limits import validate_limits


def _hash(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _read(path):
    return json.loads(path.read_bytes())


def _code():
    src = Path(__file__).resolve().parents[1]
    paths = list(Path(__file__).resolve().parent.glob("*")) + list(
        (src / "cache_runtime").glob("*.py")
    )
    paths.extend(src / k for k in ("identity.py", "masks.py", "rint.py", "_reference_weights.py"))
    return _hash(
        {
            p.relative_to(src).as_posix(): digest(p)
            for p in paths
            if p.suffix in (".py", ".cpp", ".cu")
        }
    )


@contextmanager
def _exclusive(out):
    import fcntl

    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (out / ".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _verify(path, run):
    rec = _read(path / "done.json")
    require(
        rec["run"] == run and rec["complete"] and rec["tile"] == "/".join(path.parts[-3:]),
        "wrong block binding",
    )
    for name, h in rec["files"].items():
        require(Path(name).name == name and digest(path / name) == h, "block file changed: " + name)
    required = (
        {"axis.json", "genes.csv.gz"}
        if "omnibus" in rec["tests"]
        else {"axis.json", "variants.csv.gz", "single.csv.gz", "single.npy"}
    )
    require(set(rec["files"]) == required, "incomplete block receipt")
    return rec


def _commit(token, counts, **extra):
    path, run, axis = token
    write_json(path / "axis.json", axis)
    files = (
        {"axis.json", "genes.csv.gz"}
        if "omnibus" in counts
        else {"axis.json", "single.npy", "variants.csv.gz", "single.csv.gz"}
    )
    write_json(
        path / "done.json",
        dict(
            complete=True,
            run=run,
            tile="/".join(path.parts[-3:]),
            tests=counts,
            files={k: digest(path / k) for k in sorted(files)},
            **extra,
        ),
    )
    log("saved", path.parent.name, path.name, counts.get("omnibus", counts.get("tests")))


def _publish(token, block, model, merged, raw, stats):
    skipped = stats["skipped_indices"]
    counts = publish_genes(token[0], block, model, merged, raw, skipped=skipped)
    reasons = []
    for i in skipped:
        why = (
            "timeout"
            if i in stats.get("timed_out", [])
            else "unconverged" if i in stats.get("unconverged", []) else "dependent_missense"
        )
        reasons.append(
            dict(index=i, reason=why, mask_id=block.jobs[i]["id"], variants=block.jobs[i]["m"])
        )
    _commit(token, counts, skipped=reasons, diagnostics=stats)


def _guard(token, event):
    write_json(token[0] / ("guard_%04d.json" % event["index"]), event)
    log(token[0].name, event)


def _model(batch):
    return batch.model


def _token(home, run, group, number, kind, batch, idx, paths):
    path = home / f"{kind}_{group:03d}_{number:06d}" / f"{batch.family}_{idx:04d}"
    paths.append(path)
    if (path / "done.json").is_file():
        _verify(path, run)
        saved = _read(path / "axis.json")
        for field in (
            "sample_axis_sha256",
            "family",
            "indices",
            "traits",
            "n",
            "design",
            "imputed",
        ):
            require(saved[field] == batch.axis[field], "checkpoint trait axis changed")
        return None
    path.mkdir(mode=0o700, exist_ok=True, parents=True)
    return path, run, batch.axis


def _gene_blocks(a, groups, home, run, paths, settings, device, threads):
    lanes = dict(continuous_threads=max(1, threads * 3 // 4), binary_threads=max(1, threads // 4))
    serial = [0] * len(groups)
    with GenePipeline(
        device=device, skip_unconverged=True, **lanes, **settings["scanner"]
    ) as pipeline:
        for i, block in blocks.iter_blocks(a, [g[0] for g in groups], threads):
            chunks = list(gene_chunks(block, settings["mask_batch"]))
            tasks = {"binary": [], "continuous": []}
            for j, batch in enumerate(groups[i][1]):
                pending = []
                for k, chunk in enumerate(chunks, serial[i]):
                    token = _token(home, run, i, k, "gene", batch, j, paths)
                    if token:
                        pending.append((token, chunk))
                if pending:
                    tasks[batch.family].append((partial(_model, batch), pending))
            serial[i] += len(chunks)
            for family, queue in tasks.items():
                if queue:
                    pipeline.submit(family, queue, _publish, on_mask=_guard)
    return serial


def _single_blocks(a, groups, home, run, paths, settings, threads):
    from .single import run_single

    serial = [0] * len(groups)
    for i, block in blocks.iter_blocks(a, [g[0] for g in groups], threads, single=True):
        for j, batch in enumerate(groups[i][1]):
            token = _token(home, run, i, serial[i], "single", batch, j, paths)
            if token:
                counts = run_single(
                    block,
                    batch.model,
                    token[0],
                    threads=threads,
                    spa_batch=settings["scanner"]["spa_batch"],
                )
                _commit(token, counts)
        serial[i] += 1
    return serial


def _finish(home, run, paths):
    result = dict(complete=True, run=run, tiles={}, families={})
    for path in paths:
        receipt = _verify(path, run)
        result["tiles"][str(path.relative_to(home))] = digest(path / "done.json")
        family = _read(path / "axis.json")["family"]
        group = result["families"].setdefault(
            family, dict(genes=0, skipped=0, single=0, spa_failed=0, zero_variance=0)
        )
        t = receipt["tests"]
        group["genes"] += t.get("omnibus", 0)
        group["skipped"] += t.get("skipped_omnibus", 0)
        group["single"] += t.get("valid_tests", 0)
        group["spa_failed"] += t.get("spa_failed", 0)
        group["zero_variance"] += t.get("zero_variance", 0)
    return result


def run_fast_wgs(
    prepared_directory,
    covariate_csv,
    output_directory,
    *,
    continuous_csv=None,
    binary_csv=None,
    continuous_traits=None,
    binary_traits=None,
    covariates_by_trait=None,
    chromosome=None,
    analysis="gene",
    continuous_missing="mean",
    device=0,
    threads=16,
    continuous_batch=299,
    binary_batch=96,
    mask_batch=256,
    spa_batch=768,
    eigen_cpu_max=2048,
    timeout_min_variants=20000,
    mask_timeout_s=900,
    resume=False,
):
    """Run multi-trait analysis on all prepared autosomes or an explicit subset."""
    prepared = Path(prepared_directory).resolve()
    out = Path(output_directory).resolve()
    require(
        not out.is_relative_to(prepared) and not prepared.is_relative_to(out),
        "use separate input and output directories",
    )
    ds = blocks.dataset(prepared)
    require(
        analysis in ("gene", "single", "both") and (analysis == "single" or ds["gene_based"]),
        "gene analysis requires functional annotation during preparation",
    )
    require(type(device) is int and device >= 0, "device must be a visible CUDA ordinal")
    require(continuous_missing in ("mean", "drop"), "invalid missing phenotype policy")
    validate_limits(timeout_min_variants, mask_timeout_s)
    require(
        all(
            type(x) is int and x > 0
            for x in (threads, continuous_batch, binary_batch, mask_batch, spa_batch)
        )
        and spa_batch <= 8192
        and eigen_cpu_max >= 0,
        "invalid batch or thread count",
    )
    available = [int(x["name"]) for x in ds["chromosomes"]]
    chroms = (
        available
        if chromosome is None
        else (
            [int(chromosome)] if isinstance(chromosome, (str, int)) else list(map(int, chromosome))
        )
    )
    require(
        chroms and len(set(chroms)) == len(chroms) and set(chroms) <= set(available),
        "invalid chromosome list",
    )
    paths = {"covariates": Path(covariate_csv)}
    columns = {}
    for family, csv, names in [
        ("continuous", continuous_csv, continuous_traits),
        ("binary", binary_csv, binary_traits),
    ]:
        if csv is not None:
            paths[family] = Path(csv)
            columns[family] = (
                list(names)
                if names is not None and not isinstance(names, str)
                else ([names] if names else None)
            )
        elif names is not None:
            raise ValueError("phenotype selection needs its CSV")
    require(len(paths) > 1, "supply at least one phenotype CSV")
    scanner = dict(
        spa_batch=spa_batch,
        eigen_cpu_max=eigen_cpu_max,
        timeout_min_variants=timeout_min_variants,
        mask_timeout_s=mask_timeout_s,
    )
    settings = dict(
        scanner=scanner,
        chromosomes=chroms,
        analysis=analysis,
        columns=columns,
        continuous_batch=continuous_batch,
        binary_batch=binary_batch,
        mask_batch=mask_batch,
        continuous_missing=continuous_missing,
        covariates_by_trait=covariates_by_trait or {},
    )
    plan = dict(
        dataset=digest(prepared / "dataset.json"),
        code=_code(),
        settings=settings,
        inputs={k: digest(v) for k, v in paths.items()},
    )
    run = _hash(plan)
    started = time.monotonic()
    with _exclusive(out), threadpool_limits(1), torch.cuda.device(device), torch.inference_mode():
        spec = out / "plan.json"
        if spec.exists():
            require(
                resume and _hash(_read(spec)) == run,
                "existing output requires resume and identical inputs/settings/code",
            )
        else:
            require(
                not any(p.name != ".lock" for p in out.iterdir()), "use a fresh output directory"
            )
            write_json(spec, plan)
        tables = design.inputs(paths, columns, settings["covariates_by_trait"])
        require(
            plan["inputs"] == {k: digest(v) for k, v in paths.items()},
            "input changed while reading",
        )
        summary = dict(run=run, chromosomes={}, complete=False)
        last_axis = groups = None
        for chrom in chroms:
            home = out / f"chr{chrom:02d}"
            home.mkdir(mode=0o700, exist_ok=True)
            finish = home / "complete.json"
            if finish.exists():
                info = _read(finish)
                require(info["complete"] and info["run"] == run, "wrong chromosome binding")
                for name, h in info["tiles"].items():
                    require(
                        not Path(name).is_absolute() and ".." not in Path(name).parts,
                        "invalid checkpoint path",
                    )
                    require(digest(home / name / "done.json") == h, "modified block receipt")
                    _verify(home / name, run)
                log("verified completed chromosome", chrom)
            else:
                paths_out = []
                with blocks.chromosome(prepared, ds, chrom) as a:
                    if last_axis is None or not np.array_equal(last_axis, a.pairs):
                        groups = None
                        groups = design.models(a.pairs, tables, settings, "cuda")
                        last_axis = a.pairs.copy()
                    log("chr", chrom, "cohort sizes", [len(g[0]) for g in groups])
                    counts = {}
                    if analysis != "single":
                        counts["gene_blocks"] = _gene_blocks(
                            a, groups, home, run, paths_out, settings, device, threads
                        )
                    if analysis != "gene":
                        counts["single_blocks"] = _single_blocks(
                            a, groups, home, run, paths_out, settings, threads
                        )
                    info = _finish(home, run, paths_out)
                    info.update(counts)
                    info["group_sizes"] = [len(rows) for rows, _ in groups]
                    if any(0 in sizes for sizes in counts.values()):
                        log("no eligible variants in one or more groups", counts)
                write_json(finish, info)
            summary["chromosomes"][str(chrom)] = {k: v for k, v in info.items() if k != "tiles"}
        summary.update(complete=True, elapsed_s=time.monotonic() - started)
        write_json(out / "complete.json", summary)
        return summary


def main():
    parser = argparse.ArgumentParser(
        description="Multi-trait genetic association from prepared PLINK data"
    )
    for name in [
        "prepared_directory",
        "covariate_csv",
        "output_directory",
        "continuous_csv",
        "binary_csv",
    ]:
        parser.add_argument(
            "--" + name.replace("_", "-"),
            required=name in ("prepared_directory", "covariate_csv", "output_directory"),
        )
    for name in ["continuous", "binary"]:
        parser.add_argument("--" + name + "-traits", nargs="+")
    parser.add_argument("--chromosome", nargs="+", type=int)
    parser.add_argument("--analysis", choices=("gene", "single", "both"), default="gene")
    parser.add_argument("--continuous-missing", choices=("mean", "drop"), default="mean")
    parser.add_argument("--covariates-by-trait", type=lambda fn: _read(Path(fn)))
    for name, default in [
        ("device", 0),
        ("threads", 16),
        ("continuous_batch", 299),
        ("binary_batch", 96),
        ("mask_batch", 256),
        ("spa_batch", 768),
        ("eigen_cpu_max", 2048),
        ("timeout_min_variants", 20000),
    ]:
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    parser.add_argument("--mask-timeout-s", type=float, default=900)
    parser.add_argument("--resume", action="store_true")
    print(json.dumps(run_fast_wgs(**vars(parser.parse_args())), indent=2))
