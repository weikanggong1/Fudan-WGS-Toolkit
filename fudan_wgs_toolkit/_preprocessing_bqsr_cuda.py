"""CUDA application of a GATK 4.2 BaseRecalibrator report to one BAM or CRAM.

The default ApplyBQSR settings preserve input qualities below 6, use the
read group's reported quality prior, and disable quantization. This module
does not train a report. See the GATK 4.2.0.0 RecalDatum, BQSRReadTransformer,
ContextCovariate and CycleCovariate methods for the statistical definition.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import time
from uuid import UUID


def _tables(path):
    """Parse GATKReport v1.x tables using their declared row counts."""
    with path.open(encoding="utf-8") as stream:
        if not stream.readline().startswith("#:GATKReport.v1."):
            raise ValueError("Expected a GATKReport v1.x recalibration table")
        for line in stream:
            if not line.strip():
                continue
            match = re.match(r"^#:GATKTable:(\d+):(\d+):", line)
            if not match:
                raise ValueError("Malformed GATKReport table dimensions")
            columns, count = map(int, match.groups())
            title = stream.readline().strip().split(":", 3)
            if title[:2] != ["#", "GATKTable"] or len(title) < 3:
                raise ValueError("Missing GATKReport table title")
            names = stream.readline().split()
            if columns != len(names) or len(set(names)) != columns:
                raise ValueError("Malformed GATKReport column header")
            yield title[2], None
            for _ in range(count):
                row = stream.readline().strip()
                fields = row.split(None, 1) if title[2] == "Arguments" else row.split()
                if len(fields) != columns:
                    raise ValueError("Malformed GATKReport row or whitespace in read group name")
                yield title[2], dict(zip(names, fields))


# The binomial normalizing term is identical for every candidate in a row.
_LOG_PROB = tuple((-q * math.log(10.) / 10., math.log1p(-10.**(-q / 10.)))
                  for q in range(1, 61))
_LOG_PRIOR = tuple(math.log(0.9 * math.exp(-2.*delta*delta)) for delta in range(20))


def _posterior(observations, errors, prior):
    """Discrete MAP estimate after the same one-success/one-error smoothing."""
    n = observations + 2
    k = int(errors * 100000. / 100000. + 0.5) + 1
    if n > 2147483646:
        k = int(k * (2147483646. / n) + 0.5)
        n = 2147483646
    best, score = 0, -math.inf
    for q, (logp, log1mp) in enumerate(_LOG_PROB, 1):
        delta = int(abs(q - prior))
        if delta < len(_LOG_PRIOR):
            current = _LOG_PRIOR[delta] + k*logp + (n-k)*log1mp
            if current > score:
                best, score = q, current
    if not best:
        raise ValueError("Unsupported conditional quality prior")
    return best


def _build_model(path, target):
    """Precompute conditional offsets only. CUDA finds covariates per base."""
    rows = {key: {} for key in ("RecalTable0", "RecalTable1", "RecalTable2")}
    seen = set()
    args = {}
    for table, row in _tables(path):
        if row is None:
            if table in seen:
                raise ValueError("Duplicate recalibration table")
            seen.add(table)
            continue
        if table == "Arguments":
            if row["Argument"] in args:
                raise ValueError("Duplicate BQSR argument")
            args[row["Argument"]] = row["Value"]
            continue
        if table == "Quantized":
            continue  # ApplyBQSR defaults to no quantization.
        if table not in rows or row["EventType"] not in {"M", "I", "D"}:
            raise ValueError("Unsupported BQSR event or table")
        if row["EventType"] != "M":
            continue
        group = row["ReadGroup"]
        obs, errors = int(row["Observations"]), float(row["Errors"])
        if not 0 <= errors <= obs < 2**63-2 or not group:
            raise ValueError("Invalid recalibration observations")
        if table == "RecalTable0":
            key = (group,)
            prior = float(row["EstimatedQReported"])
            if not 0 <= prior <= 60:
                raise ValueError("Expected a standard reported read-group prior in [0,60]")
        else:
            q = int(row["QualityScore"])
            if not 0 <= q <= 93:
                raise ValueError("Invalid reported quality")
            key = (group, q)
            if table == "RecalTable2":
                key += (row["CovariateName"], row["CovariateValue"])
            prior = None
        if key in rows[table]:
            raise ValueError("Duplicate recalibration row")
        rows[table][key] = (obs, errors, prior)
    if seen != set(rows) | {"Arguments", "Quantized"}:
        raise ValueError("Incomplete GATKReport")
    if (set(args["covariate"].split(",")) != {"ReadGroupCovariate", "QualityScoreCovariate",
                                            "ContextCovariate", "CycleCovariate"}
            or args.get("no_standard_covs", "false").lower() != "false"
            or args.get("binary_tag_name", "null") != "null"):
        raise ValueError("Only standard read group, quality, context and cycle covariates are supported")
    cycle = int(args["maximum_cycle_value"])
    context = int(args["mismatches_context_size"])
    low = int(args["low_quality_tail"])
    if not (1 <= cycle <= 4096 and 1 <= context <= 5 and 0 <= low < 6):
        raise ValueError("Expected cycles 1..4096, context size 1..5 and low quality tail 0..5")
    groups = {}
    stride = 1 + 2*cycle + 4**context
    if not rows["RecalTable0"] or len(rows["RecalTable0"])*94*stride > 128*2**20:
        raise ValueError("Missing substitution statistics or oversized model")
    lut = bytearray()
    for (group,), (obs, errors, prior) in rows["RecalTable0"].items():
        rg = _posterior(obs, errors, prior)
        offset = len(lut)
        groups[group] = (offset, rg, prior)
        lut.extend(bytes((rg,)) + bytes(stride-1))
        lut.extend(lut[offset:]*93)
    for (group, q), (obs, errors, _) in rows["RecalTable1"].items():
        offset, rg, prior = groups[group]
        lut[offset + q*stride] = _posterior(obs, errors, (rg-prior)+prior)
    for (group, q, name, val), (obs, errors, _) in rows["RecalTable2"].items():
        offset, rg, prior = groups[group]
        row = offset + q*stride
        base = lut[row]
        # Keep the floating-point evaluation order of the hierarchical prior.
        # Truncating the prior's distance to the next Phred bin is sensitive
        # even to tiny errors when the distance is nearly integral.
        shift = rg - prior
        score = _posterior(obs, errors, ((base - (shift+prior)) + shift) + prior)
        if name == "Cycle":
            value = int(val)
            if not 1 <= abs(value) <= cycle:
                raise ValueError("Invalid cycle")
            index = abs(value) + (cycle if value < 0 else 0)
        elif name == "Context":
            if len(val) != context or any(c not in "ACGT" for c in val):
                raise ValueError("Invalid context")
            index = 0
            for c in val:
                index = index*4 + "ACGT".index(c)
            index += 1 + 2*cycle
        else:
            raise ValueError("Unexpected BQSR covariate")
        lut[row + index] = (score-base) & 255
    with target.open("wb") as stream:
        stream.write(struct.pack("<5I", len(groups), cycle, context, low, len(lut)))
        for group in groups:
            encoded = group.encode("utf-8")
            stream.write(struct.pack("<I", len(encoded)))
            stream.write(encoded)
        stream.write(lut)
    return dict(read_groups=len(groups), maximum_cycle=cycle, context_size=context,
                low_quality_tail=low, model_bytes=len(lut), quantization_levels=0,
                preserve_qualities_below=6)


def _executable(prefix, toolkit, env):
    src = Path(__file__).with_suffix(".cu")
    nvcc = toolkit / "bin/nvcc"
    if not nvcc.is_file() or not (prefix/"lib/libhts.so").is_file():
        raise FileNotFoundError("CUDA BQSR requires nvcc and HTSlib 1.16 development files")
    command = [str(nvcc), "--cudadevrt=none", "--cudart=shared", "-O3", "-std=c++17",
               "-arch=compute_80", "-code=compute_80", "-I"+str(toolkit/"include"),
               "-I"+str(prefix/"include"), str(src), "-L"+str(toolkit/"lib"),
               "-L"+str(toolkit/"lib64"), "-L"+str(prefix/"lib"), "-lhts", "-lpthread"]
    for name in ("x86_64-conda-linux-gnu-g++", "g++"):
        if (toolkit/"bin"/name).is_file():
            command.extend(["-ccbin", str(toolkit/"bin"/name)])
            break
    cache = Path(tempfile.gettempdir()) / f"wgs-bqsr-{os.getuid()}"
    cache.mkdir(exist_ok=True, mode=0o700)
    if cache.is_symlink() or cache.stat().st_uid != os.getuid() or cache.stat().st_mode & 0o077:
        raise PermissionError("Unsafe CUDA BQSR build cache")
    deps = (nvcc, prefix/"include/htslib/sam.h", prefix/"include/htslib/hts.h", prefix/"lib/libhts.so")
    key = hashlib.sha256(src.read_bytes()+repr((command, [p.stat().st_mtime_ns for p in deps])).encode())
    exe = cache / key.hexdigest()
    if not exe.is_file():
        with tempfile.TemporaryDirectory(dir=cache) as build:
            binary = Path(build)/"apply"
            subprocess.run(command+["-o", str(binary)], env=env, check=True)
            os.chmod(binary, 0o700)
            os.replace(binary, exe)
    if exe.is_symlink() or exe.stat().st_uid != os.getuid() or exe.stat().st_mode & 0o077:
        raise PermissionError("Unsafe CUDA BQSR executable")
    return exe


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "reference", "recal-file", "output", "report", "prefix"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--cuda-prefix", type=Path)
    p.add_argument("--project-bwa-tags",action="store_true",help="Restore default CRAM tag visibility on toolkit-produced marked BAM")
    p.add_argument("--stream-bam",action="store_true",help="Parallelize tag normalization and write the BAM index inline")
    p.add_argument("--bwa-amb",type=Path,help="BWA .amb for a BAM generated with the matching pinned index")
    p.add_argument("--gpu-uuid", required=True)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--memory-mib", type=int, default=512)
    a = p.parse_args(argv)
    start = time.monotonic()
    if not 1 <= a.threads <= 256 or not 8 <= a.memory_mib <= 18432:
        p.error("Expected 1..256 threads and 8..18432 MiB of device workspace")
    if not a.gpu_uuid.startswith("GPU-") or len(a.gpu_uuid) != 40:
        p.error("Supply one full GPU UUID")
    uuid = "GPU-"+str(UUID(a.gpu_uuid[4:]))
    prefix, toolkit = [v.resolve(strict=True) for v in (a.prefix, a.cuda_prefix or a.prefix)]
    paths = [v.resolve(strict=True) for v in (a.input, a.reference, a.recal_file)]
    alignment, ref, table = paths
    paths.append(Path(str(ref)+".fai").resolve(strict=True))
    if a.bwa_amb is not None and not a.project_bwa_tags:
        p.error("--bwa-amb requires --project-bwa-tags")
    targets = (a.output.absolute(), a.report.absolute())
    if a.bwa_amb is not None:paths.append(a.bwa_amb.resolve(strict=True))
    if a.stream_bam:
        if a.bwa_amb is None or a.threads<8:p.error("--stream-bam requires an ambiguity mask and 8+ threads")
        targets=(*targets,Path(str(targets[0])+".bai"))
    if len(set(paths + [v.resolve() for v in targets])) != len(paths)+len(targets):
        p.error("Expected distinct input, reference, table and output paths")
    if any(v.is_symlink() or v.exists() for v in targets):
        p.error("Output BAM or audit already exists")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
    env["PATH"] = os.pathsep.join((str(toolkit/"bin"), str(toolkit/"nvvm/bin"), env.get("PATH","")))
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(toolkit/"lib"), str(toolkit/"lib64"),
                                                          str(prefix/"lib"), env.get("LD_LIBRARY_PATH"))))
    exe = _executable(prefix, toolkit, env)
    for path in targets:
        path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    with (tempfile.TemporaryDirectory(dir=targets[0].parent) as wd,
          tempfile.TemporaryDirectory(dir=targets[1].parent) as aux):
        model, bam, report = Path(wd)/"model.bin", Path(wd)/"out.bam", Path(aux)/"audit.json"
        model_settings = _build_model(table, model)
        ready = time.monotonic()
        proc = subprocess.run([exe, alignment, ref, model, bam, str(a.threads),
                               str(a.memory_mib), uuid, *(["project-bwa-tags"] if a.project_bwa_tags else []),
                               *([str(a.bwa_amb.resolve(strict=True))] if a.bwa_amb is not None else []),
                               *(["stream-bam"] if a.stream_bam else [])], env=env, check=True,
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True)
        audit = json.loads(proc.stdout)
        if (audit["gpu_uuid"] != uuid or audit["gpu_reads"] <= 0
                or audit["kernel_launches"] <= 0 or audit["gpu_bases"] < audit["gpu_reads"]
                or not 0 <= audit["changed_bases"] <= audit["recalibrated_bases"] <= audit["gpu_bases"]
                or not 0 < audit["device_workspace_bytes"] <= a.memory_mib*2**20
                or bam.stat().st_size == 0):
            raise RuntimeError("Invalid CUDA recalibration receipt")
        bai=Path(str(bam)+".bai")
        if audit.get("inline_bai") is not a.stream_bam:
            raise RuntimeError("Unexpected CUDA BAM stream mode")
        if a.stream_bam:
            with bai.open("rb") as f:
                if f.read(4)!=b"BAI\x01":raise RuntimeError("Missing BAM index")
        audit.update(model_settings, project_bwa_tags=a.project_bwa_tags, threads=a.threads, setup_seconds=ready-start,
                     executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                     source_sha256=hashlib.sha256(Path(__file__).with_suffix(".cu").read_bytes()).hexdigest(),
                     recal_file_sha256=hashlib.sha256(table.read_bytes()).hexdigest(),
                     total_seconds=time.monotonic()-start)
        report.write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n")
        for src, dst in zip((bam, report, bai) if a.stream_bam else (bam, report), targets):
            os.chmod(src, 0o600)
            os.replace(src, dst)


if __name__ == "__main__":
    main()
