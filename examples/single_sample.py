"""Create or run one of the two full-reference configurations in the benchmark."""
import argparse
import json
import os
from pathlib import Path


def select_cpus(mode):
    """Use only the CPU set inherited from the job or taskset."""
    allowed = sorted(os.sched_getaffinity(0))
    if mode == "gpu":
        # 取每个物理核的一个逻辑线程，避免同一核上的两个线程争用。
        by_core = {}
        for cpu in allowed:
            topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
            by_core.setdefault(topology.read_text().strip(), cpu)
        allowed = list(by_core.values())
    count = 96 if mode == "gpu" else 32
    if len(allowed) < count:
        raise ValueError(f"The {mode} benchmark needs {count} assigned CPUs. "
                         "Use the Python API to choose a smaller configuration.")
    return allowed[:count]


def configuration(*, mode, sample_id, data, build, output, prefix, cpus, gpu_uuid=None):
    """Return JSON-compatible keyword arguments for single_subj_preprocessing."""
    ref = data / "ref"
    options = dict(
        read1=str(data / "reads/R1.fastq.gz"),
        read2=str(data / "reads/R2.fastq.gz"),
        reference_fasta=str(ref / "reference.fasta"),
        known_sites=[str(ref / f"{key}.vcf.gz") for key in ("dbsnp", "mills", "indels")],
        output_dir=str(output),
        sample_id=sample_id,
        conda_prefix=str(prefix),
        cpu_affinity=cpus,
        cpu_threads=len(cpus),
        aligner="bwa",
        fastp_threads=1,
        reference_validation_assets=str(build / "reference/assets.private.json"),
        qc_mode="shared",
    )
    if mode == "cpu":
        if gpu_uuid is not None:
            raise ValueError("The CPU comparison takes no GPU UUID")
        options.update(
            fastq_backend="cpu", pairhmm_backend="cpu", plink_backend="cpu",
            post_backend="original", bqsr_mode="original", bqsr_input="cram",
            qc_exit_fix=False, haplotypecaller_workers=1,
            host_memory_limit_gib=144, host_memory_reserve_gib=10,
        )
    elif mode == "gpu":
        if not gpu_uuid:
            raise ValueError("Set PROJECT_GPU_UUID to the assigned GPU UUID")
        options.update(
            gpu_uuid=gpu_uuid, gpu_memory_limit_gib=18,
            host_memory_limit_gib=320, host_memory_reserve_gib=12,
            fastq_backend="cuda", pairhmm_backend="cuda", plink_backend="cuda",
            post_backend="cuda", gpu_build_dir=str(build / "pairhmm"),
            native_cuda_dir=str(build / "native"),
            alignment_mode="seed_bulk", seed_retry=True,
            alignment_shards=2, sort_memory_gib=176, parallel_markdup=True,
            bqsr_mode="parallel", bqsr_input="bam",
            bqsr_build_dir=str(build / "bqsr"), bqsr_bam_readers=32,
            known_sites_index=str(build / "known_intervals"),
            stream_recalibration=True,
            hc_cuda_dir=str(build / "hc_cuda"), hc_cuda_mask=15,
            haplotypecaller_guard_assets=str(build / "hc_guard/assets.private.json"),
            haplotypecaller_workers=20, hc_replay=True, hc_pipeline=True,
        )
    else:
        raise ValueError("Expected cpu or gpu")
    return options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cpu", "gpu"))
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--data", type=Path, required=True, help="Contains reads/ and ref/")
    parser.add_argument("--build", type=Path, required=True, help="Prepared assets directory")
    parser.add_argument("--output", type=Path, required=True, help="Private output directory")
    parser.add_argument("--prefix", type=Path, default=os.environ.get("CONDA_PREFIX"))
    parser.add_argument("--write-config", type=Path, help="Only write a new JSON file")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.prefix:
        parser.error("Activate the preprocessing environment or pass --prefix")
    options = configuration(
        mode=args.mode, sample_id=args.sample_id,
        data=args.data.resolve(), build=args.build.resolve(), output=args.output.absolute(),
        prefix=args.prefix.resolve(), cpus=select_cpus(args.mode),
        gpu_uuid=os.environ.get("PROJECT_GPU_UUID") if args.mode == "gpu" else None,
    )
    os.umask(0o077)
    if args.resume:
        options["resume"] = True
    if args.write_config:
        with args.write_config.open("x", encoding="utf-8") as cfg:
            json.dump(options, cfg, indent=2)
            cfg.write("\n")
        return

    from fudan_wgs_toolkit import single_subj_preprocessing

    result = single_subj_preprocessing(**options)
    print(json.dumps(dict(status=result["status"], scope=result["scope"],
                          wall_seconds=result["total_wall_seconds"],
                          variants=result["scan"]["variants"],
                          gpu_used=result["actual_GPU_work"],
                          plink_checked=result["PLINK"]["all_hard_calls_verified"])))


if __name__ == "__main__":
    main()
