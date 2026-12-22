"""Single pass BAM metrics. Subprocess entry point works from source or wheel."""
from pathlib import Path
import sys


def qc_argv(*, prefix, reference, bam, wgs, qc, threads, tmpdir, gpu_uuid, report, nvcc,
            gpu_bytes):
    return list(map(str, [sys.executable, '-B', Path(__file__).with_name('run.py'),
        '--prefix', prefix, '--reference', reference, '--bam', bam, '--wgs', wgs,
        '--qc', qc, '--threads', threads, '--tmpdir', tmpdir, '--gpu-uuid', gpu_uuid,
        '--report', report, '--nvcc', nvcc, '--gpu-bytes', gpu_bytes]))
