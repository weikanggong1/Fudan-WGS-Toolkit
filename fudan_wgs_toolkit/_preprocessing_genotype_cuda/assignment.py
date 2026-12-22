"""Build a temporary GATK call adapter for CUDA-scored biallelic variants.

Only the precomputed genotype (dosage, GQ) replaces GATK's final subsetting
operation when reference order, alleles and merged PLs agree. Posterior site
selection, annotations and nonmatching calls retain the original engine.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

_ENTRYPOINT = 'org.fudan.wgs.genotype.GpuAssignment'


def assign(*, prefix, work, reference, output, threads, n_calls, env):
    """Run on the private 0.g.vcf + 0.calls produced by screen.cu."""
    jars = list((prefix/'share').glob('*/gatk-package-4.2.0.0-local.jar'))
    if len(jars) != 1:
        raise ValueError('Exactly one GATK 4.2.0.0 jar required')
    jar = jars[0]
    src = Path(__file__).with_name('GpuAssignment.java')
    classes = work/'classes'
    classes.mkdir(mode=0o700)
    subprocess.run([str(prefix/'bin/javac'), '-proc:none', '-source', '8', '-target', '8',
                    '-cp', str(jar), '-d', str(classes), str(src)], check=True, env=env)
    java = [str(prefix/'bin/java'), '-Xmx4g', f'-XX:ActiveProcessorCount={threads}',
            '-XX:ParallelGCThreads=1', f'-Djava.io.tmpdir={work}',
            '-Dsamjdk.use_async_io_read_samtools=false',
            '-Dsamjdk.use_async_io_write_samtools=true',
            '-Dsamjdk.use_async_io_write_tribble=false', '-Dsamjdk.compression_level=2',
            '-cp', f'{classes}:{jar}', _ENTRYPOINT]
    subprocess.run([*java, '--prepare', str(jar), str(classes)], check=True, env=env)
    subprocess.run([*java, str(work), str(reference), str(work/'0.g.vcf'), str(output)],
                   check=True, env=env)
    counts = json.loads((work/'assigned.json').read_bytes())
    if (counts['gpu_calls'] != n_calls or not 0 <= counts['assigned'] <= n_calls
            or counts['fallback'] < 0
            or counts['snps']+counts['mnps']+counts['indels'] != counts['assigned']):
        raise ValueError('Invalid GPU genotype assignment accounting')
    counts['adapter_sha256'] = hashlib.sha256(src.read_bytes()).hexdigest()
    return counts
