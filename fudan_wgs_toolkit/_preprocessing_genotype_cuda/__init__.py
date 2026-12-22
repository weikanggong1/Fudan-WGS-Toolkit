"""Single-sample, variants-only GVCF genotyping with a CUDA reference-block screen.

The accelerator recognizes canonical HaplotypeCaller blocks and computes
diploid PL calls for unambiguous biallelic sequence candidates. With --assign,
the pinned GATK engine consumes these calls directly for supported variants.
One ordered engine retains site posteriors, annotation, fallback genotypes
and the seeded QualByDepth random draw sequence.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time


def genotype_argv(*, prefix, reference, gvcf, output, threads, tmpdir, gpu_uuid,
                  report, workers=1, nvcc=None, assign=False):
    """Build a shell-free command. Output is a VCF.gz, .tbi and private JSON."""
    cmd = [sys.executable, '-B', str(Path(__file__).resolve()),
           '--prefix', str(prefix), '--reference', str(reference), '--gvcf', str(gvcf),
           '--output', str(output), '--threads', str(threads), '--tmpdir', str(tmpdir),
           '--gpu-uuid', str(gpu_uuid), '--report', str(report), '--workers', str(workers)]
    if nvcc is not None:
        cmd.extend(['--nvcc', str(nvcc)])
    if assign:
        cmd.append('--assign')
    return cmd


def _sha(p):
    h = hashlib.sha256()
    with p.open('rb') as source:
        for data in iter(lambda: source.read(1024*1024), b''):
            h.update(data)
    return h.hexdigest()


def _plan(reference, path):
    ranks = {}
    with Path(str(reference)+'.fai').open('rb') as inp, path.open('wb') as out:
        for row in inp:
            name, length, *_ = row.rstrip().split(b'\t')
            if (not name or name in ranks or len(name.split()) != 1 or
                    not length.isdigit() or not 0 < int(length) <= 2147483647):
                raise ValueError('Invalid FASTA index')
            ranks[name] = len(ranks)
            out.write(name + b'\t' + length + b'\t0\n')
    if not ranks:
        raise ValueError('Empty reference dictionary')
    return ranks


def _check_calls(calls, variants, ranks, expected):
    """Match by ordered locus and exact allele pair, comparing unphased dosage."""
    def candidates(stream):
        for row in stream:
            rank, pos, ref, alt, gt, gq = row.rstrip().split(b'\t')
            yield (int(rank), int(pos)), ref, alt, int(gt), int(gq)

    with calls.open('rb') as stream, gzip.open(variants, 'rb') as emitted:
        rows = matched = gt_diff = gq_diff = gq_seen = consumed = 0
        it = candidates(stream)
        cur = next(it, None)
        last = (-1, 0)
        header = False
        for line in emitted:
            if line.startswith(b'#'):
                if line.startswith(b'#CHROM\t'):
                    if header or line.count(b'\t') != 9:
                        raise ValueError('Expected a single output sample')
                    header = True
                continue
            data = line.rstrip(b'\r\n').split(b'\t')
            if not header or len(data) != 10:
                raise ValueError('Unexpected GenotypeGVCFs output')
            key = (ranks[data[0]], int(data[1]))
            if key <= last:
                raise ValueError('Non-increasing output coordinate')
            last = key
            rows += 1
            while cur is not None and cur[0] < key:
                consumed += 1
                cur = next(it, None)
            if cur is None or key != cur[0] or data[3] != cur[1] or data[4] != cur[2]:
                continue
            fields, values = data[8].split(b':'), data[9].split(b':')
            if fields[0] != b'GT':
                raise ValueError('Expected genotype first in FORMAT')
            gt = values[0].replace(b'|', b'/')
            matched += 1
            gt_diff += gt not in (b'0/0', b'0/1', b'1/0', b'1/1') or gt.count(b'1') != cur[3]
            if b'GQ' in fields:
                k = fields.index(b'GQ')
                if k < len(values) and values[k].isdigit():
                    gq_seen += 1
                    gq_diff += int(values[k]) != cur[4]
        if not header:
            raise ValueError('Missing output sample header')
        consumed += int(cur is not None) + sum(1 for _ in it)
        if consumed != expected:
            raise ValueError('Incomplete CUDA biallelic evidence')
    return dict(emitted_rows=rows, biallelic_gt_compared=matched, biallelic_gt_diff=gt_diff,
                biallelic_gq_compared=gq_seen, biallelic_gq_diff=gq_diff,
                biallelic_not_matched_to_emission=expected-matched)


def _identity(p):
    s = p.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _run(args):
    start = time.monotonic()
    if not 2 <= args.threads <= len(os.sched_getaffinity(0)):
        raise ValueError('Select at least two available logical CPUs')
    if args.workers != 1:
        raise ValueError('One GATK candidate stream required for deterministic QD draws')
    if not re.fullmatch(r'GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}', args.gpu_uuid):
        raise ValueError('An explicit GPU UUID is required')
    gpu_uuid = 'GPU-' + args.gpu_uuid[4:].lower()
    prefix = args.prefix.resolve(strict=True)
    reference = args.reference.resolve(strict=True)
    gvcf = args.gvcf.resolve(strict=True)
    output, report = args.output.absolute(), args.report.absolute()
    tbi = Path(str(output)+'.tbi')
    initial = _identity(gvcf)
    if not output.name.endswith('.vcf.gz') or len({output, tbi, report}) != 3:
        raise ValueError('Use a new .vcf.gz output and separate JSON report')
    if any(p.exists() or p.is_symlink() for p in (output, tbi, report)):
        raise FileExistsError('Fresh genotyping outputs required')
    source = Path(__file__).with_name('screen.cu')
    nvcc = args.nvcc or prefix/'bin/nvcc'
    nvcc = nvcc.absolute()
    with tempfile.TemporaryDirectory(dir=args.tmpdir, prefix='genotype-') as staging:
        work = Path(staging)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_uuid, TMPDIR=staging,
                   PATH=f'{prefix}/bin:{prefix}/nvvm/bin:/usr/bin:/bin', OMP_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        program = work/'screen'
        # Let the CUDA driver JIT PTX for the selected GPU, without probing peers.
        compile_cmd = [str(nvcc), '-std=c++17', '-O3', '-arch=compute_75',
                       '-cudart', 'shared', '-cudadevrt', 'none',
                       '-I'+str(prefix/'include'), str(source), '-L'+str(prefix/'lib'),
                       '-Xlinker', '-rpath', '-Xlinker', str(prefix/'lib'),
                       '-lhts', '-o', str(program)]
        subprocess.run(compile_cmd, check=True, env=env)
        ranks = _plan(reference, work/'plan')
        ready = time.monotonic()
        print('GenotypeGVCFs CUDA screen started', flush=True)
        result = subprocess.run([str(program), str(gvcf), str(work/'plan'), staging,
                                 str(min(args.threads, 24)), gpu_uuid],
                                check=True, env=env, stdout=subprocess.PIPE)
        screen = json.loads(result.stdout)
        n_calls = sum(screen['biallelic_dosages'])
        kept = screen['other_kept'] + n_calls
        if (screen['input_rows'] != kept + screen['ref_unique'] + screen['ref_tied']
                or screen['shard_rows'] != [kept] or _identity(gvcf) != initial):
            raise ValueError('Inconsistent CUDA genotyping accounting')
        screened = time.monotonic()
        print('CUDA GVCF input rows', screen['input_rows'], 'retained', kept,
              'elapsed', round(screened-ready, 2), flush=True)
        # All real ALT records enter one ordered engine with no interval selection.
        # Do not split the GATK random number stream across JVMs.
        temp = work/'emitted.vcf.gz'
        java = (f'-Xmx4g -XX:ActiveProcessorCount={args.threads} '
                f'-XX:ParallelGCThreads=1 -Djava.io.tmpdir={work}')
        env['CUDA_VISIBLE_DEVICES'] = ''
        assignment = None
        if args.assign:
            if __package__:
                from .assignment import assign
            else:  # Invoked as a private executable by the preprocessing runner.
                from assignment import assign
            assignment = assign(prefix=prefix, work=work, reference=reference, output=temp,
                                threads=args.threads, n_calls=n_calls, env=env)
        else:
            subprocess.run([str(prefix/'bin/gatk'), '--java-options', java,
                            'GenotypeGVCFs', '-R', str(reference), '-V', str(work/'0.g.vcf'),
                            '-O', str(temp)], check=True, env=env)
        called = time.monotonic()
        temp_index = Path(str(temp)+'.tbi')
        if not temp_index.stat().st_size:
            raise ValueError('Missing variant index')
        stats = _check_calls(work/'0.calls', temp, ranks, n_calls)
        if stats['emitted_rows'] > kept or _identity(gvcf) != initial:
            raise ValueError('Inconsistent emitted counts or input changed')
        receipt = dict(backend='cuda_ref_blocks_gatk_candidates', gpu_uuid=gpu_uuid,
                       source_sha256=_sha(source), executable_sha256=_sha(program),
                       cuda_screen=screen, gatk_input_rows=kept, assignment=assignment, **stats,
                       setup_seconds=ready-start, screen_seconds=screened-ready,
                       gatk_seconds=called-screened, check_seconds=time.monotonic()-called)
        os.replace(temp, output)
        os.replace(temp_index, tbi)
        receipt['seconds'] = time.monotonic()-start
        with report.open('x') as f:
            json.dump(receipt, f, sort_keys=True, allow_nan=False)
            f.write('\n')


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prefix', 'reference', 'gvcf', 'output', 'tmpdir', 'report'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--gpu-uuid', required=True)
    parser.add_argument('--threads', type=int, required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--nvcc', type=Path)
    parser.add_argument('--assign', action='store_true',
                        help='Use CUDA dosage/GQ for eligible post-merge variants in GATK 4.2.0.0')
    _run(parser.parse_args(argv))


if __name__ == '__main__':
    main()
