"""Build and run the single-pass CUDA summaries inside one private stage."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from uuid import UUID


def build(prefix, nvcc, exe, env):
    src = Path(__file__).with_name('reader.cu')
    compiler = next(p for p in (prefix/'bin/x86_64-conda-linux-gnu-g++', prefix/'bin/g++')
                    if p.is_file())
    command = [nvcc, '-ccbin', compiler, '-std=c++17', '-O3', '--cudart=shared',
               '--cudadevrt=none', '-arch=compute_80', '-code=compute_80',
               '-I'+str(prefix/'include'), src, '-L'+str(prefix/'lib'), '-lhts', '-o', exe]
    subprocess.run(command, env=env, check=True)


def main(argv=None):
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('bam','reference','tmpdir','prefix','report','nvcc','wgs','qc'):
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--gpu-uuid', required=True)
    parser.add_argument('--gpu-bytes', type=int, required=True)
    parser.add_argument('--threads', type=int, required=True)
    args = parser.parse_args(argv)
    if not args.gpu_uuid.startswith('GPU-') or args.threads < 2 or args.gpu_bytes < (8<<30):
        parser.error('QC requires one GPU UUID, >= 8 GiB device budget and >=2 logical CPUs')
    gpu = 'GPU-'+str(UUID(args.gpu_uuid[4:]))
    files = [args.wgs, args.report, *(Path(str(args.qc)+suffix) for suffix in (
        '.alignment_summary_metrics', '.insert_size_metrics',
        '.insert_size_histogram.pdf', '.read_length_histogram.pdf'))]
    if any(x.is_symlink() or x.exists() for x in files):
        raise FileExistsError('CUDA QC requires new output paths')
    import multi
    import wgs
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix='bamqc-', dir=args.tmpdir) as tmp:
        path = Path(tmp)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, TMPDIR=tmp,
                   LD_LIBRARY_PATH=os.pathsep.join([str(args.prefix/'lib'),
                       str(args.nvcc.parent.parent/'lib'),str(args.nvcc.parent.parent/'lib64')]))
        exe = path/'reader'
        build(args.prefix, args.nvcc, exe, env)
        env['FUDAN_QC_ADAPTERS'] = multi.adapters(args.prefix)
        prefix = path/'raw'
        compiled = time.monotonic()
        subprocess.run([exe, args.bam, args.reference, prefix, str(args.threads),
                        str(args.gpu_bytes)], env=env, check=True)
        metrics = json.loads((path/'raw.reader.json').read_text())
        if (metrics['gpu_uuid'] != gpu or metrics['bam_records'] < 1 or
                metrics['cuda_batches'] < 1):
            raise RuntimeError('Missing CUDA BAM scan evidence')
        finished = time.monotonic()
        wgs.finalize(prefix, args.wgs, args.prefix)
        multi.finalize(prefix, args.qc, args.prefix)
        if any(not x.is_file() or x.stat().st_size == 0 for x in files if x != args.report):
            raise RuntimeError('Incomplete QC output')
        metrics.update(backend='cuda_bam_metrics', setup_compile_s=compiled-start,
                       summarize_s=time.monotonic()-finished, seconds=time.monotonic()-start)
        with args.report.open('x', encoding='utf8') as out:
            json.dump(metrics, out, sort_keys=True, allow_nan=False)


if __name__ == '__main__':
    main()
