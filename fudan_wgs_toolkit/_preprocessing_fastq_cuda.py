"""CUDA paired FASTQ cleaning with bounded, ordered gzip I/O.

The IG path reserves one I/O thread, schedules up to 63 independent
member pairs, and reuses at most eight device workspaces. The report
distinguishes the worker limit (ig_workers) from peak queued member pairs
(ig_lanes_peak). Unaligned or ordinary gzip uses the streaming decoder.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from uuid import UUID


def _executable(prefix, env):
    src = Path(__file__).with_suffix('.cu')
    nvcc = prefix/'bin/nvcc'
    if not nvcc.is_file():
        raise FileNotFoundError('CUDA FASTQ requires nvcc in the supplied prefix')
    use_libdeflate = ((prefix/'include/libdeflate.h').is_file()
                      and (prefix/'lib/libdeflate.so').is_file())
    command = [str(nvcc), '--cudadevrt=none', '--cudart=shared', '-O3', '-std=c++17', '-arch=compute_80', '-code=compute_80',
               '--default-stream=per-thread', '-Xcompiler=-pthread', '-I'+str(prefix/'include'), str(src),
               '-L'+str(prefix/'lib'), '-lz']
    for compiler in ('x86_64-conda-linux-gnu-g++', 'g++'):
        if (prefix/'bin'/compiler).is_file():
            command.extend(['-ccbin', str(prefix/'bin'/compiler)])
            break
    if use_libdeflate:
        command.extend(['-DFQ_LIBDEFLATE', '-ldeflate'])
        if b'libdeflate_gzip_decompress_ex(' in (prefix/'include/libdeflate.h').read_bytes():
            command.append('-DFQ_IG')
    # No sample reads, headers or paths become part of the compiled binary.
    cache = Path(tempfile.gettempdir())/f'wgs-fastq-{os.getuid()}'
    cache.mkdir(mode=0o700, exist_ok=True)
    if cache.is_symlink() or cache.stat().st_uid != os.getuid() or cache.stat().st_mode & 0o077:
        raise PermissionError('Unsafe CUDA FASTQ cache')
    key = hashlib.sha256(src.read_bytes()+repr((command, nvcc.stat().st_mtime_ns)).encode()).hexdigest()
    exe = cache/key
    if not exe.is_file():
        with tempfile.TemporaryDirectory(dir=cache) as build:
            tmp = Path(build)/'clean'
            subprocess.run(command+['-o', str(tmp)], env=env, check=True)
            os.replace(tmp, exe)
    return exe, 'libdeflate' if use_libdeflate else 'zlib'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['read1','read2','out1','out2','report','prefix']:
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--threads',type=int,required=True,
                   help='Total CPU budget including I/O. IG uses up to 64 CPUs.')
    p.add_argument('--gpu-uuid',required=True)
    p.add_argument('--memory-mib',type=int,default=512)
    a=p.parse_args(argv)
    start=time.monotonic()
    if not 1<=a.threads<=4096 or not 8<=a.memory_mib<=18432:
        p.error('Expected positive thread count and CUDA workspace in [8, 18432] MiB')
    if not a.gpu_uuid.startswith('GPU-') or len(a.gpu_uuid)!=40:
        p.error('Supply the assigned GPU UUID')
    gpu='GPU-'+str(UUID(a.gpu_uuid[4:]))
    prefix=a.prefix.resolve(strict=True)
    reads=[v.resolve(strict=True) for v in (a.read1,a.read2)]
    outputs=[v.absolute() for v in (a.out1,a.out2,a.report)]
    if len(set(reads+[v.resolve() for v in outputs]))!=5:
        p.error('Input and output paths must be distinct')
    env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    env['PATH']=os.pathsep.join((str(prefix/'bin'),str(prefix/'nvvm/bin'),env.get('PATH','')))
    env['LD_LIBRARY_PATH']=os.pathsep.join(filter(None,(str(prefix/'lib'),str(prefix/'lib64'),env.get('LD_LIBRARY_PATH'))))
    program,codec=_executable(prefix,env)
    with ExitStack() as stack:
        files=[]
        for target in outputs:
            target.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            folder=stack.enter_context(tempfile.TemporaryDirectory(dir=target.parent))
            files.append(Path(folder)/'stage')
        result=subprocess.run([program,*reads,*files[:2],str(a.threads),str(a.memory_mib),gpu],
                              check=True,env=env,stdout=subprocess.PIPE,text=True)
        audit=json.loads(result.stdout)
        if (audit['gpu_uuid']!=gpu or audit['gpu_pairs']!=audit['pairs_input']
                or audit['gpu_pairs']<=0 or audit['kernel_launches']<=0
                or not 0<audit['device_workspace_bytes']<=a.memory_mib*2**20
                or not 0<=audit['ig_lanes_peak']<=audit['ig_workers']<=min(63,a.threads-1)
                or not 0<=audit['ig_device_slots']<=min(8,audit['ig_workers'])
                or bool(audit['ig_workers'])!=bool(audit['ig_member_count'])
                or not audit['input_gzip_crc_verified']):
            raise RuntimeError('Invalid native FASTQ stage receipt')
        audit.update(compression_backend=codec,threads=a.threads,
                     source_sha256=hashlib.sha256(Path(__file__).with_suffix('.cu').read_bytes()).hexdigest(),
                     total_seconds=time.monotonic()-start)
        files[-1].write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
        for local,dest in zip(files,outputs):
            os.chmod(local,0o600)
            os.replace(local,dest)


if __name__=='__main__':
    main()
