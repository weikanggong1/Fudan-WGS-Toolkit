"""BWA-MEM with bounded native CUDA seed extension for short human WGS reads.

FUDAN_ALIGN_SEEDS=1 also offloads bidirectional seeding and suffix lookup.
FUDAN_ALIGN_EXTEND=0 retains CPU extension when seeding is enabled. The fixed
upstream code owns indexing, chaining, oversized reads, pairing, CIGAR
construction, mapping qualities and SAM output.

With GPU seeding and FUDAN_ALIGN_BULK=1, workers batch the top seed of each
chain. Non-top seeds and wider retries use the original CPU score. This mode
requires FUDAN_ALIGN_EXTEND=1 and FUDAN_ALIGN_MIN_BATCH=0.
With either seed-only or bulk mode and a fixed -K, the input, seeding, alignment and SAM
output steps can overlap. FUDAN_ALIGN_PREFETCH=0 disables seed prefetch.
For paired inputs partitioned on complete -K batches, supply BOTH
FUDAN_ALIGN_ALLOW_OFFSET=1 and FUDAN_ALIGN_FIRST_READ, the zero-based count
of preceding individual reads (twice the preceding pair count).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import urllib.request

from .._preprocessing_io import atomic, digest
from ..build_preprocessing_bwa import (
    SOURCE_SHA256, SOURCE_URL, SOURCE_BYTES, SOURCE_COMMIT, _manifest,
)
from ..build_preprocessing_fastp import _extract

_PACKAGE = Path(__file__).resolve().parent
_FILES = ('__init__.py', 'bulk.py','reference.py','dispatch.cpp', 'extend.cu', 'extend.hpp', 'seed.hpp', 'seed.cu')


def _signature():
    items = {name: digest(_PACKAGE/name) for name in _FILES}
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def _check_path(path):
    if not re.fullmatch(r'[A-Za-z0-9_./+\-]+', str(path)):
        raise ValueError('Use absolute build and tool paths without whitespace or shell syntax')


def _patch(source):
    # File-specific, SHA-bound symbol substitution; no change to scoring,
    # seed order, band retries, batch boundaries or finalization.
    path = source/'bwamem.c'
    data = path.read_bytes()
    token = b'kt_for(opt->n_threads, worker1,'
    if data.count(token)!=1 or data.count(b'ksw_extend2(')!=2:
        raise RuntimeError('Unexpected BWA-MEM source layout')
    hook = (b'/* Modified by Fudan WGS Toolkit for CUDA extension. */\n'
            b'extern void fudan_cuda_for(int,void(*)(void*,int,int),void*,int);\n'
            b'extern void fudan_finalize_for(int,void(*)(void*,int,int),void*,int,const int*);\n'
            b'#define ksw_extend2 fudan_extend\n')
    steps = (
        (b'#include "bwamem.h"', b'#include "bwamem.h"\n'
         b'extern void fw_seed_input(const bwt_t*,const mem_opt_t*,const bseq1_t*,int,int64_t);\n'
         b'extern void fw_select_read(int);\n'
         b'extern int fw_collect(const uint8_t*,bwtintv_v*);\n'
         b'extern bwtint_t fw_suffix(const bwt_t*,bwtint_t);\n'
         b'extern void fw_done_chaining(void);'),
        (b'mem_collect_intv(opt, bwt, len, seq, aux);',
         b'if(!fw_collect(seq,&aux->mem)) mem_collect_intv(opt, bwt, len, seq, aux);'),
        (b'if (buf == 0) smem_aux_destroy(aux);',
         b'fw_done_chaining();\n\tif (buf == 0) smem_aux_destroy(aux);'),
        (b'bwt_sa(bwt, p->x[0] + k)', b'fw_suffix(bwt, p->x[0] + k)'),
        (token,b'fw_seed_input(bwt,opt,seqs,n,n_processed);\n\tfudan_cuda_for(opt->n_threads, worker1,'),
        (b'kt_for(opt->n_threads, worker2,', b'fudan_finalize_for(opt->n_threads, worker2,'),
    )
    for row in (b'i', b'i<<1|0', b'i<<1|1'):
        anchor=b'w->regs['+row+b'] = mem_align1_core('
        steps+=((anchor,b'fw_select_read('+row+b');\n\t\t'+anchor),)
    for anchor,replacement in steps:
        if data.count(anchor)!=1:
            raise RuntimeError('Unexpected BWA-MEM seeding layout')
        data=data.replace(anchor,replacement)
    from .bulk import patch
    from .reference import patch_reference
    patch_reference(source)
    path.write_bytes(hook+patch(data))
    path = source/'fastmap.c'
    data = path.read_bytes()
    # kt_pipeline preserves order within each step. The same OS thread
    # reads and aligns a given batch, including in single-I/O-thread mode.
    for anchor,replacement in (
        (b'#include "bwamem.h"', b'#include "bwamem.h"\n'
         b'extern void fw_prefetch(const bwt_t*,const mem_opt_t*,const bseq1_t*,int);\n'
         b'extern int fw_prefetch_enabled(const mem_opt_t*);\n'
         b'extern int64_t fw_first_read(const mem_opt_t*,int,int);'),
        (b'static void update_a(',
         b'static void *fw_process(void *shared, int step, void *ptr) {\n'
         b'    if (step == 1) {\n'
         b'        ktp_aux_t *aux = shared;\n'
         b'        ktp_data_t *batch = ptr;\n'
         b'        fw_prefetch(aux->idx->bwt,aux->opt,batch->seqs,batch->n_seqs);\n'
         b'        return batch;\n'
         b'    }\n'
         b'    return process(shared,step > 1 ? step - 1 : step,ptr);\n'
         b'}\n\nstatic void update_a('),
        (b'\t\tconst mem_opt_t *opt = aux->opt;',
         b'\t\tif (aux->n_processed > INT64_MAX-data->n_seqs) {\n'
         b'\t\t\tfprintf(stderr,"BWA read offset overflow\\n"); exit(EXIT_FAILURE);\n'
         b'\t\t}\n\t\tconst mem_opt_t *opt = aux->opt;'),
        (b'\tkt_pipeline(no_mt_io? 1 : 2, process, &aux, 3);',
         b'\taux.n_processed = fw_first_read(aux.opt,fixed_chunk_size,aux.ks2!=0);\n'
         b'\tif (fixed_chunk_size > 0 && fw_prefetch_enabled(aux.opt))\n'
         b'\t\tkt_pipeline(no_mt_io? 1 : (aux.opt->n_threads >= 4 ? 4 : 2), fw_process, &aux, 4);\n'
         b'\telse kt_pipeline(no_mt_io? 1 : 2, process, &aux, 3);'),
    ):
        if data.count(anchor)!=1:
            raise RuntimeError('Unexpected BWA-MEM pipeline source layout')
        data=data.replace(anchor,replacement)
    path.write_bytes(b'/* Modified by Fudan WGS Toolkit for ordered CUDA prefetch. */\n'+data)


def _tool(prefix, names):
    for name in names:
        program = prefix/'bin'/name
        if program.is_file() and os.access(program,os.X_OK):
            return str(program)
    raise FileNotFoundError('Missing required binary in supplied prefix: '+names[-1])


def build_align(conda_prefix, build_dir, *, source_archive=None, threads=4, cuda_prefix=None):
    """Create an independent release of BWA 0.7.17 with CUDA extension.

    The archive is read locally when supplied, else downloaded from the fixed
    official URL. A completed release may be reused via validate_align().
    """
    if type(threads) is not int or not 1<=threads<=256:
        raise ValueError('Use 1..256 build threads')
    prefix = Path(conda_prefix).resolve(strict=True)
    cuda = Path(cuda_prefix or prefix).resolve(strict=True)
    root = Path(build_dir).resolve()
    for path in (root,prefix,cuda,_PACKAGE):
        _check_path(path)
    if any(root.is_relative_to(p) for p in (prefix,cuda,_PACKAGE)):
        raise ValueError('Keep the CUDA build outside the package and tool prefixes')
    cc = _tool(prefix, ('x86_64-conda-linux-gnu-gcc', 'gcc'))
    cxx = _tool(prefix, ('x86_64-conda-linux-gnu-g++', 'g++'))
    ar = _tool(prefix, ('x86_64-conda-linux-gnu-ar', 'ar'))
    make = _tool(prefix, ('make',))
    nvcc = _tool(cuda, ('nvcc',))
    manifest = _manifest()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    archive = root/'bwa-0.7.17.tar.gz'
    inp = (Path(source_archive).open('rb') if source_archive else
           urllib.request.urlopen(SOURCE_URL,timeout=60))
    with inp:
        raw = inp.read(SOURCE_BYTES+1)
    if len(raw)!=SOURCE_BYTES or hashlib.sha256(raw).hexdigest()!=SOURCE_SHA256:
        raise ValueError('BWA 0.7.17 official archive size or SHA-256 mismatch')
    archive.write_bytes(raw)
    source = root/'source'
    _extract(archive,source,manifest)
    _patch(source)
    from ..build_preprocessing_bwa import _apply_patch
    _apply_patch(source,manifest)
    signature = _signature()
    env = dict(PATH=f'{prefix}/bin:{cuda}/bin:{cuda}/nvvm/bin:/usr/bin:/bin',
               LD_LIBRARY_PATH=f'{prefix}/lib:{cuda}/lib64:{cuda}/lib',
               TMPDIR=str(root), LANG='C', LC_ALL='C', HOME=os.environ.get('HOME',str(root)))
    compile_extension = [nvcc,'--cudadevrt=none','-O3','-std=c++17',
                         '-arch=compute_80','-code=compute_80','-ccbin', cxx,
                         '-I'+str(cuda/'include'),'-c',str(_PACKAGE/'extend.cu'),
                         '-o',str(root/'extend.o')]
    compile_seeding = [*compile_extension[:-3], '-I'+str(source), '-I'+str(prefix/'include'),
                       str(_PACKAGE/'seed.cu'), '-o',str(root/'seed.o')]
    compile_dispatch = [cxx,'-O3','-pthread','-std=c++17','-c',
                        str(_PACKAGE/'dispatch.cpp'),'-o',str(root/'dispatch.o')]
    libs = [str(root/'extend.o'),str(root/'seed.o'),str(root/'dispatch.o'),'-L'+str(prefix/'lib'),
            '-Wl,-rpath,'+str(prefix/'lib'),'-lm','-lz','-pthread','-lrt','-lstdc++']
    candidates = [cuda/'lib64',cuda/'lib',cuda/'targets/x86_64-linux/lib']
    shared = next((d for d in candidates if (d/'libcudart.so').is_file()),None)
    if shared:
        libs.extend(['-L'+str(shared),'-Wl,-rpath,'+str(shared),'-lcudart'])
    else:
        libs += ['-L'+str(d) for d in candidates]+['-lcudart_static']
    libs.extend(['-ldl','-lrt','-pthread'])
    compile_bwa = [make, '-j'+str(threads), 'CC='+cc, 'AR='+ar,
                   'CFLAGS=-g -O2 -Wall -Wno-unused-function -fcommon',
                   'INCLUDES=-I'+str(prefix/'include'), 'LIBS='+' '.join(libs), 'bwa']
    with (root/'compile.log').open('wb') as log:
        for argv in (compile_extension,compile_seeding,compile_dispatch,compile_bwa):
            subprocess.run(argv,env=env,cwd=source,check=True,
                           stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    exe = source/'bwa'
    v = subprocess.run([exe],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if v.returncode!=1 or b'Version: 0.7.17' not in v.stdout or signature!=_signature():
        raise RuntimeError('BWA CUDA binary, version or source binding mismatch')
    result = dict(schema='fudan-bwa-cuda-1', complete=True, executable=str(exe),
                  binary_sha256=digest(exe),source_sha256=signature, upstream_commit=SOURCE_COMMIT,
                  archive_sha256=SOURCE_SHA256, conda_prefix=str(prefix),cuda_prefix=str(cuda),
                  modified_bwamem_sha256=digest(source/'bwamem.c'),
                  modified_fastmap_sha256=digest(source/'fastmap.c'),
                  modified_bntseq_sha256=digest(source/'bntseq.c'),
                  modified_pair_sha256=digest(source/'bwamem_pair.c'))
    atomic(root/'align.json',result)
    return result


def validate_align(assets):
    """Verify the pinned release and return its executable as an absolute string."""
    if not isinstance(assets,dict) or assets.get('schema')!='fudan-bwa-cuda-1':
        raise ValueError('Expected the CUDA alignment receipt dictionary')
    exe=Path(assets['executable'])
    if (not assets.get('complete') or not exe.is_absolute() or exe.is_symlink()
            or not os.access(exe,os.X_OK) or exe.name!='bwa' or exe.parent.name!='source'
            or assets['upstream_commit']!=SOURCE_COMMIT or assets['archive_sha256']!=SOURCE_SHA256
            or assets['source_sha256']!=_signature() or digest(exe)!=assets['binary_sha256']
            or digest(exe.with_name('bwamem.c'))!=assets['modified_bwamem_sha256']
            or digest(exe.with_name('bwamem_pair.c'))!=assets['modified_pair_sha256']
            or assets['modified_pair_sha256']!=_manifest()['mate_profile_files']['bwamem_pair.c']
            or digest(exe.with_name('bntseq.c'))!=assets['modified_bntseq_sha256']
            or digest(exe.with_name('fastmap.c'))!=assets['modified_fastmap_sha256']
            or json.loads((exe.parents[1]/'align.json').read_bytes())!=assets):
        raise RuntimeError('CUDA alignment source, receipt or executable changed')
    return str(exe)
