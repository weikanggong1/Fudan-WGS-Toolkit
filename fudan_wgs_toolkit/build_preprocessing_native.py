"""Build and bind the opt-in CUDA stages for single-subject WGS.

The project kernels accelerate BWA-MEM seeds or extension, BQSR histogram accumulation
and quality application, plus the local SW alignments in HaplotypeCaller.
The original tools retain the rest of their algorithms.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from ._preprocessing_io import atomic, bound, digest
from ._preprocessing_cuda_align import build_align, validate_align
from ._preprocessing_cuda_train import build as hist
from ._preprocessing_call_cuda import build as sw
from . import _preprocessing_bqsr_cuda as apply

ROOT=Path(__file__).resolve().parent

def build_native(build_dir, *, conda_prefix, cuda_toolkit_prefix=None, bwa_archive=None,
                 engine_source=None, threads=4):
    root=Path(build_dir).resolve()
    prefix=Path(conda_prefix).resolve(strict=True)
    toolkit=Path(cuda_toolkit_prefix or prefix).resolve(strict=True)
    jar,=(prefix/'share').glob('*/gatk-package-4.2.0.0-local.jar')
    for path in (prefix,toolkit,ROOT):
        if path==root or path in root.parents or root in path.parents:
            raise ValueError("Build outside the package and Conda directories")
    if type(threads) is not int or threads<1 or threads>32:raise ValueError("Expected 1..32 build threads")
    if digest(jar)!=hist.GATK_SHA:raise ValueError("Expected the locked GATK 4.2.0.0 distribution")
    root.mkdir(mode=0o700,parents=True,exist_ok=False)
    build_align(str(prefix),root/'align',cuda_prefix=str(toolkit),source_archive=bwa_archive,threads=threads)
    hist.build(root/'train',conda_prefix=prefix,cuda_prefix=toolkit,engine_source=engine_source)
    sw.build_call_cuda(root/'sw',conda_prefix=prefix,gatk_jar=jar,cuda_toolkit_prefix=toolkit)
    artifacts=[root/'align/align.json',root/'train/assets.json',root/'sw/assets.json']
    info=dict(schema=1,artifacts={str(f.relative_to(root)):digest(f) for f in artifacts},
              conda=str(prefix),cuda=str(toolkit),gatk_sha256=hist.GATK_SHA)
    atomic(root/'native.json',info)
    return info

def _source_files():
    files=[Path(__file__),Path(apply.__file__),Path(apply.__file__).with_suffix('.cu')]
    for folder in ('_preprocessing_cuda_align','_preprocessing_cuda_train','_preprocessing_call_cuda'):
        files.extend(sorted(p for p in (ROOT/folder).iterdir()
                            if p.suffix in ('.py','.cpp','.cu','.java','.hpp','.h')))
    return files

class Native:
    def __init__(self, directory, prefix, toolkit, jar, env, uuid, budget, workers, minimum,
                 mode='extension', retry=False, bam_index=None):
        root=Path(directory).resolve(strict=True)
        info=json.loads((root/'native.json').read_text())
        if (info.get("schema")!=1 or info['conda']!=str(prefix) or info['cuda']!=str(toolkit)
                or info['gatk_sha256']!=hist.GATK_SHA or digest(jar)!=hist.GATK_SHA
                or set(info['artifacts'])!={'align/align.json','train/assets.json','sw/assets.json'}
                or any(digest(root/k)!=v for k,v in info['artifacts'].items())):
            raise ValueError('Native builds do not match the specified environments')
        self.root=root
        self.prefix=prefix
        self.toolkit=toolkit
        self.uuid=uuid
        self.budget=budget
        self.workers=workers
        self.minimum=minimum
        self.mode=mode
        self.bulk=mode=="seed_bulk"
        self.seed=mode!='extension'
        self.extend=mode!='seed'
        self.retry=retry
        self.ambiguity=bam_index
        self.direct=bam_index is not None
        self.apply_mib=min(512,budget//(1<<20))
        align=json.loads((root/'align/align.json').read_text())
        self.align=Path(validate_align(align))
        if (self.align!=root/'align/source/bwa' or align['conda_prefix']!=str(prefix)
                or align['cuda_prefix']!=str(toolkit)):raise ValueError('Unexpected alignment build')
        train_files=hist.verify(root/'train',prefix,toolkit)
        self.sw=sw.verify_assets(root/'sw',conda_prefix=prefix,gatk_jar=jar,cuda_toolkit_prefix=toolkit)
        if self.sw['build_dir']!=str(root/'sw'):raise ValueError('Unexpected SW build')
        self.libs=f"{toolkit}/lib:{toolkit}/lib64:{prefix}/lib"
        compiler_env=dict(env,PATH=f"{toolkit}/bin:{toolkit}/nvvm/bin:"+env['PATH'],
                          LD_LIBRARY_PATH=self.libs,CUDA_VISIBLE_DEVICES=uuid)
        self.applier=apply._executable(prefix,toolkit,compiler_env)
        inputs=[root/'native.json',root/'align/align.json',self.align,self.align.with_name('bwamem.c'),self.align.with_name('fastmap.c'),
                self.align.with_name('bntseq.c'),self.align.with_name('bwamem_pair.c'),
                *train_files,root/'sw/assets.json',*[root/'sw'/k for k in sorted(self.sw['sha256'])],
                self.applier,prefix/'lib/libhts.so',toolkit/'bin/nvcc',Path(sys.executable)]
        self.binaries={'native_'+str(i):bound(path) for i,path in enumerate(inputs)}
        self.sources=_source_files()

    def prepare(self,argv,**env):
        values=dict(CUDA_VISIBLE_DEVICES=self.uuid,LD_LIBRARY_PATH=self.libs,**env)
        return ['/usr/bin/env',*[k+'='+str(v) for k,v in values.items()],*argv]

    def mapping(self,argv,report):
        return self.prepare([str(self.align),*argv[1:]],FUDAN_ALIGN_GPU_UUID=self.uuid,
                            FUDAN_ALIGN_MIN_BATCH=self.minimum,FUDAN_ALIGN_AUDIT=report,
                            FUDAN_ALIGN_SEEDS=int(self.seed),FUDAN_ALIGN_EXTEND=int(self.extend),
                            FUDAN_ALIGN_BULK=int(self.bulk),
                            FUDAN_ALIGN_SEED_RETRY=int(self.retry),FUDAN_ALIGN_MAX_BYTES=self.budget)

    def mapping_stats(self,report):
        metrics=('bulk_candidates','cpu_dependent_extensions','gpu_extensions','cpu_extensions','cpu_tail_extensions','cpu_unsupported_extensions',
                 'cpu_native_extensions','kernel_launches','input_tasks','seed_reads','seed_fallback_reads',
                 'seed_intervals','seed_suffixes','seed_kernel_launches','seed_retry_reads','seed_recovered_reads',
                 'seed_length_fallback','seed_interval_fallback','seed_hit_fallback')
        totals=dict.fromkeys(metrics,0)
        peak=seed_peak=0
        seed_seconds=0.
        with report.open() as stream:
            for row in stream:
                item=json.loads(row)
                if (item['gpu_uuid']!=self.uuid or item['min_batch']!=self.minimum
                        or item['cpu_tail_extensions']+item['cpu_unsupported_extensions']+
                           item['cpu_native_extensions']+item['cpu_dependent_extensions']!=item['cpu_extensions']
                        or item['input_tasks']==0
                        or (self.extend and item['cpu_native_extensions'])
                        or (not self.extend and (item['gpu_extensions'] or
                            item['cpu_extensions']!=item['cpu_native_extensions']))
                        or (self.bulk and (item['gpu_extensions']>item['bulk_candidates']
                            or item['cpu_unsupported_extensions'] or item['cpu_tail_extensions']))
                        or (not self.bulk and (item['cpu_dependent_extensions'] or item['bulk_candidates']))
                        or bool(item['bulk_candidates'] if self.bulk else item['gpu_extensions'])!=bool(item['kernel_launches'])
                        or item['seed_reads']+item['seed_fallback_reads']!=2*item['input_tasks']*self.seed
                        or item['seed_fallback_reads']!=sum(item[k] for k in
                            ('seed_length_fallback','seed_interval_fallback','seed_hit_fallback'))
                        or not 0<=item['seed_recovered_reads']<=item['seed_retry_reads']<=
                           2*item['input_tasks']*self.retry
                        or item['seed_recovered_reads']>item['seed_reads']
                        or self.seed!=bool(item['seed_device_bytes'])
                        or not 0<=item['seed_device_bytes']<=item['device_workspace_bytes']
                        or not 0<=item['seed_seconds']<float('inf')
                        or (self.minimum==0 and item['cpu_tail_extensions']!=0)
                        or any(type(item[k]) is not int or item[k]<0 for k in metrics)
                        or not 0<item['device_workspace_bytes']<=self.budget):
                    raise RuntimeError('Invalid CUDA alignment evidence')
                for k in metrics:totals[k]+=item[k]
                peak=max(peak,item['device_workspace_bytes'])
                seed_peak=max(seed_peak,item['seed_device_bytes'])
                seed_seconds+=item['seed_seconds']
        if not totals['input_tasks'] or self.seed and not totals['seed_kernel_launches']:
            raise RuntimeError('No complete CUDA alignment batches')
        return dict(totals,device_workspace_bytes=peak,alignment_min_batch=self.minimum,
                    alignment_mode=self.mode,seed_retry=self.retry,seed_device_bytes=seed_peak,
                    seed_seconds=seed_seconds)

    def training(self,argv,report,known_sites_index=None,*,parallel_bam=False):
        command=hist.command(argv,self.root/'train',report,self.workers,self.budget)
        command.insert(1,'-Dfudan.train.direct='+str(self.direct).lower())
        if known_sites_index is not None:
            command.insert(1,'-Dfudan.train.intervals='+str(known_sites_index))
        # Parallel GC runs with the Java application threads paused. Keep
        # its worker count within the training allotment for direct BAM.
        if self.direct:
            i=command.index('-XX:ParallelGCThreads=1')
            command[i]='-XX:ParallelGCThreads='+str(min(4,self.workers))
        if parallel_bam:
            if not self.direct or known_sites_index is None:raise ValueError('Parallel BAM needs a direct indexed input')
            command[command.index('--training-workers')+1]=str(self.workers)
            command[command.index('--queue-capacity')+1]='1'
            command[command.index('-Xmx4g')]='-Xmx16g'
            command[command.index('-XX:ParallelGCThreads='+str(min(4,self.workers)))]=('-XX:ParallelGCThreads='+str(min(10,self.workers)))
            command[1:1]=['-Dfudan.train.bam='+str(command[command.index('-I')+1]),
                          '-Dfudan.train.lanes='+str(self.workers)]
        return self.prepare(command)

    def training_stats(self,report):
        return hist.stats(report,self.uuid,self.workers,self.budget)

    def apply(self,bam,reference,table,output,report,threads,*,stream=False):
        return [sys.executable,'-B',str(Path(apply.__file__).resolve()),
                '--prefix',str(self.prefix),'--cuda-prefix',str(self.toolkit),'--input',str(bam),
                '--reference',str(reference),'--recal-file',str(table),'--output',str(output),
                '--report',str(report),'--gpu-uuid',self.uuid,'--threads',str(min(threads,32)),
                '--memory-mib',str(self.apply_mib),
                *(['--project-bwa-tags','--bwa-amb',str(self.ambiguity)] if self.direct else []),
                *(['--stream-bam'] if stream else [])]

    def apply_stats(self,report,table,training):
        r=json.loads(report.read_text())
        audit=json.loads(training.read_text())
        if (r.get('project_bwa_tags') is not self.direct or audit.get('direct_bam') is not self.direct
                or audit.get('all_records_written_before_training_filter') is not (not self.direct)
                or audit.get('writer_closed_and_flushed') is not (not self.direct)
                or r['gpu_uuid']!=self.uuid or r['backend']!='native_cuda_apply_bqsr'
                or r['recal_file_sha256']!=digest(table) or r['executable_sha256']!=digest(self.applier)
                or r['source_sha256']!=digest(Path(apply.__file__).with_suffix('.cu'))
                or not 0<r['device_workspace_bytes']<=self.apply_mib*2**20
                or not 0<r['kernel_launches']<=r['gpu_reads']
                or r['gpu_reads']!=audit['all_decoded_records']
                or not 0<=r['changed_bases']<=r['recalibrated_bases']<=r['gpu_bases']):
            raise RuntimeError('Inconsistent CUDA ApplyBQSR output')
        return r

    def caller(self,argv,report):
        args=list(argv)
        cp=args.index('-cp')+1
        args[cp]=self.sw['classes']+':'+args[cp]
        args[1:1]=sw.jvm_args(self.sw,report)
        return [*args,'--smith-waterman','AVX_ENABLED']

    def caller_stats(self,report):
        item=sw.read_stats(report)
        if item['gpu_uuid']!=self.uuid or not 0<item['device_workspace_bytes']<=19*2**20:
            raise RuntimeError('Wrong SW device or workspace')
        return item

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build-dir',required=True)
    p.add_argument('--conda-prefix',required=True)
    p.add_argument('--cuda-toolkit-prefix')
    p.add_argument('--bwa-archive')
    p.add_argument('--engine-source')
    p.add_argument('--threads',type=int,default=4)
    print(json.dumps(build_native(**vars(p.parse_args())),indent=2))

if __name__=='__main__':
    main()
