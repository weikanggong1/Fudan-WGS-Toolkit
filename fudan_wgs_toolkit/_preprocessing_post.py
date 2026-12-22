"""One GPU for joint BAM metrics and single-sample reference-block reduction."""
from pathlib import Path
import json

from ._preprocessing_qc_cuda import qc_argv
from ._preprocessing_genotype_cuda import genotype_argv


def plan(cpus, host_gib, gpu_gib, reference):
    if len(cpus) < 8 or len(set(cpus)) != len(cpus) or host_gib < 17 or gpu_gib < 9:
        raise ValueError('CUDA QC and genotyping require 8 CPUs, 17 GiB host and 9 GiB device workspace')
    lengths = [int(r.split('\t')[1]) for r in Path(str(reference)+'.fai').read_text().splitlines()]
    qc_bytes = int(gpu_gib*(1<<30)) - (1<<30)
    if not lengths or min(lengths) <= 0 or max(lengths) > 2147483647 or sum(lengths)+(4<<30)>qc_bytes:
        raise ValueError('Reference incompatible with the CUDA QC memory budget or BAM coordinates')
    return dict(cpu_sets=[list(cpus[::2]),list(cpus[1::2])], workers=2,
                prospective_total_gib=17, task_gib=host_gib,
                cuda_qc_bytes=qc_bytes, cuda_genotype_bytes=1<<30,
                concurrent_original_JVMs=0, OMP_NUM_THREADS='1')


def bind(prefix, toolkit, source_files, binaries, bound):
    here = Path(__file__).parent
    source_files.append(Path(__file__))
    for module in ('_preprocessing_qc_cuda', '_preprocessing_genotype_cuda'):
        source_files.extend(sorted(p for p in (here/module).iterdir()
                                   if p.suffix in ('.py','.cu','.cuh','.java')))
    for name in ('bin/javac','bin/java','bin/Rscript','lib/libhts.so','include/htslib/sam.h'):
        binaries['post_'+Path(name).name] = bound(prefix/name)
    binaries['post_nvcc'] = bound(toolkit/'bin/nvcc')
    binaries['post_cxx'] = bound(next(p for p in
        (prefix/'bin/x86_64-conda-linux-gnu-g++', prefix/'bin/g++') if p.is_file()))
    if not any((toolkit/folder/'cub/device/device_radix_sort.cuh').is_file()
               for folder in ('include','targets/x86_64-linux/include')):
        raise FileNotFoundError('CUDA QC requires CUB in the CUDA toolkit')


def validate(qc, gt, gpu_uuid):
    if (qc.get('gpu_uuid') != gpu_uuid or gt.get('gpu_uuid') != gpu_uuid or
            qc.get('backend') != 'cuda_bam_metrics' or
            gt.get('backend') != 'cuda_ref_blocks_gatk_candidates'):
        raise ValueError('Postprocessing backend or GPU identity mismatch')
    screen = gt['cuda_screen']
    calls = screen['biallelic_dosages']
    assigned = gt.get('assignment')
    if (not isinstance(assigned,dict) or assigned.get('gpu_calls') != sum(calls)
            or not 0 <= assigned['assigned'] <= sum(calls) or assigned['fallback'] < 0):
        raise ValueError('Missing or inconsistent CUDA biallelic assignments')
    values = [qc['bam_records'], qc['cuda_batches'], screen['input_rows'],
              screen['ref_unique'], screen['ref_tied'], screen['other_kept'], *calls,
              gt['gatk_input_rows'], gt['emitted_rows'], gt['biallelic_gt_compared'],
              gt['biallelic_gt_diff'], gt['biallelic_gq_compared'], gt['biallelic_gq_diff']]
    if (len(calls)!=3 or any(type(i) is not int or i<0 for i in values) or min(values[:3])<1 or
            qc['cuda_batches']>qc['bam_records'] or
            screen['input_rows'] != screen['ref_unique']+screen['ref_tied']+gt['gatk_input_rows'] or
            gt['gatk_input_rows'] != screen['other_kept']+sum(calls) or
            gt['emitted_rows']>gt['gatk_input_rows'] or
            gt['biallelic_gt_compared']>min(sum(calls),gt['emitted_rows']) or
            gt['biallelic_gq_compared']>gt['biallelic_gt_compared'] or
            gt['biallelic_gt_diff']>gt['biallelic_gt_compared'] or gt['biallelic_gq_diff']>gt['biallelic_gq_compared']):
        raise ValueError('Inconsistent CUDA QC or genotype evidence')
    return dict(qc=qc, genotype=gt)


def run_post(run, prefix, toolkit, reference, bam, gvcf, output, wgs, qc, gpu_uuid, budget):
    root = run.root
    evidence = [root/'qc.private.json',root/'genotype.private.json']
    shared = dict(prefix=prefix, reference=reference, tmpdir=root/'tmp', gpu_uuid=gpu_uuid,
                  nvcc=toolkit/'bin/nvcc')
    qc_cmd = qc_argv(**shared, threads=len(budget['cpu_sets'][0]), bam=bam, wgs=wgs, qc=qc,
                     gpu_bytes=budget['cuda_qc_bytes'], report=evidence[0])
    gt_cmd = genotype_argv(**shared, threads=len(budget['cpu_sets'][1]), gvcf=gvcf,
                           output=output, report=evidence[1], assign=True)
    outputs = [wgs, *(Path(str(qc)+suffix) for suffix in (
        '.alignment_summary_metrics','.insert_size_metrics',
        '.insert_size_histogram.pdf','.read_length_histogram.pdf')),
        output,Path(str(output)+'.tbi'),*evidence]
    run.stage('cuda_qc_genotype',[qc_cmd,gt_cmd],outputs,budget)
    return validate(*(json.loads(p.read_bytes()) for p in evidence),gpu_uuid)
