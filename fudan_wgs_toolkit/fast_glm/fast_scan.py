"""Full per-trait association for a common, synthetic, independent cohort."""
import time,os,json,sys,argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from threadpoolctl import threadpool_limits
if __package__:
    from . import fast_engine as e
    from .fast_io import publish_single, publish_genes, hashes, write_json
else:
    import fast_engine as e
    from fast_io import publish_single, publish_genes, hashes, write_json

def run_fast_association(phenotypes,covariates,index,output,*,family,device=0,threads=24,
                         step=16384,spa_batch=2048,eigen_cpu_max=1536,mode='stable',save_csv=True,
                         verify=True):
    start=time.perf_counter()
    root=Path(output)
    e.require(family in ('continuous','binary') and mode in ('stable','reference'),'invalid mode/family')
    e.require(1<=threads<=128 and 1<=spa_batch<=8192 and 1<=step<=65536 and eigen_cpu_max>=0,'invalid workload')
    root.mkdir(mode=0o700,parents=True,exist_ok=False)
    with torch.cuda.device(device),threadpool_limits(1),torch.inference_mode():
        torch.cuda.reset_peak_memory_stats()
        # All rank and threshold-sensitive calculations retain FP64.
        stats={};stats['family']=family
        t0=time.perf_counter()
        x,y,axis,covar,traits=e.read_inputs(phenotypes,covariates,threads)
        ix=e.FastIndex(index,axis_sha256=axis)
        e.require(x.shape[0]==ix.n,'input height mismatch')
        stats.update(n=ix.n,traits=traits,covariates=covar,axis_sha256=axis,index_manifest=e.sha(Path(index)/'manifest.json'),
             inputs_sha256={'phenotypes':e.sha(phenotypes),'covariates':e.sha(covariates)},
             settings=dict(threads=threads,step=step,spa_batch=spa_batch,eigen_cpu_max=eigen_cpu_max,
                           mode=mode,save_csv=save_csv,verify=verify,device=device),chromosome=ix.chromosome,
             gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=str(torch.version.cuda))
        stats['genotype']=ix.manifest['genotype_manifest_sha256']
        stats['total_sites']=ix.manifest['total_sites']
        stats['input_s']=time.perf_counter()-t0
        if verify:
            t=time.perf_counter();ix.single.verify(workers=min(threads,12));ix.gene.verify(workers=min(threads,12))
            stats['verify_input_s']=time.perf_counter()-t
        t=time.perf_counter();m=e.fit(x,y,family)
        stats['fit_s']=time.perf_counter()-t;stats['models']=m.audit
        gg=e.gpu_fit(m)
        e.lib(False);e.lib()
        torch.cuda.synchronize()
        stats['preparation_s']=time.perf_counter()-start
        e.log('prepared',family,len(traits),'traits',ix.n,'samples',ix.single.m,'sites',len(ix.gene.jobs),'masks',round(stats['preparation_s'],2),'s')
        with ThreadPoolExecutor(max_workers=threads) as pool,ThreadPoolExecutor(max_workers=1) as io:
            t=time.perf_counter()
            if m.binary:pending=e.start_binary(ix.gene,m,pool)
            else:pending=e.start_continuous(ix.gene,m,pool,eigen_cpu_max,mode)
            single,detail=e.single_scan(ix.single,m,gg,step,spa_batch,mode=mode)
            stats['single']=dict(detail,total_s=time.perf_counter()-t,n=ix.single.m,
                           spa_selected=int((single[:,:,5]<.05).sum()) if m.binary else 0,spa_failed=int(single[:,:,6].sum()))
            writer=io.submit(publish_single,root,ix.single,m,single,threads,save_csv)
            if m.binary:raw,meta=e.end_binary(ix.gene,m,gg,pending,spa_batch,mode=mode)
            else:raw,meta=e.end_continuous(ix.gene,m,pool,pending,mode)
            del pending
            result=e.merge_genes(ix.gene,m,raw)
            stats['gene']=dict(meta,**publish_genes(root,ix.gene,m,result))
            e.log('all tests + gene files',round(time.perf_counter()-start,3),'s')
            stats.update(writer.result())
        torch.cuda.synchronize()
        stats['peak_mib']=torch.cuda.max_memory_allocated()/2**20
        stats['reserved_mib']=torch.cuda.max_memory_reserved()/2**20
        stats['pvalues']=ix.single.m*m.t+stats['gene']['pvalues']
        stats['output_hashes']=hashes(root,threads)
        e.require(stats['single']['spa_failed']==0 and stats['gene'].get('spa_failed',0)==0,
                  'SPA failed; inspect the input before using partial output')
        stats['complete']=True
        stats['elapsed_s']=time.perf_counter()-start
        write_json(root/'complete.json',stats)
        e.log('complete',family,stats['pvalues'],round(stats['elapsed_s'],3),'s')
        return stats

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('phenotypes','covariates','index','output'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--family',required=True,choices=('continuous','binary'))
    p.add_argument('--mode',choices=('reference','stable'),default='stable')
    for k,v in [('device',0),('threads',24),('step',16384),('spa_batch',2048),('eigen_cpu_max',1536)]:
        p.add_argument('--'+k.replace('_','-'),default=v,type=int)
    p.add_argument('--compact-only',dest='save_csv',action='store_false')

    args=p.parse_args()
    run_fast_association(**vars(args))

if __name__=='__main__':main()
