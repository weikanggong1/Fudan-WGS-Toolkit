"""Fast, full-spectrum association for common-axis simulated WGS cohorts."""
from pathlib import Path
import os,time,json,argparse,hashlib
from .fast_index import build_prepared
from .fast_scan import run_fast_association
from .fast_io import digest,write_json

def run_fast_wgs(prepared_directory,covariate_csv,output_directory,*,continuous_csv=None,
                 binary_csv=None,chromosome=21,index_directory=None,device=0,threads=24,
                 mode='stable',save_csv=True,step=16384,spa_batch=2048,eigen_cpu_max=1536):
    """Build or validate one masked genotype index; fit each requested outcome family."""
    start=time.perf_counter()
    if not (continuous_csv or binary_csv):raise ValueError('supply at least one phenotype CSV')
    if not 1<=threads<=28 or not 1<=int(chromosome)<=22:raise ValueError('invalid thread count or chromosome')
    if mode not in ('stable','reference'):raise ValueError("invalid tail mode")
    prepared=Path(prepared_directory).resolve()
    out=Path(output_directory).resolve()
    idx=Path(index_directory).resolve() if index_directory else out/'index'
    if out.is_relative_to(prepared) or idx.is_relative_to(prepared):
        raise ValueError('use an output and index outside the prepared input')
    if out.exists():raise FileExistsError(out)
    chromosome=str(int(chromosome))
    out.mkdir(parents=True,mode=0o700)
    new=not idx.exists()
    if new:
        build_prepared(prepared,idx,workers=threads,chromosome=chromosome)
    manifest=json.loads((idx/'manifest.json').read_bytes())
    if (manifest['chromosome']!=chromosome or not manifest['complete'] or
        manifest['dataset_sha256']!=digest(prepared/'dataset.json')):
        raise ValueError('wrong prepared dataset, chromosome or incomplete index')
    receipt=dict(n=manifest['n'],chromosome=chromosome,total_sites=manifest['total_sites'],
                 built_index=new,index_setup_s=time.perf_counter()-start,threads=threads,
                 source_sha256={f.name:digest(f) for f in sorted(Path(__file__).parent.iterdir())
                    if f.suffix in ('.py','.cu','.cpp')},families={})
    for fam,csv in [('continuous',continuous_csv),('binary',binary_csv)]:
        if csv is None:continue
        stats=run_fast_association(csv,covariate_csv,idx,out/fam,family=fam,device=device,
            threads=threads,mode=mode,save_csv=save_csv,step=step,spa_batch=spa_batch,
            eigen_cpu_max=eigen_cpu_max,verify=True)
        receipt['families'][fam]=dict(elapsed_s=stats['elapsed_s'],traits=len(stats['traits']),
            pvalues=stats['pvalues'],complete_sha256=digest(out/fam/'complete.json'))
    receipt['total_s']=time.perf_counter()-start
    receipt['complete']=True
    write_json(out/'complete.json',receipt)
    return receipt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['prepared_directory','covariate_csv','output_directory','continuous_csv','binary_csv','index_directory']:
        p.add_argument('--'+name.replace('_','-'),type=Path,required=name in ('prepared_directory','covariate_csv','output_directory'))
    for name,value in [('chromosome',21),('device',0),('threads',24),('step',16384),('spa_batch',2048),('eigen_cpu_max',1536)]:
        p.add_argument('--'+name.replace('_','-'),type=int,default=value)
    p.add_argument('--mode',choices=('stable','reference'),default='stable')
    p.add_argument('--compact-only',dest='save_csv',action='store_false')
    args=p.parse_args()
    stats=run_fast_wgs(**vars(args))
    print(json.dumps(stats,indent=2),flush=True)
