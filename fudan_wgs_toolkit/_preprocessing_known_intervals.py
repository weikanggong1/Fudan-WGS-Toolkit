"""Prepare the optional read-only known-sites index outside a per-sample run."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import time
import json

from ._preprocessing_io import atomic, bound, digest, identity
from ._preprocessing_cuda_train.build import GATK_SHA

SRC=Path(__file__).resolve().parent/'_preprocessing_cuda_train/KnownIntervals.java'
CLASS='org.fnit.wgs.bqsr.parallel.KnownIntervals'

def prepare(known_sites,conda_prefix,output_dir,workers=3):
    started=time.monotonic()
    sites=[Path(p).resolve(strict=True) for p in known_sites]
    if len(set(sites))!=3 or len(sites)!=3 or type(workers) is not int or not 1<=workers<=3:
        raise ValueError('Expected three indexed VCFs and one to three workers')
    root=Path(output_dir).resolve()
    prefix=Path(conda_prefix).resolve(strict=True)
    if root==prefix or prefix in root.parents or root in prefix.parents or SRC.parent.parent in root.parents:
        raise ValueError('Use an external private index directory')
    jar,=(prefix/'share').glob('*/gatk-package-4.2.0.0-local.jar')
    if digest(jar)!=GATK_SHA:raise RuntimeError('Unexpected GATK release')
    inputs=[bound(f) for f in [*sites,*[Path(str(s)+'.tbi') for s in sites]]]
    root.mkdir(mode=0o700,parents=True,exist_ok=False)
    cp=root/'classes'
    cp.mkdir()
    subprocess.run([prefix/'bin/javac','-encoding','UTF-8','-proc:none','-cp',jar,'-d',cp,SRC],check=True)
    def one(k):
        target=root/('axis'+str(k))
        subprocess.run([prefix/'bin/java','-Xmx2g','-XX:ActiveProcessorCount=2','-XX:ParallelGCThreads=1',
                        '-Djava.io.tmpdir='+str(root),'-cp',str(cp)+':'+str(jar),CLASS,sites[k],target],check=True)
        axis=bound(target.with_suffix('.bin'))
        if axis['size']%12:raise RuntimeError('Incomplete interval')
        return [axis,bound(target.with_suffix('.tsv'))]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        files=sum(pool.map(one,range(3)),[])
    if any(identity(r['path'])!={k:v for k,v in r.items() if k!='sha256'} for r in inputs):
        raise RuntimeError('VCF or index changed during preparation')
    info=dict(inputs=inputs,files=files,source_sha256=digest(SRC),gatk_sha256=GATK_SHA,
              intervals=sum(x['size']//12 for x in files[::2]),seconds=time.monotonic()-started)
    atomic(root/'known.json',info)
    return info

def validate(root,sites):
    root=Path(root).resolve(strict=True)
    info=json.loads((root/'known.json').read_text())
    expected=[*map(Path,sites),*[Path(str(s)+'.tbi') for s in sites]]
    expected_files=[root/f'axis{i}.{ext}' for i in range(3) for ext in ['bin','tsv']]
    if (info['gatk_sha256']!=GATK_SHA or info['source_sha256']!=digest(SRC)
            or [bound(f) for f in expected]!=info['inputs']
            or [bound(f) for f in expected_files]!=info['files']):
        raise RuntimeError('Known sites, order, build or interval index changed')
    return [root/'known.json',*expected_files]

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--known-sites',nargs=3,required=True)
    parser.add_argument('--conda-prefix',required=True)
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--workers',type=int,default=3)
    r=prepare(**vars(parser.parse_args()))
    print(json.dumps({k:r[k] for k in ('intervals','seconds')}))
