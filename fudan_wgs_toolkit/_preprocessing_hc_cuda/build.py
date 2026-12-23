"""Compile a source-verified overlay for four optional HC stages."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from urllib.request import urlopen

from . import pileup, ordered
from .activity import adapter as activity
from .graph import adapter as graph
from .paths import adapter as paths
from .genotype import adapter as genotype
from .._preprocessing_cuda_train.build import GATK_SHA
from .._preprocessing_io import digest,atomic

ROOT=Path(__file__).resolve().parent
COMMIT='1f7fade2afbd706539eb983087907a0cb11ee734'
URL='https://raw.githubusercontent.com/broadinstitute/gatk/'+COMMIT+'/src/main/java/'
NAMES=('activity','graph','paths','genotype')
PATCHES=(pileup,activity,graph,paths,genotype)
LIMIT=128<<20

def source_files():
    return sorted(p for p in ROOT.rglob('*') if p.suffix in ('.cu','.h','.java','.py'))

def _sources():
    return {str(p.relative_to(ROOT)):digest(p) for p in source_files()}

def _artifacts(root):
    return [root/'libhc.so',*sorted((root/'classes').rglob('*.class'))]

def _patches(ordered_pipeline):
    return PATCHES+(ordered,) if ordered_pipeline else PATCHES

def _upstream(ordered_pipeline=False):
    return {name:h for mod in _patches(ordered_pipeline) for name,h in mod.SOURCES.items()}

def _sources_for_build(local,ordered_pipeline=False):
    raw={}
    for name,sha in _upstream(ordered_pipeline).items():
        if local is None:
            with urlopen(URL+name,timeout=60) as resp: b=resp.read(4<<20)
        else:
            b=(Path(local)/name).read_bytes()
        if hashlib.sha256(b).hexdigest()!=sha:
            raise ValueError('Wrong GATK 4.2 source: '+name)
        raw[name]=b.decode('utf-8')
    patched=raw.copy()
    for mod in _patches(ordered_pipeline):mod.patch(patched)
    return {name:src.replace('import com.google.common.','import org.broadinstitute.hellbender.relocated.com.google.common.')
            for name,src in patched.items() if src!=raw[name]}

def verify(root,prefix,toolkit,jar):
    root=Path(root).resolve(strict=True)
    item=json.loads((root/'assets.json').read_text())
    pipeline=item.get('ordered_pipeline',False)
    if (item.get('schema')!=1 or item.get('commit')!=COMMIT or item.get('sources')!=_sources()
            or type(pipeline) is not bool or item.get('gatk_inputs')!=_upstream(pipeline) or digest(jar)!=GATK_SHA
            or item.get('jar')!=str(Path(jar).resolve()) or item.get('root')!=str(root)
            or item.get('prefix')!=str(Path(prefix).resolve()) or item.get('cuda')!=str(Path(toolkit).resolve())):
        raise ValueError('HC overlay differs from current sources or environment')
    parts=_artifacts(root)
    if (len(parts)<7 or any((root/'classes'/pileup.ROOT/(name+'.class')).is_file()!=pipeline
                            for name in ('FudanOrderedCalls','HaplotypeCaller'))
            or any(p.is_symlink() or root not in p.resolve(strict=True).parents for p in parts)
            or item['sha256']!={str(p.relative_to(root)):digest(p) for p in parts}):
        raise ValueError('HC adapter class or native library changed')
    return item

def build(build_dir,*,conda_prefix,cuda_toolkit_prefix=None,source_dir=None,ordered_pipeline=False):
    if type(ordered_pipeline) is not bool:raise ValueError('ordered_pipeline must be boolean')
    root=Path(build_dir).resolve()
    prefix=Path(conda_prefix).resolve(strict=True)
    toolkit=Path(cuda_toolkit_prefix or prefix).resolve(strict=True)
    jar,=(prefix/'share').glob('*/gatk-package-4.2.0.0-local.jar')
    if digest(jar)!=GATK_SHA:raise ValueError('Incorrect GATK jar')
    for p in (ROOT,prefix,toolkit):
        if p==root or p in root.parents or root in p.parents:raise ValueError('Use a separate HC build directory')
    if root.exists():
        assets=verify(root,prefix,toolkit,jar)
        if ordered_pipeline and not assets.get('ordered_pipeline'):
            raise ValueError('Rebuild HC with ordered_pipeline in a new directory')
        return assets
    sources=_sources()
    generated=_sources_for_build(source_dir,ordered_pipeline)
    root.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as d:
        temp=Path(d)
        stage=temp/'overlay'
        classes=stage/'classes';classes.mkdir(parents=True)
        java=sorted(p for p in ROOT.rglob('*.java') if ordered_pipeline or p.name!='FudanOrderedCalls.java')
        for name,code in generated.items():
            path=temp/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(code,encoding='utf-8')
            java.append(path)
        libs=[toolkit/'lib',toolkit/'lib64',toolkit/'targets/x86_64-linux/lib',prefix/'lib']
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',JAVA_HOME=str(prefix),TMPDIR=d,
                 PATH=f'{toolkit}/bin:{toolkit}/nvvm/bin:{prefix}/bin:/usr/bin:/bin',
                 LD_LIBRARY_PATH=':'.join(str(p) for p in libs if p.is_dir()))
        def run(c):subprocess.run([str(x) for x in c],env=env,cwd=temp,check=True)
        run([prefix/'bin/javac','-proc:none','-encoding','UTF-8','-classpath',jar,'-d',classes,*java])
        cmd=[toolkit/'bin/nvcc','-O3','--fmad=false','-std=c++17','--shared','--cudart=shared',
             '--cudadevrt=none','-Xcompiler=-fPIC','--default-stream=per-thread','-Xlinker','-z','-Xlinker','defs','-I'+str(toolkit/'include'),'-I'+str(ROOT),
             '-I'+str(prefix/'include'),'-I'+str(prefix/'include/linux')]
        compiler=toolkit/'bin/x86_64-conda-linux-gnu-g++'
        if compiler.exists():cmd+=['-ccbin',compiler]
        for sm in ('80','86','90'):
            cmd+=['-gencode','arch=compute_'+sm+',code=sm_'+sm]
        cmd+=['-gencode','arch=compute_90,code=compute_90']
        for p in libs:
            if p.is_dir():cmd+=['-Xlinker','-rpath','-Xlinker',p]
        run([*cmd,*sorted(ROOT.rglob('*.cu')),'-o',stage/'libhc.so'])
        if sources!=_sources():raise RuntimeError('HC source changed during build')
        info=dict(schema=1,root=str(root),prefix=str(prefix),cuda=str(toolkit),jar=str(jar.resolve()),
                  commit=COMMIT,sources=sources,gatk_inputs=_upstream(ordered_pipeline),
                  ordered_pipeline=ordered_pipeline,
                  sha256={str(p.relative_to(stage)):digest(p) for p in _artifacts(stage)})
        atomic(stage/'assets.json',info)
        os.rename(stage,root)
    return verify(root,prefix,toolkit,jar)

def attach(argv,assets,report,mask):
    if type(mask) is not int or not 1<=mask<=15:raise ValueError('Select HC components 1..15')
    root=Path(assets['root'])
    a=list(argv)
    cp=a.index('-cp')+1
    a[cp]=str(root/'classes')+':'+a[cp]
    a[1:1]=['-Dfudan.hc.library='+str(root/'libhc.so'),'-Dfudan.hc.report='+str(Path(report).resolve()),
            '-Dfudan.hc.flags='+str(mask)]
    return a

def evidence(path,uuid,mask):
    report=json.loads(Path(path).read_text())
    if (report.get('schema')!=1 or report.get('mask')!=mask or len(report['stages'])!=4
            or report['gpu_uuid'] not in ('',uuid)):
        raise ValueError('HC execution is not bound to the requested stages and GPU')
    out={}
    for i,(name,z) in enumerate(zip(NAMES,report['stages'])):
        if (set(z)!={'gpu_units','cpu_units','kernel_launches','peak_device_bytes'}
                or any(type(v) is not int or v<0 for v in z.values())
                or not mask&(1<<i) and any(z.values())
                or z['peak_device_bytes']>LIMIT
                or bool(z['gpu_units'])!=bool(z['kernel_launches'])
                or bool(z['gpu_units'])!=bool(z['peak_device_bytes'])
                or z['gpu_units'] and not report['gpu_uuid']):
            raise ValueError('Invalid GPU counters for '+name)
        out[name]=z
    used=report['used_paths']
    if type(used) is not int or not 0<=used<=out['paths']['gpu_units']:
        raise ValueError('Inconsistent haplotype counts')
    out['paths']['used_paths']=used
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('build-dir','conda-prefix','cuda-toolkit-prefix','source-dir'):
        parser.add_argument('--'+k,required=k in ('build-dir','conda-prefix'))
    parser.add_argument('--ordered-pipeline',action='store_true')
    print(json.dumps(build(**vars(parser.parse_args())),indent=2))
