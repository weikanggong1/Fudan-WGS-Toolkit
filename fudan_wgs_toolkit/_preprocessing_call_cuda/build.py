
"""Build the optional native Smith-Waterman binding for GATK 4.2.0.0."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

PROVIDER = "fudan-sw-cuda-i32-v1"
SOURCE = Path(__file__).resolve().parent
JAVA_CLASS = "com/intel/gkl/smithwaterman/IntelSmithWaterman.class"
LIBRARY = "libfudan_call_sw.so"
_FIXED_BYTES = 9216 + (9216 + 4) * 4
_TRACE_CAPACITIES = {1 << p for p in range(16, 24)} | {9216 * 1024}


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _source():
    return {k: _digest(SOURCE / k)
            for k in ("build.py", "IntelSmithWaterman.java", "sw.cu")}


def _load(value):
    if isinstance(value, dict):
        return value.copy()
    path = Path(value).resolve(strict=True)
    if path.is_dir():
        path = path / 'assets.json'
    return json.loads(path.read_bytes())


def _artifacts(root):
    return [root / LIBRARY, *sorted((root / 'classes').rglob('*.class'))]


def verify_assets(assets, *, conda_prefix=None, gatk_jar=None, cuda_toolkit_prefix=None):
    """Validate a completed build against sources, toolchain locations and GATK."""
    item = _load(assets)
    if (item['provider'] != PROVIDER or item['sources'] != _source()
            or item['complete'] is not True):
        raise ValueError("Wrong or stale native alignment build")
    root = Path(item['build_dir']).resolve(strict=True)
    if (Path(item['classes']) != root / 'classes' or Path(item['library']) != root / LIBRARY
            or not (root / 'classes' / JAVA_CLASS).is_file()):
        raise ValueError("Missing CUDA Smith-Waterman library or Java adapter")
    for name, expected in [('conda_prefix', conda_prefix), ('gatk_jar', gatk_jar),
                           ('cuda_toolkit_prefix', cuda_toolkit_prefix)]:
        if expected is not None and str(Path(expected).resolve(strict=True)) != item[name]:
            raise ValueError("Wrong build dependency: " + name)
    files = _artifacts(root)
    if (any(p.is_symlink() or not p.resolve().is_relative_to(root) for p in files)
            or {str(p.relative_to(root)): _digest(p) for p in files} != item['sha256']
            or _digest(item['gatk_jar']) != item['gatk_sha256']):
        raise ValueError("Alignment binaries or GATK jar changed since build")
    return item


def build_call_cuda(build_dir, *, conda_prefix, gatk_jar, cuda_toolkit_prefix=None):
    """Compile using the requested JDK and CUDA prefixes in an independent directory."""
    prefix = Path(conda_prefix).resolve(strict=True)
    toolkit = Path(cuda_toolkit_prefix or prefix).resolve(strict=True)
    jar = Path(gatk_jar).resolve(strict=True)
    target = Path(build_dir).resolve()
    if not jar.is_file() or jar.name != 'gatk-package-4.2.0.0-local.jar':
        raise ValueError("Expected GATK 4.2.0.0 local jar")
    if any(target == p or p in target.parents or target in p.parents for p in (prefix,toolkit,SOURCE)):
        raise ValueError("Use a build directory separate from source and tools")
    args = dict(conda_prefix=prefix, gatk_jar=jar, cuda_toolkit_prefix=toolkit)
    if target.exists():
        if not (target/'assets.json').is_file():
            raise FileExistsError(target)
        return verify_assets(target, **args)
    nvcc = toolkit / 'bin/nvcc'
    javac = prefix / 'bin/javac'
    if not all(p.is_file() for p in [nvcc, javac, prefix/'include/jni.h',
                                       prefix/'include/linux/jni_md.h']):
        raise ValueError("Expected nvcc in the CUDA prefix and a complete JDK 8 in conda_prefix")
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        work = Path(scratch)
        root = work/'build'
        classes = root/'classes'
        classes.mkdir(mode=0o700, parents=True)
        env = {k:os.environ[k] for k in ('HOME','LANG','LC_ALL','PATH','LD_LIBRARY_PATH')
               if k in os.environ}
        env.update(JAVA_HOME=str(prefix),TMPDIR=str(work),CUDA_VISIBLE_DEVICES="",
                   PATH=os.pathsep.join((str(toolkit/'bin'),str(prefix/'bin'),env.get('PATH','/usr/bin:/bin'))))
        libs = [toolkit/'lib64',toolkit/'lib',toolkit/'targets/x86_64-linux/lib']
        env['LD_LIBRARY_PATH'] = os.pathsep.join([str(x) for x in libs if x.is_dir()] +
                                                  [str(prefix/'lib'),env.get('LD_LIBRARY_PATH','')]).rstrip(':')
        def run(command):
            subprocess.run(list(map(str,command)),cwd=work,env=env,check=True)
        cmd = [nvcc,'--shared','--cudart','shared','--cudadevrt','none',
               '-O3','-std=c++17','-Xcompiler=-fPIC','-I'+str(prefix/'include'),
               '-I'+str(prefix/'include/linux')]
        compiler = toolkit/'bin/x86_64-conda-linux-gnu-g++'
        if compiler.is_file():
            cmd += ['-ccbin',compiler]
        for sm in ('80','86','90'):
            cmd += ['-gencode','arch=compute_'+sm+',code=sm_'+sm]
        cmd += ['-gencode','arch=compute_90,code=compute_90']
        for lib in libs:
            if lib.is_dir():
                cmd += ['-Xlinker','-rpath','-Xlinker',lib]
        run([javac,'-encoding','UTF-8','-proc:none','-classpath',jar,'-d',classes,
             SOURCE/'IntelSmithWaterman.java'])
        run([*cmd,SOURCE/'sw.cu','-o',root/LIBRARY])
        info = dict(provider=PROVIDER,complete=True,build_dir=str(target),
                    classes=str(target/'classes'),library=str(target/LIBRARY),
                    sources=_source(),gatk_sha256=_digest(jar),
                    sha256={str(p.relative_to(root)):_digest(p) for p in _artifacts(root)},
                    **{k:str(v) for k,v in args.items()})
        (root/'assets.json').write_text(json.dumps(info,indent=2)+'\n', encoding='utf-8')
        os.rename(root,target)
    return verify_assets(target,**args)


def jvm_args(assets, stats_file):
    """Java system properties. Prepend assets['classes'] to the GATK class path."""
    item = _load(assets)
    p = Path(stats_file).resolve()
    if not p.parent.is_dir():
        raise ValueError("Smith-Waterman statistics parent directory must exist")
    return ['-Dfudan.sw.library='+item['library'],'-Dfudan.sw.stats='+str(p)]


def read_stats(stats_file):
    """Sum work and take the peak device bytes across nonoverlapping SW contexts."""
    keys = ('calls','gpu_calls','gpu_cells','cpu_fallback_calls')
    result = dict(provider=PROVIDER,instances=0,gpu_uuid=None,device_workspace_bytes=0,
                  **dict.fromkeys(keys,0))
    for raw in Path(stats_file).read_bytes().splitlines():
        stat = json.loads(raw)
        if (not isinstance(stat, dict) or stat.get('provider') != PROVIDER or
                any(type(stat.get(k)) is not int or stat[k] < 0 for k in keys) or
                stat['calls'] != stat['gpu_calls'] + stat['cpu_fallback_calls'] or
                bool(stat['gpu_calls']) != bool(stat['gpu_cells']) or
                stat['gpu_cells'] < stat['gpu_calls']):
            raise ValueError("Inconsistent CUDA alignment statistics")
        uuid = stat.get('gpu_uuid')
        peak = stat.get('device_workspace_bytes')
        if (not isinstance(uuid, str) or
                not re.fullmatch(r'GPU-[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}', uuid) or
                result['gpu_uuid'] not in (None, uuid)):
            raise ValueError("Inconsistent physical GPU for Smith-Waterman")
        # Fixed input and path allocations, plus the largest int16 traceback
        # buffer. The latter grows to powers of two and is capped at 9216*1024.
        if (type(peak) is not int or peak < _FIXED_BYTES or (peak - _FIXED_BYTES) % 2):
            raise ValueError("Invalid CUDA Smith-Waterman allocation size")
        entries = (peak - _FIXED_BYTES) // 2
        if ((entries not in _TRACE_CAPACITIES if stat['gpu_calls'] else entries != 0)
                or stat['gpu_cells'] > stat['gpu_calls'] * min(entries,8192*1024)):
            raise ValueError("CUDA Smith-Waterman workspace does not match the recorded work")
        result['gpu_uuid'] = uuid
        result['device_workspace_bytes'] = max(result['device_workspace_bytes'], peak)
        for k in keys:
            result[k] += stat[k]
        result['instances'] += 1
    if result['instances']==0:
        raise ValueError("No CUDA alignment provider close record")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('build-dir','conda-prefix','gatk-jar','cuda-toolkit-prefix'):
        p.add_argument('--'+key,required=key!='cuda-toolkit-prefix',type=Path)
    print(json.dumps(build_call_cuda(**vars(p.parse_args())),indent=2))


if __name__ == '__main__':
    main()
