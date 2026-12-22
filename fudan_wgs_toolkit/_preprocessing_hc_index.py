"""Build a TBI and verify every BGZF block, header and indexed GVCF record."""
from __future__ import annotations
import concurrent.futures as cf
import contextlib
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from collections import deque
if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from fudan_wgs_toolkit import _preprocessing_hc_merge as native
    from fudan_wgs_toolkit import _preprocessing_hc_parallel as hc
    from fudan_wgs_toolkit import _preprocessing_io as io
else:
    from . import _preprocessing_hc_merge as native
    from . import _preprocessing_hc_parallel as hc
    from . import _preprocessing_io as io


def check(ok, why):
    hc.need(ok, why, hc.BindingError)


def _verify_product(product):
    check(io.identity(product['path']) == {k:v for k,v in product.items() if k!='sha256'},
          "HC input file identity changed")


def _decode(path, workers):
    sha = hashlib.sha256()
    size = 0
    with contextlib.closing(native.decoded_bgzf(path, workers)) as blocks:
        for data in blocks:
            sha.update(data)
            size += len(data)
    return {'bytes':size, 'sha256':sha.hexdigest()}


def _index(path, library, threads):
    # Use the same VCF preset as tabix. min_shift=0 selects TBI.
    tabix = ct.CDLL(str(library))
    preset = ct.c_int.in_dll(tabix, 'tbx_conf_vcf')
    build = tabix.tbx_index_build3
    build.argtypes = (ct.c_char_p, ct.c_char_p, ct.c_int, ct.c_int, ct.c_void_p)
    build.restype = ct.c_int
    tbi = Path(str(path)+'.tbi')
    check(not tbi.exists() and not tbi.is_symlink(), 'An index already exists')
    status = build(os.fsencode(path), os.fsencode(tbi), 0, threads, ct.byref(preset))
    check(status==0 and tbi.is_file() and tbi.stat().st_size>0, 'HTSlib failed to build a TBI')
    return status


def _build_scanner(library, work):
    """Bind to the same HTSlib installation used for ordinary TBI queries."""
    prefix = library.parent.parent
    cc = next((p for p in (prefix/'bin/x86_64-conda-linux-gnu-gcc',
                           prefix/'bin/gcc',Path('/usr/bin/cc')) if p.is_file()), None)
    if not cc or not (prefix/'include/htslib/tbx.h').is_file():
        return None
    src = Path(__file__).with_suffix('.c')
    dest = work/'index.so'
    subprocess.run([cc, '-O3','-std=c99','-shared','-fPIC','-I'+str(prefix/'include'),
                    src, library, '-Wl,-rpath,'+str(library.parent), '-o',dest],check=True,
                   env=dict(os.environ,TMPDIR=str(work)))
    dll = ct.CDLL(str(dest))
    ptr, text = ct.c_void_p, ct.c_char_p
    dll.hc_tbi_open.argtypes = ()
    dll.hc_tbi_open.restype = ptr
    dll.hc_tbi_feed.argtypes = (ptr,text,ct.c_size_t,ct.c_uint64,ct.POINTER(ct.c_uint32),ct.c_int)
    dll.hc_tbi_feed.restype = ct.c_int
    dll.hc_tbi_save.argtypes = (ptr,text,text)
    dll.hc_tbi_save.restype = ct.c_int
    dll.hc_tbi_close.argtypes = (ptr,)
    dll.hc_tbi_close.restype = None
    return dll


def _decoded_chunks(path, workers):
    """Yield bytes and exact BGZF geometry in order, including split lines."""
    queue = deque()
    pos = 0
    with path.open('rb',buffering=1<<20) as f, cf.ThreadPoolExecutor(workers) as pool:
        for group in native._bgzf_batches(f):
            sizes = [(len(block),int.from_bytes(block[-4:],'little')) for block in group]
            pairs = (ct.c_uint32*(2*len(group)))(*(v for pair in sizes for v in pair))
            queue.append((pool.submit(native._inflate,group),pos,pairs,len(group)))
            pos += sum(a for a,_ in sizes)
            if len(queue) >= 2*workers:
                task,base,table,count = queue.popleft()
                yield task.result(),base,table,count
        while queue:
            task,base,table,count = queue.popleft()
            yield task.result(),base,table,count


def _checked_scan(path, library, cpus):
    """Use the independent CRC/ISIZE pass for indexing and the full digest.

    Fallback creates a fresh index. The subsequent tabix query of every contig
    remains independent of both the builder and the merge.
    """
    tbi = Path(str(path)+'.tbi')
    check(not tbi.exists() and not tbi.is_symlink(), 'An index already exists')
    with tempfile.TemporaryDirectory(dir=path.parent,prefix='hc-index-') as tmp, contextlib.ExitStack() as release:
        work = Path(tmp)
        try:
            from _ctypes import dlclose
            dll = _build_scanner(library,work)
        except (ImportError, OSError, subprocess.CalledProcessError):
            return None
        if not dll:
            return None
        # Network filesystems may retain a hidden file for mapped libraries.
        # Unmap this private instance before removing its build directory.
        release.callback(dlclose, dll._handle)
        session = dll.hc_tbi_open()
        check(session, 'HC TBI allocation failed')
        try:
            digest = hashlib.sha256()
            size = 0
            stream = _decoded_chunks(path,min(12,cpus-2))
            with contextlib.closing(stream), cf.ThreadPoolExecutor(1) as pool:
                previous = None
                for data,offset,table,count in stream:
                    if previous is not None:
                        previous.result()
                    previous = pool.submit(digest.update,data)
                    size += len(data)
                    if not dll.hc_tbi_feed(session,data,len(data),offset,table,count):
                        return None
                if previous is not None:
                    previous.result()
            target = work/'index.tbi'
            if not dll.hc_tbi_save(session,os.fsencode(path),os.fsencode(target)):
                return None
            check(target.stat().st_size>0, 'Empty TBI')
            os.link(target,tbi)
            return dict(decoded=dict(bytes=size,sha256=digest.hexdigest()),index_exit=0)
        finally:
            dll.hc_tbi_close(session)


def build_checked(path, library, cpus):
    if cpus >= 7 and sys.byteorder == 'little':
        result = _checked_scan(Path(path), Path(library), cpus)
        if result is not None:
            return result
    if cpus < 7:
        status = _index(path, library, max(0, cpus-2))
        decoded = _decode(path, max(1, cpus-1))
    else:
        readers = min(8, max(2, cpus//3))
        with cf.ThreadPoolExecutor(1) as pool:
            done = pool.submit(_index, path, library, min(12, cpus-readers-3))
            decoded = _decode(path, readers)
            status = done.result()
    return dict(decoded=decoded, index_exit=status)


def _query(argv):
    sha = hashlib.sha256()
    size = rows = 0
    # Stderr is a private diagnostic stream. It must not enter the VCF digest.
    with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          bufsize=1<<20) as child:
        try:
            for chunk in iter(lambda:child.stdout.read(1<<20), b''):
                size += len(chunk)
                rows += chunk.count(b'\n')
                sha.update(chunk)
            status = child.wait()
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait()
    check(status==0, 'tabix could not retrieve a complete range')
    return dict(bytes=size, records=rows, sha256=sha.hexdigest(), exit=status)


def readback(path, tabix, beds, cpus):
    header = _query([tabix,'-H',path])
    def part(bed):
        if bed is None:
            return dict(bytes=0, records=0, sha256=hashlib.sha256().hexdigest(), exit=None)
        check(io.bound(bed['path'])==bed, 'Changed full-contig BED binding')
        return _query([tabix,'-R',bed['path'],path])
    with cf.ThreadPoolExecutor(max(1,min(16,cpus//2,len(beds)))) as pool:
        chunks = list(pool.map(part, beds))
    return dict(header=header, groups=chunks)

def _check_readback(report, expected):
    h = report['header']
    check(h['exit']==0 and h['bytes']==expected['header_bytes'] and
          h['sha256']==expected['header_sha256'], 'tabix header mismatch')
    chunks = report['groups']
    check(len(chunks)==len(expected['shards']), 'Incomplete tabix group list')
    for part, old in zip(chunks, expected['shards']):
        check(part['records']==old['records'] and part['sha256']==old['body_ordered_sha256']
              and (part['exit']==0 if old['records'] else part['exit'] is None),
              'Indexed query returned different, reordered or missing GVCF records')
    check(h['bytes']+sum(x['bytes'] for x in chunks)==expected['decoded_bytes']
          and sum(x['records'] for x in chunks)==expected['records'],
          'Indexed readback omitted or added GVCF bytes')


def _check_index(report, expected):
    check(report['index_exit']==0 and report['decoded']=={
        'bytes':expected['decoded_bytes'],'sha256':expected['decoded_sha256']},
        'BGZF full decoded readback differs from merged bytes')


def _ranges(state, dictionary, observed, groups):
    names=set(observed)
    check([s for g in groups for s in g]==[s for s,_ in dictionary]
          and [s for s,_ in dictionary if s in names]==list(observed),
          "Expected an ordered dictionary partition")
    lengths=dict(dictionary)
    beds=[]
    for i,group in enumerate(groups):
        data=b''.join((s+'\t0\t'+str(lengths[s])+'\n').encode() for s in group if s in names)
        if not data:
            beds.append(None)
        else:
            bed=state/f'full_query_{i:02d}.bed'
            hc._commit_owned_bytes(bed,data)
            beds.append(io.bound(bed))
    return beds

def _run(mode, request, digest, output):
    raw = request.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == digest, "HC index request changed")
    job = json.loads(raw)
    check(mode in ('index', 'query') and not output.exists() and not output.is_symlink(),
          "Bad HC index mode or existing result")
    product = job['product']
    path = Path(product['path'])
    _verify_product(product)
    cpus = job['cpus']
    check(1 <= cpus <= len(os.sched_getaffinity(0)), "Invalid HC index CPU budget")
    binding = job['library' if mode == 'index' else 'tabix']
    tool = Path(binding['path'])
    check(io.bound(tool) == binding, "HC index tool changed")
    if mode == 'index':
        report = build_checked(path, tool, cpus)
        _check_index(report, job['expected'])
    else:
        report = readback(path, tool, job['beds'], cpus)
        _check_readback(report, job['expected'])
    _verify_product(product)
    check(io.bound(tool) == binding, "HC index tool changed during verification")
    io.atomic(output, dict(report, request_sha256=digest))


def stage(runner, api, final, merged, groups, dictionary, tabix_binding):
    """Verify the merged GVCF and keep bounded proofs instead of a second plain VCF."""
    state = runner.root/'stages/HaplotypeCaller_selection'
    tabix = api.verify(tabix_binding)
    product = merged['compressed_output']
    check(product['path'] == str(final.resolve()), "Incorrect HC GVCF product")
    _verify_product(product)
    beds = _ranges(state, dictionary, merged['observed_contigs'], groups)
    expected = {k: merged[k] for k in ('header_bytes', 'header_sha256', 'records',
                                        'decoded_bytes', 'decoded_sha256')}
    expected['shards'] = [{k: v[k] for k in ('records', 'body_ordered_sha256')}
                          for v in merged['shards']]
    job = dict(product=product, beds=beds, expected=expected, cpus=min(32, len(runner.cpuset)),
               library=api.bound(runner.prefix/'lib/libhts.so'), tabix=tabix_binding)
    request = state/'index_query.private.json'
    raw = json.dumps(job, sort_keys=True, allow_nan=False).encode()
    hc._commit_owned_bytes(request, raw)
    binding = api.bound(request)
    check(binding['sha256'] == hashlib.sha256(raw).hexdigest(), 'Unexpected HC index request')
    tbi = Path(str(final)+'.tbi')

    def run(mode, suffix, artifacts, validate):
        output = state/('full_'+mode+'.private.json')
        cmd = [sys.executable, '-I', '-B', str(Path(__file__).resolve()), mode,
               str(request), binding['sha256'], str(output)]
        event = runner.stage('HaplotypeCaller_'+suffix, [cmd], [*artifacts, output], 1)
        check(event['status'] == 'complete' and event['exit_codes'] == [0] and
              len(event['outputs']) == len(artifacts)+1, 'Incomplete HC verification')
        for path, artifact in zip([*artifacts, output], event['outputs']):
            check(api.verify(artifact) == path.resolve(), 'Unexpected HC index output')
        report = json.loads(output.read_bytes())
        check(report['request_sha256'] == binding['sha256'], 'Mismatched HC proof')
        validate(report, expected)
        return event['outputs']

    index, decoded = run('index', 'tabix', [tbi], _check_index)
    runner.stage('HaplotypeCaller_index_names', [[str(tabix), '-l', str(final)]], [], 1)
    names_log = runner.root/'stages/HaplotypeCaller_index_names/0.log'
    check(names_log.stat().st_size <= 8*2**20, 'Index names exceed metadata bound')
    names = names_log.read_text().splitlines()
    check(names == list(merged['observed_contigs']) and len(set(names)) == len(names),
          "Index contig axis differs from observed complete GVCF")
    proof, = run('query', 'index_full_readback', [], _check_readback)
    for record in [index, binding, *filter(None, beds)]:
        api.verify(record)
    _verify_product(product)
    return dict(status='BGZF_EOF_and_original_tabix_full_index_readback_match',
                decoded_bytes=merged['decoded_bytes'], decoded_sha256=merged['decoded_sha256'],
                gvcf=product, tbi=index, index_names=api.bound(names_log),
                full_index_readback=proof, query_regions=binding, decoded_readback=decoded,
                tabix_waits_recorded_in_full_index_readback=True)


if __name__ == '__main__':
    os.umask(0o077)
    _run(sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
