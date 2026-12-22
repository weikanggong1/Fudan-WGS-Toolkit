"""Verified whole-contig GVCF merge for the ordered replay path.

All complete BGZF body blocks keep their original bytes. Only the merged
header and partial blocks at a header/body boundary are encoded here. The
decoded stream and the final indexed query are verified independently.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time
import zlib

if __name__ == '__main__' and not __package__:
    # The runner launches this exact, source-bound file in isolated mode.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from fudan_wgs_toolkit import _preprocessing_hc_parallel as hc
    from fudan_wgs_toolkit import _preprocessing_hc_merge as native
    from fudan_wgs_toolkit import _preprocessing_io as io
else:
    from . import _preprocessing_hc_parallel as hc
    from . import _preprocessing_hc_merge as native
    from . import _preprocessing_io as io


def check(flag, message):
    hc.need(flag, message, hc.BindingError)


def _encode(data):
    # Limit uncompressed bytes to leave room for DEFLATE and BGZF framing.
    header = bytes.fromhex("1f8b08040000000000ff060042430200")
    for start in range(0, len(data), 64000):
        part = data[start:start+64000]
        enc = zlib.compressobj(2, zlib.DEFLATED, -15)
        payload = enc.compress(part) + enc.flush()
        size = 26 + len(payload)
        check(size <= 65536, "Oversized BGZF boundary")
        yield (header + struct.pack('<H', size-1) + payload +
               struct.pack('<II', zlib.crc32(part), len(part)))


EOF_BLOCK = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")


class _Ordered:
    """Bounded FIFO stage. A failure in any submitted task reaches the caller."""
    def __init__(self, stack, threads):
        self.queue = deque()
        self.pool = stack.enter_context(ThreadPoolExecutor(1)) if threads else None

    def send(self, fn, *args):
        if not self.pool:
            fn(*args)
        else:
            self.queue.append(self.pool.submit(fn, *args))
            if len(self.queue) >= 4:
                self.queue.popleft().result()

    def drain(self):
        while self.queue:
            self.queue.popleft().result()


class _Rows:
    """Carry both the unfinished raw line and parser state across BGZF blocks."""
    def __init__(self, reader, scan):
        self.reader, self.scan = reader, scan
        labels = tuple(name.encode('utf-8') for name in reader.contigs)
        n = len(labels)
        self.names = (ct.c_char_p*n)(*labels)
        self.widths = (ct.c_size_t*n)(*map(len, labels))
        self.lengths = (ct.c_uint64*n)(*(reader.length[k] for k in reader.contigs))
        self.seen = (ct.c_ubyte*n)()
        self.cursor = native.Cursor()
        self.carry = b''
        self.fallback = 0

    def consume(self, data):
        r = self.reader
        last = data.rfind(b'\n') + 1
        check(len(data)-last < r.maximum_line, "Unbounded GVCF tail")
        if not last:
            self.carry += data
            check(len(self.carry) < r.maximum_line, "Unbounded GVCF record")
            return
        part, self.carry = self.carry + data[:last], data[last:]
        c = self.cursor
        if self.scan(part, len(part), r.maximum_line, self.names, self.widths,
                     self.lengths, len(self.names), self.seen, ct.byref(c)):
            return
        # Same fallback as copy_ordered, including integer spellings.
        self.fallback += 1
        if c.rows:
            label = r.contigs[c.index]
            r.last = (r.rank[label], c.pos)
            r.last_refblock_contig = label if c.block_end else None
            r.last_refblock_end = c.block_end or None
        r.rows = c.rows
        start = 0
        while start < len(part):
            end = part.index(b'\n', start) + 1
            r.accept(part[start:end])
            start = end
        self.cursor = native.Cursor(r.last[0] - r.rank[r.contigs[0]], r.last[1],
                                    r.last_refblock_end or 0, r.rows)

    def finish(self):
        check(not self.carry, "Truncated final GVCF record")
        r = self.reader
        r.rows = self.cursor.rows
        r.observed_contigs.update(k for i,k in enumerate(r.contigs) if self.seen[i])


def _slices(stream, pool, depth):
    """Strict CRC, decoded extent and BSIZE checks for every member, including EOF."""
    todo = deque()
    ended = False
    for group in native._bgzf_batches(stream):
        check(not ended, "Unexpected blocks after BGZF EOF")
        if EOF_BLOCK in group:
            check(group[-1] == EOF_BLOCK and group.count(EOF_BLOCK) == 1,
                  "Misplaced BGZF EOF")
            ended = True
        data = group[:-1] if ended else group
        if pool:
            todo.append((data, pool.submit(native._inflate, group)))
            if len(todo) >= depth:
                items, future = todo.popleft()
                yield items, future.result()
        else:
            yield data, native._inflate(group)
    while todo:
        items, future = todo.popleft()
        yield items, future.result()
    check(ended, "Missing BGZF EOF marker")


def _trim(group, data, skip):
    """Consume complete source headers using CRC-verified uncompressed lengths."""
    if not skip:
        return b''.join(group), data, 0, len(group)
    if skip >= len(data):
        return b'', b'', skip-len(data), 0
    offset = 0
    for i, block in enumerate(group):
        offset += int.from_bytes(block[-4:], 'little')
        if offset >= skip:
            suffix = group[i+1:]
            written = b''.join(_encode(data[skip:offset])) + b''.join(suffix)
            return written, data[skip:], 0, len(suffix)
    raise hc.BindingError("Header extends beyond decoded BGZF payload")


def _same_file(binding):
    check(io.identity(binding['path']) == {k:v for k,v in binding.items() if k!='sha256'},
          "HC input changed during direct merge")


def merge(shards, groups, dictionary, final, *, output_bindings, interval_arguments,
          cuda_overlay, prefix, threads):
    """Validate, splice and digest a sequence of complete runs in dictionary order."""
    began = time.monotonic()
    check(type(threads) is int and 1 <= threads <= 16, "Invalid merge thread budget")
    check(2 <= len(groups) <= 48 and len(shards)==len(groups)==len(output_bindings)
          ==len(interval_arguments) and all(groups), "Incomplete HC stream inputs")
    axis = [name for name,_ in dictionary]
    check([k for g in groups for k in g]==axis and len(set(axis))==len(axis),
          "Consecutive complete contig groups required")
    readers = []
    for p,g,b,argument in zip(shards,groups,output_bindings,interval_arguments):
        check(str(Path(p).resolve(strict=True))==b['path'], "Incorrect shard path")
        _same_file(b)
        r = hc.Shard(p,g,dictionary,interval_argument=argument,cuda_overlay=cuda_overlay)
        try:
            r.header_bytes = r.stream.tell()
        finally:
            r.close()
        readers.append(r)
    first = readers[0]
    check(all(r.header==first.header and r.normalized_command==first.normalized_command
              for r in readers), "HC headers disagree")
    header = b''.join(first.header[:-1]+[r.command for r in readers]+first.header[-1:])
    final = Path(final)
    scan, evidence = native.build_scan(prefix, final.parent)
    expected = hashlib.sha256(header)
    count, copied, fallback = len(header), 0, 0
    with final.open('xb', buffering=1<<20) as out, ExitStack() as stack:
        for chunk in _encode(header):
            out.write(chunk)
        # One coordinator. Allocate dedicated FIFO streams only when permitted.
        rows = _Ordered(stack, threads >= 3)
        digest = _Ordered(stack, threads >= 4)
        per_shard = _Ordered(stack, threads >= 6)
        workers = threads - 1 - sum(int(x.pool is not None) for x in (rows,digest,per_shard))
        pool = stack.enter_context(ThreadPoolExecutor(workers)) if workers else None
        for r,b in zip(readers,output_bindings):
            raw = hashlib.sha256()
            parser = _Rows(r,scan)
            skip = r.header_bytes
            with r.path.open('rb', buffering=1<<20) as stream:
                for group,decoded in _slices(stream,pool,2*workers):
                    write, body, skip, n = _trim(group, decoded, skip)
                    raw.update(write if len(group)==n else b''.join(group))
                    out.write(write)
                    copied += n
                    if body:
                        rows.send(parser.consume, body)
                        digest.send(expected.update, body)
                        per_shard.send(r.body_sha.update, body)
                        count += len(body)
                raw.update(EOF_BLOCK)
            check(not skip and raw.hexdigest()==b['sha256'], "Source BGZF digest mismatch")
            _same_file(b)
            rows.drain()
            per_shard.drain()
            parser.finish()
            fallback += parser.fallback
        digest.drain()
        out.write(EOF_BLOCK)
        out.flush()
        os.fsync(out.fileno())
    evidence.update(scalar_batches=fallback, copied_body_blocks=copied, threads=threads)
    observed = set().union(*(r.observed_contigs for r in readers))
    return dict(status='raw_records_merged_complete_EOF_no_scientific_equivalence_claim',
                records=sum(r.rows for r in readers), decoded_sha256=expected.hexdigest(),
                header_sha256=hashlib.sha256(header).hexdigest(), header_bytes=len(header),
                decoded_bytes=count, all_gzip_sources_read_to_EOF_CRC=True,
                every_actual_HC_shard_command_header_preserved_raw=True,
                observed_contigs=[k for k in axis if k in observed], ordered_scan=evidence,
                shards=[dict(records=r.rows,body_ordered_sha256=r.body_sha.hexdigest())
                        for r in readers], wall_seconds=time.monotonic()-began)


def _sources():
    return [io.bound(p) for p in (Path(__file__), Path(hc.__file__), Path(native.__file__),
                                   Path(native.__file__).with_suffix('.c'), Path(io.__file__),
                                   Path(sys.executable).resolve())]


def _run(request, binding):
    check(io.digest(request)==binding, "Changed direct merge request")
    settings = json.loads(request.read_bytes())
    check(settings['sources']==_sources(), "Wrong worker helpers or Python interpreter")
    evidence = Path(settings['proof'])
    check(not evidence.exists() and not evidence.is_symlink(), "Existing direct merge proof")
    report = merge(**settings['options'])
    check(io.digest(request)==binding and settings['sources']==_sources(),
          "Direct merge assets changed during execution")
    report.update(request_sha256=binding, verified=True)
    io.atomic(evidence, report)


def stage(runner, api, shards, groups, dictionary, final, *, output_bindings,
          interval_arguments, cuda_overlay, threads):
    """Launch via Runner, including a normal output-binding check on resume."""
    state = runner.root/'stages/HaplotypeCaller_selection'
    request, proof = (state/('cuda_stream_'+name+'.private.json') for name in ('request','proof'))
    check(1 <= threads <= min(16,len(runner.cpuset)), "Invalid HC stream CPU budget")
    final = Path(final)
    check(not final.is_symlink() and final.is_absolute() and final.name.endswith('.g.vcf.gz'),
          "Expected an absolute run-local GVCF output")
    options = dict(shards=list(map(str,shards)), groups=groups, dictionary=dictionary,
                   final=str(final), output_bindings=output_bindings,
                   interval_arguments=interval_arguments, cuda_overlay=cuda_overlay,
                   prefix=str(runner.prefix), threads=threads)
    rc = runner.root/'stages/HaplotypeCaller_bgzip/complete.private.json'
    if rc.exists():
        check(request.is_file() and proof.is_file() and final.is_file(),
              "Missing direct merge outputs or request")
    else:
        check(not final.exists() and not proof.exists(), "Uncommitted direct merge output")
    config = dict(sources=_sources(), options=options, proof=str(proof))
    raw = json.dumps(config, sort_keys=True, allow_nan=False).encode('utf-8')
    hc._commit_owned_bytes(request,raw)
    binding = api.bound(request)
    check(binding['sha256']==hashlib.sha256(raw).hexdigest(), "Incorrect direct merge request")
    command = [sys.executable,'-I','-B',str(Path(__file__).resolve()),str(request),binding['sha256']]
    record = runner.stage('HaplotypeCaller_bgzip',[command],[final,proof],1)
    check(record['status']=='complete' and record['exit_codes']==[0] and
          len(record['outputs'])==2, "Incomplete compressed merge stage")
    product, evidence = record['outputs']
    check(api.verify(evidence)==proof.resolve() and api.verify(binding)==request.resolve(),
          "Wrong stream proof or request")
    check(product['path']==str(final.resolve()), "Wrong stream output")
    result = json.loads(proof.read_bytes())
    check(result['request_sha256']==binding['sha256'] and result['verified'] is True and
          result['all_gzip_sources_read_to_EOF_CRC'] is True and
          result['every_actual_HC_shard_command_header_preserved_raw'] is True and
          len(result['shards'])==len(shards) and result['decoded_bytes']>0 and
          sum(r['records'] for r in result['shards'])==result['records'],
          "Incomplete direct merge proof")
    for b in output_bindings:
        _same_file(b)
    result.update(compressed_output=product, stream_request=binding, stream_proof=evidence)
    return result


if __name__=='__main__':
    os.umask(0o077)
    _run(Path(sys.argv[1]),sys.argv[2])
