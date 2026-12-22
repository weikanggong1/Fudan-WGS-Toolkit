"""Bounded native scan of disjoint, consecutive GVCF runs, with raw-byte output."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import gzip
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import zlib


class Cursor(ct.Structure):
    _fields_ = [('index', ct.c_uint64), ('pos', ct.c_uint64),
                ('block_end', ct.c_uint64), ('rows', ct.c_uint64)]


def build_scan(prefix, work):
    """Compile the packaged scanner privately, never load an old cached binary."""
    prefix = Path(prefix)
    cc = next((p for p in (prefix/'bin/x86_64-conda-linux-gnu-gcc',
                            prefix/'bin/gcc', Path('/usr/bin/cc')) if p.is_file()), None)
    if cc is None:
        raise FileNotFoundError('A C compiler is required for ordered HaplotypeCaller merging')
    src = Path(__file__).with_suffix('.c')
    source = src.read_bytes()
    # The loader retains a mapped inode. On NFS an unlinked, mapped library
    # can keep a temporary directory nonempty until the process exits.
    fd, path = tempfile.mkstemp(prefix='hc-scan-', suffix='.so', dir=work)
    os.close(fd)
    lib = Path(path)
    try:
        env = dict(os.environ, PATH=f'{prefix}/bin:/usr/bin:/bin', TMPDIR=str(lib.parent))
        subprocess.run([str(cc), '-std=c99', '-O3', '-fPIC', '-shared', '-x', 'c', '-',
                        '-o', str(lib)], input=source, env=env, check=True)
        scan = ct.CDLL(str(lib)).hc_scan
        evidence = dict(source_sha256=hashlib.sha256(source).hexdigest(),
                        library_sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),
                        compiler=str(cc))
    finally:
        lib.unlink(missing_ok=True)
    scan.restype = ct.c_int
    scan.argtypes = (ct.c_char_p, ct.c_size_t, ct.c_size_t, ct.POINTER(ct.c_char_p),
                     ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_uint64), ct.c_size_t,
                     ct.POINTER(ct.c_ubyte), ct.POINTER(Cursor))
    return scan, evidence


def _batch(reader, size):
    chunk = reader.stream.read(size)
    # At most one row straddles the end of a batch. _line enforces a hard
    # cap on this read. The parser checks the full joined line size again.
    return chunk if not chunk or chunk.endswith(b'\n') else chunk + reader._line()


def copy_ordered(readers, write, observe, prefix, work, *, batch_size=1 << 20):
    """Each partition owns a sequence of whole contigs in reference order.

    One read ahead overlaps decompression with parsing, two SHA updates and
    the write. The last read of every member still passes through gzip's EOF
    and CRC checks. The helper never invokes a formatter or re-encodes a row.
    """
    scan, evidence = build_scan(prefix, work)
    count = fallback = 0
    with ThreadPoolExecutor(max_workers=1) as pool:
        for reader in readers:
            labels = tuple(name.encode('utf-8') for name in reader.contigs)
            n = len(labels)
            names = (ct.c_char_p*n)(*labels)
            widths = (ct.c_size_t*n)(*map(len, labels))
            lengths = (ct.c_uint64*n)(*(reader.length[k] for k in reader.contigs))
            seen = (ct.c_ubyte*n)()
            cursor = Cursor()
            pending = pool.submit(_batch, reader, batch_size)
            while True:
                data = pending.result()
                if not data:
                    break
                pending = pool.submit(_batch, reader, batch_size)
                previous = cursor.rows
                if not scan(data, len(data), reader.maximum_line, names, widths,
                            lengths, n, seen, ct.byref(cursor)):
                    # The regular reader decides unusual integer spellings
                    # and diagnoses bad input. The native cursor is unchanged.
                    fallback += 1
                    if cursor.rows:
                        name = reader.contigs[cursor.index]
                        reader.last = (reader.rank[name], cursor.pos)
                        reader.last_refblock_contig = name if cursor.block_end else None
                        reader.last_refblock_end = cursor.block_end or None
                    reader.rows = cursor.rows
                    start = 0
                    while start < len(data):
                        end = data.find(b'\n', start) + 1
                        reader.accept(data[start:end])
                        start = end
                    index = reader.last[0] - reader.rank[reader.contigs[0]]
                    cursor = Cursor(index, reader.last[1], reader.last_refblock_end or 0, reader.rows)
                count += cursor.rows - previous
                reader.body_sha.update(data)
                write(data)
                observe()
            reader.observed_contigs.update(k for i, k in enumerate(reader.contigs) if seen[i])
            reader.rows = cursor.rows
    evidence.update(scalar_batches=fallback, batch_bytes=batch_size)
    return count, evidence


def _bgzf_batches(stream):
    """Use BGZF BSIZE boundaries, not guessed offsets in the compressed bytes."""
    members = []
    while True:
        header = stream.read(18)
        if not header:
            break
        # htslib's bgzip emits a 6-byte XLEN containing exactly the BC subfield.
        if (len(header) != 18 or header[:4] != b'\x1f\x8b\x08\x04'
                or header[10:16] != b'\x06\x00BC\x02\x00'):
            raise gzip.BadGzipFile('Invalid BGZF member header')
        size = int.from_bytes(header[16:18], 'little') + 1
        if size < 28:
            raise gzip.BadGzipFile('Invalid BGZF block size')
        tail = stream.read(size-18)
        if len(tail) != size-18:
            raise EOFError('Truncated BGZF member')
        members.append(header+tail)
        if len(members) == 32:
            yield members
            members = []
    if members:
        yield members


def _inflate(members):
    decoded = []
    for member in members:
        # zlib's gzip mode validates the member's CRC32 and ISIZE. Also
        # require BSIZE to cover exactly one stream and no trailing bytes.
        d = zlib.decompressobj(31)
        raw = d.decompress(member, 65537)
        if len(raw) > 65536 or not d.eof or d.unused_data or d.unconsumed_tail:
            raise gzip.BadGzipFile('Inconsistent BGZF member extent')
        decoded.append(raw)
    return b''.join(decoded)


def decoded_bgzf(path, workers):
    """Bounded ordered readback. Reaching EOF requires all futures to succeed."""
    with Path(path).open('rb', buffering=1 << 20) as stream, ThreadPoolExecutor(workers) as pool:
        todo = deque()
        for group in _bgzf_batches(stream):
            todo.append(pool.submit(_inflate, group))
            if len(todo) >= 2*workers:
                yield todo.popleft().result()
        while todo:
            yield todo.popleft().result()
