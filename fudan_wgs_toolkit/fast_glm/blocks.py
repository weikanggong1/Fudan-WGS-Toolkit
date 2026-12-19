"""Stream verified PLINK cache frames into cohort-specific sparse tests."""

from __future__ import annotations

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace as NS
import ctypes as ct
import hashlib
import json
import os
import subprocess
import tempfile
import time

import numpy as np
import zstandard
from scipy.special import gammaln, logsumexp

from ..cache_runtime.store import Container
from ..cache_runtime.portable import PortableMetadataReader
from ..cache_runtime import sparse_codec_fast as csr
from ..masks import (
    coding_masks,
    gene_assignments,
    VariantAnnotations,
    NONCODING_CATEGORIES,
    annotation_phred_matrix,
)
from .fast_engine import require as check
from .fast_io import digest

TEXT = (
    "GENCODE.Category",
    "GENCODE.EXONIC.Category",
    "GENCODE.Info",
    "MetaSVM",
    "CAGE",
    "DHS",
    "GeneHancer",
)
MIB = 2**20
MAX_MASKS = 4096
PACK_BYTES = 3072 * MIB
PREFETCH_BYTES = 3072 * MIB


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_bound(path, expected):
    data = path.read_bytes()
    check(sha(data) == expected, "checksum mismatch: " + path.name)
    return data


def dataset(root):
    ds = json.loads(read_bound(root / "dataset.json", (root / "COMPLETE").read_text().strip()))
    check(
        ds["preparation"]["completed"]
        and ds["preparation"]["source_format"] == "PLINK-BED-BIM-FAM",
        "incomplete PLINK dataset",
    )
    for key in ("sample_pairs", "sample_ids"):
        check(digest(root / ds[key]) == ds[key + "_sha256"], "root sample axis changed")
    return ds


@contextmanager
def chromosome(root, ds, chrom):
    (entry,) = [x for x in ds["chromosomes"] if x["name"] == str(chrom)]
    d = root / entry["container_directory"]
    md_path = root / entry["metadata_directory"]
    with PortableMetadataReader(md_path, d) as md:
        g = Container(d, expected_samples=md._array(md.manifest["source_sample_rows"]))
        check(
            md.manifest["genotype_manifest_sha256"] == entry["genotype_manifest_sha256"]
            and md._metadata_manifest_sha256 == entry["metadata_manifest_sha256"],
            "metadata binding differs",
        )
        pairs = md._array(md.manifest["sample_pairs"])
        check(
            digest(root / entry["sample_indices"]) == entry["sample_indices_sha256"],
            "sample map changed",
        )
        subset = np.load(root / entry["sample_indices"], allow_pickle=False)
        all_pairs = np.load(root / ds["sample_pairs"], allow_pickle=False, mmap_mode="r")
        check(
            subset.shape == (len(pairs),)
            and subset.dtype == np.int64
            and np.all((subset >= 0) & (subset < len(all_pairs)))
            and np.array_equal(pairs, all_pairs[subset]),
            "wrong chromosome sample map",
        )
        check(
            0 < md.n_samples < 2**29 and 0 < md.n_variants < 2**31, "unsupported cache dimensions"
        )
        yield NS(
            md=md,
            d=d,
            ds=ds,
            chrom=chrom,
            g=g.manifest,
            container=g,
            N=md.n_samples,
            M=md.n_variants,
            pairs=pairs,
            root=root,
            entry=entry,
        )


def _field(md, path, begin, end):
    return md.read_field(path, np.arange(begin, end, dtype=np.int64))


def _positions(a):
    pos = a.md.read_field("position")
    check(
        pos.shape == (a.M,) and np.all(pos > 0) and np.all(pos <= 2**31 - 1),
        "invalid variant positions",
    )
    return pos.astype(np.int32)


def _candidates(a):
    md, pos = a.md, _positions(a)

    def catalog_file(key):
        return json.loads(read_bound(a.root / a.entry[key], a.entry[key + "_sha256"]))

    catalog = catalog_file("gene_catalog")["jobs"]
    targets = {x["arguments"]["gene_name"] for x in catalog}
    promoter = np.zeros(a.M, dtype=bool)
    order = None if np.all(pos[1:] >= pos[:-1]) else np.argsort(pos, kind="stable")
    sorted_pos = pos if order is None else pos[order]
    for c, l, r in catalog_file("promoter_intervals"):
        if str(c).removeprefix("chr") == str(a.chrom):
            hit = slice(
                np.searchsorted(sorted_pos, l), np.searchsorted(sorted_pos, r, side="right")
            )
            promoter[hit if order is None else order[hit]] = True
    path = a.ds["annotation_catalog"]
    numeric = a.ds["annotation_names"]
    groups = defaultdict(list)
    coding = []
    catmap = {
        x: i
        for i, x in enumerate(
            (
                "",
                "upstream",
                "downstream",
                "UTR3",
                "UTR5",
                "UTR5;UTR3",
                "ncRNA_exonic",
                "ncRNA_exonic;splicing",
                "ncRNA_splicing",
                "splicing",
                "exonic;splicing",
            )
        )
    }
    for l in range(0, a.M, 500000):
        r = min(a.M, l + 500000)
        passed = _field(md, a.ds["qc_path"], l, r) == "PASS"
        alleles = _field(md, "allele", l, r)
        snv = np.fromiter((len(x) == 3 and x[1] == "," for x in alleles), bool, count=r - l)
        strings = {}
        for k in TEXT:
            values = np.asarray(_field(md, path[k], l, r), dtype=object)
            values[np.isin(values, ["NA", ".", None])] = ""
            strings[k] = values
        code = np.fromiter((catmap.get(z, 0) for z in strings[TEXT[0]]), dtype="u1", count=r - l)
        base = passed & snv
        for cat in NONCODING_CATEGORIES + ("ncRNA",):
            key = "GENCODE.Info"
            if cat == "upstream":
                keep = code == 1
            elif cat == "downstream":
                keep = code == 2
            elif cat == "UTR":
                keep = (code >= 3) & (code <= 5)
            elif cat == "ncRNA":
                keep = (code >= 6) & (code <= 8)
            elif cat.startswith("promoter_"):
                keep = promoter[l:r] & (strings[cat.split("_")[1]] != "")
            else:
                key = "GeneHancer"
                keep = (strings[key] != "") & (strings[cat.split("_")[1]] != "")
            rows = np.flatnonzero(base & keep)
            for i, names in zip(rows.tolist(), gene_assignments(cat, strings[key][rows])):
                for name in names:
                    if name in targets:
                        groups[name, cat].append(i + l)
        i = np.flatnonzero(passed & ((strings[TEXT[1]] != "") | (code >= 7)))
        coding.append(((i + l).astype("i4"), *[strings[k][i] for k in (TEXT[0], TEXT[1], TEXT[3])]))

    del strings, code, base, promoter, passed
    rows, category, exonic, meta = [np.concatenate(vals) for vals in zip(*coding)]
    del coding
    cpos = pos[rows]
    if np.any(cpos[1:] < cpos[:-1]):
        order = np.argsort(cpos, kind="stable")
        cpos, rows, category, exonic, meta = (
            v[order] for v in (cpos, rows, category, exonic, meta)
        )
    jobs = []
    for record in catalog:
        kind, args = record["kind"], record["arguments"]
        gene = args["gene_name"]
        if kind == "coding":
            lo, hi = args["start"], args["end"]
            x, y = np.searchsorted(cpos, lo), np.searchsorted(cpos, hi, side="right")
            data = VariantAnnotations(
                cpos[x:y],
                np.full(y - x, "PASS"),
                {TEXT[0]: category[x:y], TEXT[1]: exonic[x:y], TEXT[3]: meta[x:y]},
            )
            masks = coding_masks(data, gene, lo, hi, variant_type="variant", include_ptv=True)
            for cat, ind in masks.items():
                jobs.append((kind, gene, cat, rows[x:y][ind]))
        else:
            check(
                kind in ("noncoding", "ncrna") and not args.get("start") and not args.get("end"),
                "unsupported gene catalog",
            )
            for cat in NONCODING_CATEGORIES if kind == "noncoding" else ("ncRNA",):
                jobs.append((kind, gene, cat, np.asarray(groups[gene, cat], dtype="i4")))
    del groups, rows, category, exonic, meta, cpos
    check(len({(k, g, c) for k, g, c, _ in jobs}) == len(jobs), "duplicate mask key")
    # Keep physical indices only once, even for overlapping gene sets.
    candidates = [rr for *_, rr in jobs if len(rr) >= 2]
    if not candidates:
        return NS(row=np.empty(0, dtype="i4"))
    unique = np.unique(np.concatenate(candidates))
    weighted = np.zeros(len(unique), dtype=bool)
    mapped = []
    for ix, (kind, gene, cat, rr) in enumerate(jobs):
        if len(rr) < 2:
            continue
        ii = np.searchsorted(unique, rr).astype("i4")
        mapped.append((ix, kind, gene, cat, ii))
        if kind != "coding":
            weighted[ii] = True
    del jobs

    names = []
    if weighted.any():
        selected = unique[weighted].astype(np.int64)
        cols = {k: md.read_field(path[k], selected) for k in numeric}
        values, names = annotation_phred_matrix(cols, numeric)
        # A zero diversity PHRED gives a positive infinite complementary
        # PHRED, whose rank weight is exactly one. Validate raw channels
        # only for columns actually used by the cohort.
        check(len(names) > 0, "missing functional weights")
        annotation = np.zeros((len(unique), len(names)))
        annotation[weighted] = values
    else:
        annotation = np.empty((len(unique), 0))
    return NS(row=unique, pos=pos[unique], jobs=mapped, anno=annotation, names=names)


def _mapping(a, groups):
    sizes = np.asarray([len(x) for x in groups], dtype="i4")
    mp = np.full((a.N, len(groups)), -1, dtype="i4")
    for i, rows in enumerate(groups):
        check(
            len(rows) and rows[0] >= 0 and rows[-1] < a.N and np.all(rows[1:] > rows[:-1]),
            "invalid cohort rows",
        )
        mp[rows, i] = np.arange(len(rows), dtype="i4")
    return sizes, mp


def _log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


@lru_cache(maxsize=1)
def _native():
    src = Path(__file__).with_name("compact_calls.cpp")
    root = Path(
        os.getenv(
            "WGS_FAST_CACHE", str(Path(tempfile.gettempdir()) / ("gene-blocks-" + str(os.getuid())))
        )
    )
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    check(
        root.stat().st_uid == os.getuid() and not root.stat().st_mode & 0o022, "unsafe native cache"
    )
    target = root / (
        "compact_calls_" + sha(src.read_bytes() + os.uname().machine.encode())[:20] + ".so"
    )
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=root) as temp:
            so = Path(temp) / "build.so"
            subprocess.run(
                [
                    os.getenv("CXX", "g++"),
                    "-O3",
                    "-std=c++17",
                    "-fPIC",
                    "-shared",
                    str(src),
                    "-o",
                    str(so),
                ],
                check=True,
            )
            os.replace(so, target)
    dll = ct.CDLL(str(target))
    dll.keep_calls.argtypes = [ct.c_int] * 5 + [ct.c_int64] + [ct.c_void_p] * 10
    dll.gather.argtypes = [ct.c_int] * 5 + [ct.c_void_p] * 8
    return dll


def _ptr(*arr):
    check(all(x.flags.c_contiguous and x.dtype.isnative for x in arr), "invalid native array")
    return [x.ctypes.data for x in arr]


def _hwe_fail(n, r, h):
    # Two-sided conditional test. Most sites pass by the observed probability alone.
    def lp(n, r, h):
        u = (r - h) // 2
        f = gammaln
        return (
            f(n + 1)
            + h * np.log(2.0)
            - f(u + 1)
            - f(h + 1)
            - f(n - u - h + 1)
            - f(2 * n + 1)
            + f(r + 1)
            + f(2 * n - r + 1)
        )

    ll = lp(n, r, h)
    lim = np.log(1e-100)
    failed = ll + np.log(r // 2 + 1) < lim
    for i in np.flatnonzero((ll < lim) & ~failed):
        pp = lp(n[i], r[i], np.arange(r[i] % 2, r[i] + 1, 2))
        failed[i] = logsumexp(pp[pp <= ll[i] + 1e-7]) < lim
    return failed


def _progress(stage, chrom, done, total, start, previous):
    now = time.monotonic()
    if done == total or now - previous >= 30:
        _log(stage, "chr", chrom, done, "/", total, "elapsed s", round(now - start, 1))
        return now
    return previous


def _take(fd, a, n):
    b = os.pread(fd, int(n), int(a))
    check(len(b) == n, "short cache read")
    return b


def _ordered_frames(frames, ids, metadata, worker, threads, audit):
    """Bound raw buffers and pending decoded payloads, consume in immutable order."""
    capacity = min(threads, 8)
    waiting = deque()
    peak = active = window = 0
    j = 0
    # Cost includes compressed input, the authenticated raw frame, validation
    # scratch, and both the candidate compact buffer and its retained copy.
    with ThreadPoolExecutor(capacity) as pool:
        next_row = None
        while waiting or j < len(ids):
            while j < len(ids) and len(waiting) < 2 * capacity:
                fr = frames[ids[j]]
                if next_row is None:
                    next_row = metadata(fr)
                cost = int(fr["size"]) + 3 * int(next_row["csr_meta"]["raw_bytes"]) + MIB
                if waiting and active + cost > PREFETCH_BYTES:
                    break
                waiting.append((pool.submit(worker, j, next_row), cost))
                active += cost
                peak = max(peak, active)
                window = max(window, len(waiting))
                j += 1
                next_row = None
            task, cost = waiting.popleft()
            yield task.result()
            del task
            active -= cost
    audit.update(max_prefetch_frames=window, max_prefetch_budget_bytes=peak)


def _verified_small(a, name, max_size):
    # On shared filesystems avoid tens of thousands of tiny random metadata
    # reads. Do not map full genotype payloads or unexpectedly large streams.
    p = a.d / name
    expected = a.g.get("files_sha256", {}).get(name)
    if expected and p.stat().st_size <= max_size:
        return memoryview(read_bound(p, expected))
    return None


def _from_stream(raw, fd, start, length):
    if raw is None:
        return _take(fd, start, length)
    i, n = int(start), int(length)
    view = raw[i : i + n]
    check(len(view) == n, "short metadata stream")
    return view.tobytes()


def _decode(a, container, unique, sizes, mp, threads, store, audit, single):
    """Visit only frames with candidate rows. Keep one shared rare-site payload."""
    began = last_update = time.monotonic()
    native = _native()
    frames = container.index
    ids, nr = np.unique(unique // a.g["chunk"], return_counts=True)
    ends = np.cumsum(nr)
    stats = np.empty((len(unique), len(sizes), 4), dtype="<i4")
    ptr = np.empty(len(unique) + 1, dtype="<i8")
    ptr[0] = 0
    offset = 0
    if not single:
        _log("decoding chr", a.chrom, "frames", len(ids), "candidate rows", len(unique))
    if not hasattr(a, "streams"):
        a.streams = tuple(_verified_small(a, k, 192 * MIB) for k in ("headers.bin", "counts.bin"))
    headers, compressed_counts = a.streams
    with ExitStack() as s:
        hd, fd, cd = [
            s.enter_context(open(a.d / name, "rb", buffering=0)).fileno()
            for name in ("headers.bin", "data.bin", "counts.bin")
        ]

        def metadata(fr):
            meta = json.loads(_from_stream(headers, hd, fr["header_offset"], fr["header_size"]))
            cm = meta["csr_meta"]
            m = int(fr["m"])
            check(
                cm["n"] == a.N
                and cm["m"] == m
                and cm["version"] in (1, 2)
                and cm["compressed_sha256"] == fr["payload_sha"].decode()
                and cm["raw_bytes"] == 4 * (m + 1) + (3 if a.N < 65536 else 5) * cm["nnz"]
                and 0 <= cm["nnz"] <= m * a.N,
                "frame mismatch",
            )
            return meta

        def read(j, meta):
            stop = ends[j]
            begin = stop - nr[j]
            fr = frames[ids[j]]
            cm = meta["csr_meta"]
            m = int(fr["m"])
            data = _take(fd, fr["offset"], fr["size"])
            where, idx, values = csr.decode_compact(
                data, cm, max_raw_bytes=4 * (m + 1) + 5 * m * a.N
            )
            del data
            encoded = _from_stream(compressed_counts, cd, fr["counts_offset"], fr["counts_size"])
            check(
                sha(encoded) == fr["counts_sha"].decode() == meta["counts_compressed_sha256"]
                and zstandard.frame_content_size(encoded) == 24 * m,
                "frame counts mismatch",
            )
            raw = zstandard.ZstdDecompressor().decompress(
                encoded, max_output_size=24 * m, allow_extra_data=False
            )
            check(sha(raw) == meta["counts_raw_sha256"], "bad frame counts")
            counts = np.frombuffer(raw, dtype="<i8")
            check(
                len(counts) == 3 * m and idx.dtype in (np.uint16, np.uint32), "invalid frame layout"
            )
            idx = idx.astype("u4", copy=False)
            local = unique[begin:stop] - int(fr["start"])
            check(local.dtype == np.int32 and np.all((local >= 0) & (local < m)), "bad local row")
            # At most the original events of retained rows, even when allele-flipped.
            buf = np.empty(int(np.sum(where[local + 1] - where[local], dtype="i8")), dtype="<u4")
            p = np.empty(len(local) + 1, dtype="<i8")
            rc = native.keep_calls(
                a.N,
                len(sizes),
                m,
                len(local),
                int(single),
                len(buf),
                *_ptr(where, idx, values, local, mp, sizes, counts, stats[begin:stop], buf, p),
            )
            check(rc == 0 and p[-1] <= len(buf), f"frame {ids[j]} row reduction error {rc}")
            return begin, stop, p[1:], buf[: p[-1]].copy()

        stream = _ordered_frames(frames, ids, metadata, read, threads, audit)
        for j, (begin, stop, ends_local, part) in enumerate(stream, 1):
            check(store.write(memoryview(part)) == part.nbytes, "sparse staging write failed")
            ptr[begin + 1 : stop + 1] = ends_local + offset
            offset += len(part)
            del part
            if not single:
                last_update = _progress("frame decode", a.chrom, j, len(ids), began, last_update)
    del headers, compressed_counts
    store.flush()
    check(ptr[-1] == offset and np.all(ptr[:-1] <= ptr[1:]), "bad compact offsets")
    audit["decode_s"] = time.monotonic() - began
    return (
        stats,
        ptr,
        (np.memmap(store, dtype="<u4", mode="r", shape=(offset,)) if offset else np.empty(0, "u4")),
    )


def _group_jobs(jobs, usable, flag, lens, batch_masks):
    # Never split a coding record: missense is recombined with disruptive_missense.
    groups = {}
    for ix, kind, gene, cat, indices in jobs:
        rr = indices[usable[indices]]
        if len(rr) < 2:
            continue
        rr = rr[np.argsort(flag[rr], kind="stable")]
        groups.setdefault((kind, gene), []).append((ix, kind, gene, cat, rr))
    limit = MAX_MASKS if batch_masks is None else min(MAX_MASKS, batch_masks)
    batch = []
    budget = 0
    for block in groups.values():
        cost = sum(int(lens[r].sum(dtype="i8")) * 5 + len(r) * 208 for *_, r in block)
        if batch and (len(batch) + len(block) > limit or budget + cost > PACK_BYTES):
            yield batch
            batch = []
            budget = 0
        batch.extend(block)
        budget += cost
    if batch:
        yield batch


def _pack(a, data, mp, ndx, threads, *, jobs=None, single=False):
    stats, src, packed = data
    alt, na, het, lens = stats[:, ndx].T
    remap = np.ascontiguousarray(mp[:, ndx])
    n = int((remap >= 0).sum())
    called = n - na
    ref = 2 * called - alt
    freq = np.divide(ref, 2 * called, out=np.zeros(len(ref)), where=called > 0)
    maf = np.minimum(freq, 1.0 - freq)
    mac = np.minimum(alt, ref)
    flip = np.ascontiguousarray(alt > ref, dtype="u1")
    use = (na * 10 <= n) & ((mac >= 20) if single else ((maf > 0) & (maf < 0.01)))
    for i in range(0, len(use), 250000):
        ix = i + np.flatnonzero(use[i : i + 250000])
        use[ix] &= ~_hwe_fail(called[ix].astype("i8"), mac[ix].astype("i8"), het[ix].astype("i8"))
    native = _native()

    def gather_rows(rows):
        ptr = np.empty(len(rows) + 1, dtype="<i8")
        ptr[0] = 0
        np.cumsum(lens[rows], dtype="<i8", out=ptr[1:])
        idx = np.empty(ptr[-1], dtype="i4")
        state = np.empty(ptr[-1], dtype="u1")
        args = _ptr(rows, remap, src, packed, ptr, idx, state, flip)

        def part(j):
            rc = native.gather(a.N, n, j, min(j + 4096, len(rows)), len(use), *args)
            check(not rc, f"inconsistent cohort extraction ({rc})")

        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(part, range(0, len(rows), 4096)))
        return NS(
            chromosome=str(a.chrom),
            n=n,
            m=len(rows),
            nnz=len(idx),
            ptr=ptr,
            idx=idx,
            state=state,
            maf=maf[rows],
            mac=mac[rows],
            missing=na[rows],
            alt_af=1.0 - freq[rows],
            flip=flip[rows],
        )

    if single:
        rows = np.flatnonzero(use).astype("i4")
        if len(rows):
            block = gather_rows(rows)
            block.row = jobs.row[rows]
            block.pos = jobs.pos[rows]
            block.alleles = a.md.read_ref_alt(block.row)
            yield block
        return
    flag = np.where(flip, 2, (na / n >= 0.01).astype(int))
    for group in _group_jobs(jobs.jobs, use, flag, lens, MAX_MASKS):
        rows = np.concatenate([r for *_, r in group])
        block = gather_rows(rows)
        block.row, block.pos = jobs.row[rows], jobs.pos[rows]
        block.anno, block.annotation_names = jobs.anno[rows], jobs.names
        block.jobs = []
        off = 0
        for ix, kind, gene, cat, ii in group:
            block.jobs.append(
                dict(
                    id=f"M{ix:05d}",
                    kind=kind,
                    gene_name=gene,
                    category=cat,
                    m=len(ii),
                    start=off,
                    stop=off + len(ii),
                )
            )
            off += len(ii)
        yield block


def iter_blocks(a, groups, threads, *, single=False):
    """Decode a frame once per group batch and reuse it for all traits."""
    if single:
        pos = _positions(a)

        def candidates():
            # Bound the transient common-variant pool even for large N.
            step = a.g["chunk"] * max(1, min(16, (256 << 20) // (a.N * a.g["chunk"])))
            for i in range(0, a.M, step):
                qc = _field(a.md, a.ds["qc_path"], i, min(i + step, a.M))
                rows = (i + np.flatnonzero(qc == "PASS")).astype("i4")
                if len(rows):
                    yield NS(row=rows, pos=pos[rows])

    else:
        selected = _candidates(a)

        def candidates():
            yield selected

    # Reuse cohort maps over every input window. Bound their combined width.
    for first in range(0, len(groups), 32):
        sizes, mp = _mapping(a, groups[first : first + 32])
        for jobs in candidates():
            if not len(jobs.row):
                continue
            with tempfile.TemporaryFile(mode="w+b") as tmp:
                data = _decode(a, a.container, jobs.row, sizes, mp, threads, tmp, {}, single)
                for j in range(len(sizes)):
                    for block in _pack(a, data, mp, j, threads, jobs=jobs, single=single):
                        yield first + j, block
                del data
