"""Flat, memory-mappable synthetic genotype input shared across traits.

The native decoder is compiled on demand under WGS_FAST_CACHE.
The output stores only genotype inputs and identities. No phenotype, score,
covariance or test result is read. Always check the exact sample axis before
using the index with a new input: FastIndex(path, axis_sha256=axis_digest).
"""
import argparse
import csv
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import cached_property

import numpy as np

TYPES = dict(ptr="<i8", idx="<i4", state="u1", maf="<f8", pos="<i4",
             row="<i4", mac="<i4", missing="<i4")
BLOCKS = ("single", "gene")
FORMAT = "synthetic-flat-csc-v1"
INT_MAX = 2**31 - 1


def check(value, msg):
    if not value:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_bound(path, digest):
    data = path.read_bytes()
    check(sha(data) == digest, f"SHA mismatch: {path}")
    return data


def dump(path, data):
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()
    path.write_bytes(payload)
    return sha(payload)


def axis_digest(fid, iid):
    """Canonical SHA of the two input columns in their given order."""
    check(len(fid) == len(iid) and len(fid) > 0, "bad axes")
    h = hashlib.sha256()
    for f, i in zip(fid, iid):
        h.update(f"{f}\t{i}\n".encode("ascii"))
    return h.hexdigest()


def _native(stem):
    import subprocess
    import tempfile
    import platform
    source = Path(__file__).with_name(stem+".cpp")
    cache = Path(os.environ.get("WGS_FAST_CACHE", Path.home()/".cache"/"fudan-wgs-fast"))
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    key = sha(source.read_bytes()+platform.machine().encode())[:20]
    binary = cache/(stem+"_"+key+".so")
    if not binary.is_file():
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            path = Path(temp)/"stage.so"
            extra = ["-l:libzstd.so.1", "-lcrypto"] if stem == "prepared_decode" else []
            subprocess.run([os.getenv("CXX","g++"), "-O3", "-std=c++17", "-fPIC",
                            "-shared", str(source), "-o", str(path), *extra], check=True)
            os.replace(path, binary)
    return ctypes.CDLL(str(binary))

def _shape(k, meta):
    if k in ("idx", "state"):
        return meta["nnz"]
    return meta["m"] + int(k == "ptr")


class Block:
    def __init__(self, folder, meta, chromosome):
        self.path = folder
        self.m, self.nnz = meta["m"], meta["nnz"]
        self.chromosome, self.meta = chromosome, meta
        for k, dtype in TYPES.items():
            a = np.memmap(folder / (k + ".bin"), dtype=dtype, mode="r")
            check(a.size == _shape(k, meta), f"{k} length mismatch")
            setattr(self, k, a)
        check(self.ptr[0] == 0 and self.ptr[-1] == self.nnz and
              np.all(self.ptr[1:] > self.ptr[:-1]), "bad pointers")
        self.jobs = json.loads(read_bound(folder / "jobs.json", meta["jobs_sha256"]))
        j = 0
        for job in self.jobs:
            check(job["start"] == j and job["stop"] == j + job["m"] and
                  self.ptr[job["stop"]] - self.ptr[j] == job["nnz"], "bad job")
            j = job["stop"]
        check(j == self.m, "incomplete jobs")

    def slice(self, a, b):
        """Zero-copy payload and local int32 pointers for [a,b)."""
        check(0 <= a < b <= self.m, "bad column interval")
        p = self.ptr[a:b+1]
        lo, hi = int(p[0]), int(p[-1])
        check(hi-lo <= INT_MAX, "slice too large for int32 pointers")
        return (p-p[0]).astype("<i4"), self.idx[lo:hi], self.state[lo:hi], self.maf[a:b]

    @cached_property
    def alleles(self):
        data = read_bound(self.path / "alleles.tsv", self.meta["alleles_sha256"])
        pairs = data.decode("ascii").splitlines()
        check(len(pairs) == self.m, "allele length mismatch")
        ref, alt = zip(*(x.split("\t") for x in pairs))
        return np.asarray(ref, dtype=object), np.asarray(alt, dtype=object)

    @cached_property
    def variants(self):
        ids = np.asarray([f"SIMV{self.chromosome}_{int(r):012d}" for r in self.row], dtype=object)
        return ids, *self.alleles

    def verify(self, workers=8):
        """Optional full verification, in addition to shape checks on open."""
        def verify_slice(rec):
            check(_slice_sha(self.__dict__, rec) == rec["sha256"], "flat payload checksum mismatch")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(verify_slice, self.meta["parts"]))
        _ = self.alleles


class FastIndex:
    def __init__(self, path, axis_sha256=None, *, verify=False):
        self.path = Path(path)
        self.manifest = m = json.loads((self.path / "manifest.json").read_bytes())
        check(m["format"] == FORMAT and m["complete"] and m["synthetic"], "incomplete input")
        self.axis_sha256 = m["sample_axis_sha256"]
        check(axis_sha256 is None or self.axis_sha256 == axis_sha256, "sample axis mismatch")
        self.n, self.chromosome = m["n"], m["chromosome"]
        for kind in BLOCKS:
            block = Block(self.path / kind, m[kind], self.chromosome)
            block.n = self.n
            setattr(self, kind, block)
            if verify:
                block.verify()


def _slice_sha(arrays, part):
    a, b = part["start"], part["stop"]
    lo, hi = part["lo"], part["hi"]
    # No adjacent thread owns a shared boundary in the pointer digest.
    return {k: sha(arrays[k][lo:hi] if k in ("idx", "state") else
                   arrays[k][a+1:b+1] if k == "ptr" else arrays[k][a:b]) for k in TYPES}


def _meta(path, jobs, n, chrom, axis, total):
    rows, maf, pos, alleles = [], [], [], []
    prefix = "SIMV" + chrom + "_"
    for j in jobs:
        check(j["n"] == n and j["chromosome"] == chrom and j["fid_iid_sha256"] == axis and
              j["genotype"] == "payload.csc" and re.fullmatch("[MS][0-9]+", j["id"]) and
              j["variants"] == j["id"] + ".variants.csv", "job identity mismatch")
        raw = read_bound(path / j["variants"], j["variants_sha256"])
        it = csv.reader(io.StringIO(raw.decode("ascii")))
        check(next(it) == ["variant_id", "maf", "ref", "alt", "position"], "bad header")
        start = len(rows)
        for variant, f, ref, alt, bp in it:
            if not (variant.startswith(prefix) and len(variant) == len(prefix)+12 and
                    ref and alt and "\t" not in ref+alt and "\n" not in ref+alt):
                raise ValueError("unexpected simulated variant")
            rows.append(int(variant[-12:]))
            maf.append(float(f))
            pos.append(int(bp))
            alleles.append(ref+"\t"+alt+"\n")
        check(len(rows)-start == j["m"] and sha(np.asarray(rows[start:], dtype="<i8")) == j["rows_sha256"],
              "variant axis mismatch")
    check(min(rows) >= 0 and max(rows) < total and 0 < min(pos) <= max(pos) <= INT_MAX, "bad position")
    return rows, maf, pos, "".join(alleles).encode("ascii")


def _plan(root):
    meta = {k: dict(m=0, nnz=0, parts=[]) for k in BLOCKS}
    plan = []
    for q, s in enumerate(root["shards"]):
        kind = {"individual":"single", "gene":"gene"}[s["kind"]]
        check(s["id"] == f"{q:06d}" and s["manifest"] == f"shards/{q:06d}/manifest.json", "shard order")
        nnz, rem = divmod(s["payload_bytes"] - 4*(s["columns"] + s["jobs"]), 12)
        check(rem == 0 and nnz > 0, "bad shard byte count")
        t = meta[kind]
        part = dict(start=t["m"], stop=t["m"]+s["columns"], lo=t["nnz"], hi=t["nnz"]+nnz)
        plan.append((kind, part, s))
        t.update(m=part["stop"], nnz=part["hi"])
        t["parts"].append(part)
    check(meta["single"]["m"] == root["single_exported"] and
          meta["gene"]["m"] == root["mask_columns"], "bad declared column count")
    return meta, plan


def _allocate(out, meta):
    arrays = {}
    for kind in BLOCKS:
        folder = out / kind
        folder.mkdir()
        arrays[kind] = {k: np.memmap(folder/(k+".bin"), dtype=dt, mode="w+",
                                    shape=(_shape(k, meta[kind]),)) for k,dt in TYPES.items()}
        arrays[kind]["ptr"][0] = 0
    return arrays


def _get_jobs(panel, root, kind, part, s):
    path = panel / s["manifest"]
    doc = json.loads(read_bound(path, s["sha256"]))
    check(doc["complete"] and doc["shard"] == s["id"] and
          doc["binding_sha256"] == root["binding_sha256"], "shard binding mismatch")
    jobs, q, a, lo = [], 0, part["start"], part["lo"]
    for j in doc["jobs"]:
        check(j["p_offset"] == q and j["nnz_offset"] == lo-part["lo"] and
              j["shard"] == s["id"] and (j["kind"] == "individual") == (kind == "single"),
              "bad job offsets")
        rec = {k:j[k] for k in ("id", "kind", "gene_name", "category", "m", "nnz",
                                "shard", "observed_mac", "imputed_calls")}
        rec.update(start=a, stop=a+j["m"], nnz_offset=lo)
        jobs.append(rec)
        q += j["m"]+1
        a += j["m"]
        lo += j["nnz"]
    check(a == part["stop"] and lo == part["hi"] and len(jobs) == s["jobs"], "job lengths")
    return path.parent, doc, jobs


def build(panel, out, workers, expected_manifest=None):
    start = time.perf_counter()
    raw = (panel/"manifest.json").read_bytes()
    root = json.loads(raw)
    check(expected_manifest is None or sha(raw) == expected_manifest, "unrecognized source manifest")
    check(root["format"] == "synthetic-panel-csc-sharded-v1" and root["complete"] and root["synthetic"]
          and not root["partial_by_request"] and root["imputation"] == "mean" and
          root["allele"] == "ALT (minor, ties included)" and root["n"] < INT_MAX//2 and
          root["total_sites"] < INT_MAX and 1 <= workers <= 32, "unsupported panel")
    meta, plan = _plan(root)
    lib = _native("fast_index")
    fn = lib.unpack_csc
    fn.argtypes = [ctypes.c_int]*2 + [ctypes.c_void_p]*7
    fn.restype = ctypes.c_int
    out.mkdir(mode=0o700, parents=True)
    arrays = _allocate(out, meta)

    def convert(item):
        kind, part, s = item
        pdir, doc, jobs = _get_jobs(panel, root, kind, part, s)
        arr = arrays[kind]
        a, b, lo, hi = (part[k] for k in ("start", "stop", "lo", "hi"))
        m = b-a
        def payload(key, dtype, length):
            file = pdir / "payload.csc" / key
            d = np.fromfile(file, dtype=dtype)
            check(len(d) == length and sha(d) == doc["payload_sha256"][key], f"corrupt CSC: {key}")
            return d

        p = payload("p.i32", "<i4", m+len(jobs))
        ptr = np.zeros(m+1, dtype="<i8")
        for t, job in enumerate(jobs):
            aa, bb = job["start"]-a, job["stop"]-a
            check(p[aa+t] == 0 and p[bb+t] == job["nnz"], "bad CSC boundaries")
            ptr[aa+1:bb+1] = p[aa+t+1:bb+t+1].astype("<i8") + job["nnz_offset"]-lo
        check(ptr[-1] == hi-lo and np.all(np.diff(ptr)>0), "invalid CSC pointers")
        arr["ptr"][a+1:b+1] = ptr[1:]+lo
        rows, maf, pos, alleles = _meta(pdir, doc["jobs"], root["n"], root["chromosome"],
                                        root["sample_axis_sha256"], root["total_sites"])
        arr["row"][a:b], arr["maf"][a:b], arr["pos"][a:b] = rows, maf, pos
        idx = payload("i.i32", "<i4", hi-lo)
        arr["idx"][lo:hi] = idx
        x = payload("x.f64", "<f8", hi-lo)
        inputs = (ptr, idx, x, arr["maf"][a:b], arr["state"][lo:hi], arr["mac"][a:b], arr["missing"][a:b])
        err = fn(root["n"], m, *(v.ctypes.data for v in inputs))
        check(not err, f"invalid genotype in shard {s['id']} column {err}")
        for job in jobs:
            sl = slice(job["start"],job["stop"])
            check(arr["mac"][sl].sum() == job["observed_mac"] and
                  arr["missing"][sl].sum() == job["imputed_calls"],
                  f"ambiguous or inconsistent calls {job['id']}")
        part["sha256"] = _slice_sha(arr, part)
        return jobs, alleles

    result = {}
    print(f"input {len(plan)} shards; n={root['n']}; workers={workers}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fs = {pool.submit(convert, it): i for i, it in enumerate(plan)}
        try:
            for f in as_completed(fs):
                result[fs[f]] = f.result()
                if len(result)%20 == 0 or len(result)==len(plan):
                    print(f"converted {len(result)}/{len(plan)} in {time.perf_counter()-start:.3f}s", flush=True)
        except BaseException:
            for f in fs:
                f.cancel()
            raise
    for kind in BLOCKS:
        jobs = []
        h = hashlib.sha256()
        with (out/kind/"alleles.tsv").open("wb") as stream:
            for i, item in enumerate(plan):
                if item[0] == kind:
                    part_jobs, data = result[i]
                    jobs.extend(part_jobs)
                    h.update(data)
                    stream.write(data)
        meta[kind].update(jobs_sha256=dump(out/kind/"jobs.json", jobs), alleles_sha256=h.hexdigest(),
                          jobs=len(jobs))
    check(meta["gene"]["jobs"] == root["masks"] and np.all(np.diff(arrays["single"]["row"])>0) and
          np.all(np.diff(arrays["single"]["pos"])>0), "bad column mapping")
    for block in arrays.values():
        for arr in block.values():
            arr.flush()
    manifest = {k: root[k] for k in ("n", "chromosome", "total_sites", "single_exported", "masks",
                 "sample_axis_sha256", "genotype_manifest_sha256", "metadata_sha256", "dataset_sha256",
                 "catalog_sha256", "promoters_sha256", "imputation", "allele", "skipped_masks")}
    manifest.update(format=FORMAT, synthetic=True, complete=True, panel_sha256=sha(raw),
                    source="synthetic-panel-csc", seconds=time.perf_counter()-start, **meta)
    dump(out/"manifest.json.pending", manifest)
    (out/"manifest.json.pending").replace(out/"manifest.json")
    print(f"done {out} in {time.perf_counter()-start:.3f}s", flush=True)


def _bound_json(folder, filename="manifest.json"):
    digest = (folder/"COMPLETE").read_text().strip()
    return json.loads(read_bound(folder/filename, digest)), digest


def _npy(raw):
    return np.load(io.BytesIO(raw), allow_pickle=False)


def _source(prepared, chrom):
    ds, dsha = _bound_json(prepared, "dataset.json")
    check(ds["preparation"]["synthetic"] and ds["preparation"]["completed"] and
          ds["preparation"]["source_format"] == "synthetic-generated", "synthetic prepared inputs only")
    entry, = [c for c in ds["chromosomes"] if c["name"] == chrom]
    folder, metadata = (prepared / entry[k] for k in ("container_directory", "metadata_directory"))
    geno, gsha = _bound_json(folder)
    md, msha = _bound_json(metadata)
    n, m = geno["n"], geno["m"]
    check(0 < n < INT_MAX//4 and 0 < m < INT_MAX and
          gsha == md["genotype_manifest_sha256"] == entry["genotype_manifest_sha256"] and
          geno["sample_sha256"] == md["genotype_sample_axis_sha256"] and
          md["n_samples"] == md["n_source_samples"] == n and md["n_variants"] == m and
          geno["format"] == "private-six-state-csr-container-v1" and 0 < geno["chunk"] <= 1024 and
          geno["sample_encoding"] == "row-delta" and geno["binding"] == entry["source_binding"] and
          geno["binding"]["synthetic"] and geno["binding"]["chromosome"] == chrom and
          geno["state_encoding"] == "ref-homo-first-six-v1", "unsupported synthetic container")
    cat, pro = ((prepared/entry[k]).read_bytes() for k in ("gene_catalog", "promoter_intervals"))
    catalog = json.loads(cat)
    check(catalog["synthetic"], "invalid synthetic catalog")
    manifest = dict(n=n, chromosome=chrom, total_sites=m, dataset_sha256=dsha,
                    genotype_manifest_sha256=gsha, metadata_sha256=msha,
                    catalog_sha256=sha(cat), promoters_sha256=sha(pro),
                    imputation="mean", allele="ALT (minor, ties included)")
    return manifest, folder, metadata, ds, geno, md, catalog["jobs"], json.loads(pro)


def _columns(prepared, folder, metadata, ds, geno, md, chrom, pool):
    ann = ("GENCODE.Category", "GENCODE.EXONIC.Category", "GENCODE.Info", "MetaSVM",
           "GeneHancer", "CAGE", "DHS")
    paths = {k:ds["annotation_catalog"][k] for k in ann}
    paths.update(qc=ds["qc_path"], chromosome="chromosome", position="position",
                 allele="allele", variant="variant.id")
    n, m = geno["n"], geno["m"]

    def read(name):
        rec = md["files"][name]
        raw = read_bound(metadata/name, rec["sha256"])
        check(len(raw) == rec["size"], "metadata length mismatch")
        return _npy(raw) if name.endswith(".npy") else raw

    def column(item):
        key, path = item
        f = md["fields"][path]
        check(f["shape"] == [m], "bad annotation shape")
        data = read(f["file"])
        if key == "position":
            check(data.shape == (m,) and data[0] > 0 and data[-1] <= INT_MAX and
                  np.all(data[1:] > data[:-1]), "unsorted simulated positions")
            return key, data.astype("<i4")
        check(f["kind"] == "utf8" and f["missing_count"] == 0 and
              read(f["valid"]["file"]).all(), "missing annotation values")
        off = read(f["offsets"]["file"])
        check(off.shape == (m+1,) and off[0] == 0 and off[-1] == len(data) and
              np.all(off[1:] >= off[:-1]), "bad UTF-8 offsets")
        if key == "chromosome":
            check(np.all(np.diff(off)==len(chrom)) and data == chrom.encode()*m, "chromosome mismatch")
            return key, chrom
        if key == "qc" and np.all(np.diff(off)==4):
            return key, np.frombuffer(data, dtype="S4") == b"PASS"
        if key == "qc":
            return key, np.asarray([data[a:b] == b"PASS" for a,b in zip(off[:-1],off[1:])])
        if key == "variant":
            width = 5+len(chrom)+12
            check(np.all(np.diff(off)==width), "unexpected variant name width")
            return key, np.frombuffer(data, dtype=f"S{width}")
        return key, (data,off)

    futures = [pool.submit(column, item) for item in paths.items()]
    samples = _npy(read_bound(folder/"samples.npy", geno["files_sha256"]["samples.npy"]))
    pairs, ids = (read(md[k]) for k in ("sample_pairs", "sample_ids"))
    check(sha(samples) == geno["sample_sha256"] and np.array_equal(samples,np.arange(n)) and
          np.array_equal(samples,read(md["source_sample_rows"])) and
          pairs.shape == (n,2) and ids.shape == (n,) and
          np.array_equal(pairs, np.load(prepared/ds["sample_pairs"],allow_pickle=False)) and
          np.array_equal(ids, np.load(prepared/ds["sample_ids"],allow_pickle=False)), "sample axis changed")
    w = max(9,len(str(n-1)))
    h = hashlib.sha256()
    for i, (f, t) in enumerate(pairs):
        check(f == f"SIMF{i:0{w}d}" and t == f"SIMI{i:0{w}d}" and ids[i] == f'["{f}","{t}"]',
              "incomplete or reordered sample axis")
        h.update(f"{f}\t{t}\n".encode("ascii"))
    return dict(f.result() for f in futures), h.hexdigest()


def _read_frames(folder, geno):
    import zstandard as zstd
    inventory = geno["files_sha256"]
    ix = _npy(read_bound(folder/"index.npy", inventory["index.npy"]))
    headers = read_bound(folder/"headers.bin", inventory["headers.bin"])
    counts = read_bound(folder/"counts.bin", inventory["counts.bin"])
    n, m, chunk = geno["n"], geno["m"], geno["chunk"]
    check(len(ix) == geno["frames"] == (m+chunk-1)//chunk and
          np.array_equal(ix["start"], np.arange(0,m,chunk)) and
          np.array_equal(ix["m"],np.minimum(chunk, m-ix["start"])), "frame coverage")
    for key, length in (("", (folder/"data.bin").stat().st_size),
                        ("header_", len(headers)), ("counts_",len(counts))):
        off, size = (ix[key+k].astype(np.int64) for k in ("offset","size"))
        check(off[0]==0 and np.all(size>0) and np.max(size)<2**30 and
              np.all(off[1:] == off[:-1]+size[:-1]) and off[-1]+size[-1]==length, "stream boundaries")
    frames = np.empty((len(ix),5), dtype="<i8")
    for j,k in enumerate(("start","m","offset","size")):
        frames[:,j] = ix[k]
    hashes = np.empty((2,len(ix),32), dtype="u1")
    count_raw = bytearray(m*24)
    decoder = zstd.ZstdDecompressor()
    attrs = dict(codec="zstd",version=2,default_state=0, offset_dtype="<u4",sample_dtype=("<u2" if n<65536 else "<u4"),
                 value_dtype="|u1", sample_encoding="row-delta",array_order=["offsets","samples","states"],
                 state_encoding="ref-homo-first-six-v1",state_mapping=[[2,2],[1,2],[0,2],[0,0],[1,1],[0,1]])
    a = b = 0
    for i,(hs,cs) in enumerate(zip(ix["header_size"].tolist(),ix["counts_size"].tolist())):
        h, cb = json.loads(headers[a:a+hs]), counts[b:b+cs]
        a, b = a+hs, b+cs
        c = h["csr_meta"]
        rows = min(m-i*chunk, chunk)
        check(c["m"] == rows and c["n"] == n and all(c[k] == v for k,v in attrs.items()) and
              0 <= c["nnz"] <= n*rows and c["raw_bytes"] == 4*(rows+1)+(3 if n<65536 else 5)*c["nnz"] and
              c["compressed_bytes"] == int(frames[i,3]) and
              c["compressed_sha256"] == ix["payload_sha"][i].decode() and
              sha(cb) == h["counts_compressed_sha256"] == ix["counts_sha"][i].decode() and
              h["counts_raw_bytes"] == zstd.frame_content_size(cb) == 24*rows, "frame metadata")
        frames[i,4] = c["nnz"]
        for j,key in enumerate(("raw_sha256","compressed_sha256")):
            hashes[j,i] = np.frombuffer(bytes.fromhex(c[key]),dtype="u1")
        uncompressed = decoder.decompress(cb,max_output_size=24*rows,allow_extra_data=False)
        check(sha(uncompressed)==h["counts_raw_sha256"],"count stream corruption")
        count_raw[i*chunk*24:(i*chunk+rows)*24] = uncompressed
    ref, called, half = np.frombuffer(count_raw,dtype="<i8").reshape(m,3).T
    check(not half.any() and np.all((called>=0)&(called<=2*n)&(called%2==0)&
                                   (ref<=called)&(2*ref>=called)), "unexpected non-diploid calls")
    missing = (n-called//2).astype("<i4")
    mac = (called-ref).astype("<i4")
    # Division, then complement, in exactly the production reference order.
    maf = 1. - np.divide(ref,called,out=np.full(m,np.nan),where=called>0)
    return frames, hashes, mac, missing, maf


def _load_bin(path, pool):
    payload = np.empty(path.stat().st_size, dtype="u1")
    step = 32*1024**2
    def stage(a):
        with path.open("rb",buffering=0) as f:
            f.seek(a)
            view = memoryview(payload)[a:a+step]
            while len(view):
                count = f.readinto(view)
                check(count>0, "unexpected end of genotype data")
                view = view[count:]
    list(pool.map(stage, range(0,len(payload),step)))
    return payload


def _decode(frames, hashes, payload, n, mac, missing, lengths, pool, target=None):
    check(int(frames[-1,2])+int(frames[-1,3]) == len(payload), "genotype size changed")
    lib = _native("prepared_decode")
    fn = lib.frame_batch
    fn.argtypes = [ctypes.c_int]*3 + [ctypes.c_void_p]*10
    fn.restype = ctypes.c_int
    args = [a.ctypes.data for a in (frames,payload,hashes[0],hashes[1],lengths,mac,missing)]
    if target is not None:
        arrays = [target[k] for k in BLOCKS]
        rows = np.concatenate([x["row"] for x in arrays])
        keys = np.concatenate([np.arange(len(arrays[0]["row"]),dtype="<i4"),
                               -1-np.arange(len(arrays[1]["row"]),dtype="<i4")])
        check(len(rows)<INT_MAX and min(rows)>=0 and max(rows)<len(mac), "bad target rows")
        dest = keys[np.argsort(rows,kind="stable")]
        dest_ptr = np.empty(len(mac)+1,dtype="<i4")
        dest_ptr[0] = 0
        np.cumsum(np.bincount(rows,minlength=len(mac)),out=dest_ptr[1:])
        blocks = np.array([b[k].ctypes.data for b in arrays for k in ("ptr","idx","state")],dtype=np.uintp)
        args += [v.ctypes.data for v in (dest_ptr,dest,blocks)]
    else:
        args += [None]*3
    def invoke(start):
        rc = fn(n,start,min(start+64,len(frames)),*args)
        check(rc==0, f"failed frame {rc-1}, scatter={target is not None}")
    list(pool.map(invoke, range(0,len(frames),64)))


def _strings(fields, key, rows):
    buf,off = fields[key]
    starts,ends = off[rows].tolist(), off[rows+1].tolist()
    return np.asarray([buf[a:b].decode("ascii") for a,b in zip(starts,ends)],dtype=str)


def _select(fields, catalog, promoters, mac, maf, missing, n):
    from fudan_wgs_toolkit.masks import (VariantAnnotations, coding_masks, gene_assignments,
            ncRNA_mask, noncoding_masks, promoter_overlaps)
    chrom, pos = fields["chromosome"], fields["position"]
    single = np.flatnonzero((mac>=20) & fields["qc"] & (maf>0) & (maf<1))
    # The prepared frame checks guarantee complete diploid calls with ALT minor.
    # On this restricted axis initial MAC equals the observed integer ALT count.
    rare = (maf>0) & (maf<.01) & fields["qc"]
    candidates = {j["arguments"]["gene_name"]:[] for j in catalog if j["kind"]!="coding"}
    for name, families in [("GENCODE.Info",("upstream","UTR","promoter","ncRNA")),
                           ("GeneHancer",("enhancer",))]:
        off = fields[name][1]
        rows = np.flatnonzero(rare & (off[1:]>off[:-1]))
        values = _strings(fields,name,rows)
        labels, inv = np.unique(values,return_inverse=True)
        by_value = [set() for _ in labels]
        for cat in families:
            for group, names in zip(by_value,gene_assignments(cat,labels)):
                group.update(c for c in names if c in candidates)
        for row, k in zip(rows,inv.ravel()):
            for gene in by_value[k]:
                candidates[gene].append(row)

    result, skipped = [], []
    seq = 0
    for item in catalog:
        kind,args = item["kind"],item["arguments"]
        gene = args["gene_name"]
        check(re.fullmatch(f"SIM{kind.upper()}_{chrom}_[0-9]+",gene),"unexpected gene identity")
        if kind == "coding":
            start, end = args["start"], args["end"]
            a,b = np.searchsorted(pos,start), np.searchsorted(pos,end,side="right")
            rows = a+np.flatnonzero(rare[a:b])
            names = ("GENCODE.Category","GENCODE.EXONIC.Category","MetaSVM")
        else:
            rows = np.unique(np.asarray(candidates[gene],dtype=np.int64))
            names = (("GENCODE.Category","GENCODE.Info") if kind=="ncrna" else
                     ("GENCODE.Category","GENCODE.Info","GeneHancer","CAGE","DHS"))
        data = VariantAnnotations(pos[rows],np.full(len(rows),"PASS"),
                                  {k:_strings(fields,k,rows) for k in names},chromosome=np.full(len(rows),chrom))
        if kind == "coding":
            check(args["include_ptv"] and args["category"]=="all_categories_incl_ptv","coding mode")
            groups = coding_masks(data,gene,start,end,variant_type="variant",include_ptv=True,chromosome=chrom)
        elif kind == "noncoding":
            check(args["category"]=="all_categories","noncoding mode")
            overlap = promoter_overlaps(data.position,data.chromosome,promoters)
            groups = noncoding_masks(data,gene,promoter_overlap=overlap,variant_type="variant",chromosome=chrom)
        else:
            check(kind=="ncrna","gene family")
            groups = {"ncRNA":ncRNA_mask(data,gene,variant_type="variant",chromosome=chrom)}
        for category, subset in groups.items():
            seq+=1
            use = rows[subset]
            rec = dict(id=f"M{seq:05d}",kind=kind,gene_name=gene,category=category,m=len(use))
            if len(use) < 2:
                skipped.append(dict(**rec,reason="below_minimum"))
            else:
                result.append((rec,use[np.argsort(missing[use]/n>=.01,kind="stable")]))
    check(len(single)>0 and len(result)>0,"need both eligible single variants and eligible gene masks")
    return single,result,skipped


def _direct_plan(selected, lengths, mac, missing, n, jobs_per_shard):
    from itertools import groupby
    single, groups, skipped = selected
    singles = [(dict(id=f"S{j:05d}",kind="individual",gene_name="",category="",m=len(r)),r)
               for j,r in enumerate(single[i:i+256] for i in range(0,len(single),256))]
    meta, job_map, row_map = {}, {}, {}
    shard = -1
    for block, items in zip(BLOCKS,(singles,groups)):
        m,nnz = 0,0
        jobs,parts = [],[]
        bound = 0
        grouping = ("id" if block=="single" else "gene_name")
        for _, group in groupby(items,key=lambda pair:pair[0][grouping]):
            batch = list(group)
            size = sum(12*int(np.minimum(n,mac[r]+missing[r]).sum())+4*(len(r)+1) for _,r in batch)
            if not parts or count+len(batch)>jobs_per_shard or bound+size>768*1024**2:
                shard += 1
                count = bound = 0
                parts.append(dict(start=m,lo=nnz))
            for rec,rows in batch:
                z = int(lengths[rows].sum())
                jobs.append(dict(rec, start=m, stop=m+len(rows), nnz_offset=nnz, nnz=z,
                                 shard=f"{shard:06d}", observed_mac=int(mac[rows].sum()),
                                 imputed_calls=int(missing[rows].sum())))
                m += len(rows)
                nnz += z
            parts[-1].update(stop=m,hi=nnz)
            bound += size
            count += len(batch)
        meta[block]=dict(m=m,nnz=nnz,parts=parts,jobs=len(jobs))
        row_map[block]=np.concatenate([r for rec,r in items]).astype("<i4")
        job_map[block]=jobs
    return meta,job_map,row_map


def _write_alleles(out, fields, row_map, meta):
    buf, off = fields["allele"]
    chrom = fields["chromosome"]
    prefix = ("SIMV"+chrom+"_").encode()
    for kind,rows in row_map.items():
        h = hashlib.sha256()
        with (out/kind/"alleles.tsv").open("wb") as f:
            for i in range(0,len(rows),65536):
                r = rows[i:i+65536]
                ids = fields["variant"][r].tolist()
                expected = [prefix+b"%012d"%j for j in r.tolist()]
                check(ids == expected,"variant ID does not match physical row")
                data = b"\n".join(buf[a:b] for a,b in zip(off[r].tolist(),off[r+1].tolist()))+b"\n"
                check(data.count(b",")==len(r) and b"\t" not in data and data.count(b"\n")==len(r),
                      "invalid alleles")
                data = data.replace(b",",b"\t")
                f.write(data)
                h.update(data)
        meta[kind]["alleles_sha256"] = h.hexdigest()


def build_prepared(prepared, out, workers=26, chromosome="21", jobs_per_shard=32):
    """Fresh import, exclusively from the immutable simulated prepared folder.

    Requires a C++17 compiler, libzstd and OpenSSL development headers.
    jobs_per_shard affects only mapping to reference batch names. The variant
    selection, sample axis and genotype data are always read from prepared.
    """
    import resource
    start = time.perf_counter()
    stages = {}
    check(1 <= workers <= 28 and jobs_per_shard>0 and sys.byteorder=="little", "invalid worker count or platform")
    prepared, out = Path(prepared),Path(out)
    check(not out.exists() and not out.resolve().is_relative_to(prepared.resolve()),"fresh external output required")
    def log(name):
        stages[name] = round(time.perf_counter()-start,4)
        print(f"{name} {stages[name]}s",flush=True)
    manifest,folder,metadata,ds,geno,md,catalog,promoters = _source(prepared,chromosome)
    n,m = geno["n"],geno["m"]
    with ThreadPoolExecutor(max_workers=workers) as pool, ThreadPoolExecutor(max_workers=3) as control:
        def compressed_input():
            data = _load_bin(folder/"data.bin",pool)
            log("data_staged")
            def verify_data():
                check(sha(data) == geno["files_sha256"]["data.bin"],"stream SHA mismatch")
                log("data_verified")
            return data,control.submit(verify_data)
        col = control.submit(_columns,prepared,folder,metadata,ds,geno,md,chromosome,pool)
        staged = control.submit(compressed_input)
        frames, hashes, mac, missing, maf = _read_frames(folder,geno)
        log("counts_verified")
        fields, axis = col.result()
        manifest["sample_axis_sha256"] = axis
        log("metadata_verified")
        schedule = control.submit(_select, fields,catalog,promoters,mac,maf,missing,n)
        payload,valid = staged.result()
        lengths = np.empty(m,dtype="<i4")
        _decode(frames,hashes,payload,n,mac,missing,lengths,pool)
        log("pointers_verified")
        selection = schedule.result()
        meta,jobs,rows = _direct_plan(selection,lengths,mac,missing,n,jobs_per_shard)
        manifest.update(single_exported=meta["single"]["m"],masks=meta["gene"]["jobs"],
                        skipped_masks=selection[2])
        log("selected")
        print("selected",manifest["single_exported"],manifest["masks"],meta["gene"]["m"],flush=True)
        out.mkdir(mode=0o700,parents=True)
        arrays = _allocate(out,meta)
        annotation = control.submit(_write_alleles,out,fields,rows,meta)
        for kind in BLOCKS:
            b,r = arrays[kind],rows[kind]
            np.cumsum(lengths[r],out=b["ptr"][1:])
            for k,d in (("row",r),("pos",fields["position"][r]),("maf",maf[r]),
                        ("mac",mac[r]),("missing",missing[r])):
                b[k][:] = d
            meta[kind]["jobs_sha256"]=dump(out/kind/"jobs.json",jobs[kind])
        _decode(frames,hashes,payload,n,mac,missing,lengths,pool,arrays)
        log("scattered")
        valid.result()
        annotation.result()
        def flush():
            for b in arrays.values():
                for d in b.values():
                    d.flush()
            log("flushed")
        flush_task = control.submit(flush)
        def seal(pair):
            kind,part = pair
            part["sha256"] = _slice_sha(arrays[kind],part)
        list(pool.map(seal,[(k,s) for k in BLOCKS for s in meta[k]["parts"]]))
        log("flat_hashed")
        flush_task.result()
    manifest.update(format=FORMAT, synthetic=True, complete=True, source="synthetic-prepared",
                    seconds=time.perf_counter()-start, stages=stages, **meta)
    dump(out/"manifest.json.pending",manifest)
    (out/"manifest.json.pending").replace(out/"manifest.json")
    print(f"done {out} in {time.perf_counter()-start:.3f}s; peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20:.3f} GiB", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--panel", type=Path)
    source.add_argument("--prepared", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--expected-manifest")
    ap.add_argument("--chromosome", default="21")
    ap.add_argument("--jobs-per-shard", type=int, default=32)
    args = ap.parse_args()
    if args.panel:
        build(args.panel, args.out, args.workers, args.expected_manifest)
    else:
        if args.expected_manifest:
            ap.error("--expected-manifest applies only to --panel")
        build_prepared(args.prepared,args.out,args.workers,args.chromosome,args.jobs_per_shard)

