"""Ordered, single-read-group markdup for coordinate sorted BWA BAM.

Matches the endpoint, score and tie order conventions of Sambamba 0.7.1
markdup with the original default collation settings. The input BAM header,
order, mates, CIGARs and auxiliary fields are retained. Provenance is kept in
a separate JSON receipt. No fixmate pass or removal of duplicate reads.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _runtime(prefix):
    return dict(os.environ, PATH=f"{prefix}/bin:/usr/bin:/bin",
                LD_LIBRARY_PATH=f"{prefix}/lib", CUDA_VISIBLE_DEVICES="",
                OMP_DYNAMIC="FALSE", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def build_markdup(prefix, build_dir):
    """Compile the OpenMP implementation in the explicit private build directory."""
    prefix = Path(prefix).resolve(strict=True)
    root = Path(build_dir).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise PermissionError("Use a private mode-0700 markdup build directory")
    src = Path(__file__).with_suffix(".cpp")
    cxx = next((p for p in (prefix/"bin/x86_64-conda-linux-gnu-g++", prefix/"bin/g++",
                             Path("/usr/bin/g++")) if p.is_file()), None)
    if cxx is None:
        raise FileNotFoundError("C++17 compiler with OpenMP required")
    deps = [src, cxx, prefix/"lib/libhts.so", prefix/"lib/libdeflate.so",
            prefix/"include/htslib/sam.h", prefix/"include/htslib/hts.h",
            prefix/"include/htslib/bgzf.h", prefix/"include/libdeflate.h"]
    cmd = [str(cxx), "-std=c++17", "-O3", "-fopenmp", "-I"+str(prefix/"include"),
           str(src), "-L"+str(prefix/"lib"), "-lhts", "-ldeflate"]
    key = hashlib.sha256(repr((cmd, [_sha(p) for p in deps])).encode()).hexdigest()
    target = root / key
    meta = root / (key+".sha256")
    with (root/"compile.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=root) as d:
                staged = Path(d)/"markdup"
                subprocess.run([*cmd, "-o", str(staged)], check=True, stdin=subprocess.DEVNULL,
                               env=dict(_runtime(prefix), TMPDIR=d))
                staged.chmod(0o700)
                meta.write_text(_sha(staged)+"\n")
                os.replace(staged, target)
        if (target.is_symlink() or meta.is_symlink() or target.stat().st_mode & 0o077
                or target.stat().st_uid != os.getuid() or _sha(target) != meta.read_text().strip()):
            raise RuntimeError("Invalid cached markdup executable")
    return target


def markdup_argv(*, prefix, input_bam, output_bam, report, threads, memory_gib,
                 build_dir, sort_buffer_mib=6144):
    """Return a shell-free subprocess command, producing BAM, BAM.bai and receipt."""
    return [sys.executable, "-B", str(Path(__file__).resolve()), "--prefix", str(prefix),
            "--input", str(input_bam), "--output", str(output_bam), "--report", str(report),
            "--threads", str(threads), "--memory-gib", str(memory_gib),
            "--build-dir", str(build_dir), "--sort-buffer-mib", str(sort_buffer_mib)]


def _identity(p):
    st = p.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prefix", "input", "output", "report", "build-dir"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--memory-gib", type=int, required=True)
    parser.add_argument("--sort-buffer-mib", type=int, default=6144)
    a = parser.parse_args(argv)
    start = time.monotonic()
    if not 1 <= a.threads <= min(256,len(os.sched_getaffinity(0))):
        parser.error("Select 1..256 available CPU cores")
    if not 4 <= a.memory_gib <= 4096 or not 1 <= a.sort_buffer_mib <= 65536:
        parser.error("Invalid memory or sort-buffer setting")
    inp, base = a.input.resolve(strict=True), a.prefix.resolve(strict=True)
    identity = _identity(inp)
    out, report = a.output.absolute(), a.report.absolute()
    idx = Path(str(out)+".bai")
    destinations = (out, idx, report)
    if len({inp, *[p.resolve() for p in destinations]}) != 4:
        parser.error("Conflicting inputs and outputs")
    if any(p.exists() or p.is_symlink() for p in destinations):
        parser.error("Refusing to overwrite markdup outputs")
    if identity[2] >= a.memory_gib * (1<<29):
        parser.error("Memory budget must exceed twice the compressed input size")
    for p in destinations:
        p.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    binary = build_markdup(base, a.build_dir)
    with (tempfile.TemporaryDirectory(dir=out.parent) as tmp,
          tempfile.TemporaryDirectory(dir=report.parent) as t2):
        bam = Path(tmp)/"marked.bam"
        bai = Path(str(bam)+".bai")
        audit = Path(t2)/"audit.json"
        env = _runtime(base)
        env.update(OMP_NUM_THREADS=str(a.threads), OMP_THREAD_LIMIT=str(a.threads))
        subprocess.run([binary, inp, bam, bai, audit, str(a.threads), str(a.memory_gib),
                        str(a.sort_buffer_mib)], env=env, check=True, stdin=subprocess.DEVNULL)
        subprocess.run([base/"bin/samtools", "quickcheck", "-v", bam],
                       check=True, env=env, stdin=subprocess.DEVNULL)
        totals = subprocess.check_output([base/"bin/samtools", "idxstats", bam],
                                         env=env, stdin=subprocess.DEVNULL)
        records = sum(int(f[2])+int(f[3]) for f in map(bytes.split,totals.splitlines()))
        r = json.loads(audit.read_text())
        if (r["total_records"] != records or r["mapped_primary"] != r["pairs"]*2+r["fragments"]
                or not 0 <= r["duplicates"] <= r["mapped_primary"] <= records
                or r["threads"] != a.threads or r["sort_buffer_mib"] != a.sort_buffer_mib
                or r["peak_rss_bytes"] > a.memory_gib*(1<<30)
                or not bai.stat().st_size or identity != _identity(inp)):
            raise RuntimeError("Inconsistent duplicate marking evidence or input changed")
        r.update(input_bytes=identity[2], output_bytes=bam.stat().st_size,
                 index_verified_records=records, memory_gib=a.memory_gib,
                 source_sha256=_sha(Path(__file__).with_suffix(".cpp")),
                 executable_sha256=_sha(binary), total_seconds=time.monotonic()-start)
        audit.write_text(json.dumps(r, sort_keys=True, indent=2, allow_nan=False)+"\n")
        for staged, target in zip((bam,bai,audit), destinations):
            staged.chmod(0o600)
            os.replace(staged,target)
    print(json.dumps(r,sort_keys=True))


if __name__ == "__main__":
    main()
