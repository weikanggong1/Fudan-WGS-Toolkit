"""Bounded fan-out of complete BWA-MEM batches to one GPU, followed by stable coordinate merge."""
from __future__ import annotations
import argparse
import errno
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def build_splitter(prefix, directory, *, merge=False):
    from ._preprocessing_io import bound
    prefix=Path(prefix).resolve(strict=True)
    directory=Path(directory)
    directory.mkdir(mode=0o700,exist_ok=True)
    if (directory.is_symlink() or directory.stat().st_uid!=os.getuid()
            or directory.stat().st_mode&0o077):
        raise ValueError("Private splitter build directory required")
    src=Path(__file__).with_name("_preprocessing_cuda_align")/("merge.cpp" if merge else "shards.cpp")
    compiler=prefix/"bin/x86_64-conda-linux-gnu-g++"
    if not compiler.is_file():compiler=Path("/usr/bin/g++")
    inputs=[src,compiler,prefix/"lib/libdeflate.so",prefix/"include/libdeflate.h"]
    cmd=[str(compiler),"-O3","-std=c++17","-pthread","-I"+str(prefix/"include"),str(src),
         "-L"+str(prefix/"lib"),"-Wl,-rpath,"+str(prefix/"lib"),"-ldeflate"]
    if merge:
        inputs.extend([prefix/"lib/libhts.so",prefix/"include/htslib/sam.h"])
        cmd.append("-lhts")
    key=hashlib.sha256(repr((cmd,[bound(f)["sha256"] for f in inputs])).encode()).hexdigest()
    output=directory/key
    receipt=directory/(key+".sha256")
    if not output.exists():
        with tempfile.TemporaryDirectory(dir=directory) as td:
            exe=Path(td)/"splitter"
            subprocess.run([*cmd,"-o",str(exe)],env=dict(os.environ,TMPDIR=td,
                           PATH=f"{prefix}/bin:/usr/bin:/bin",LD_LIBRARY_PATH=str(prefix/"lib")),check=True)
            exe.chmod(0o700)
            receipt.write_text(bound(exe)["sha256"])
            os.replace(exe,output)
    if output.is_symlink() or receipt.is_symlink() or bound(output)["sha256"]!=receipt.read_text():
        raise RuntimeError("Splitter binding changed")
    return output


def plan(shards,threads,memory_gib,device_bytes):
    if (type(shards) is not int or shards not in (2,3) or threads<16*shards
            or memory_gib<2*shards or device_bytes//shards<5*(1<<30)):
        raise ValueError("Use 2 or 3 BWA jobs, each with 16 CPUs, 2 GiB sort memory and 5 GiB GPU workspace or more")
    # The merge cannot write until every coordinate sort has consumed EOF.
    # While mapping, the compute pipeline step waits for the BWA worker pool.
    # Reserve CPU time for input, prefetch, drain and each SAM parser. Short
    # sort spills share the same CPU set instead of reserving idle cores.
    job=threads//shards
    align=min(256,job-4)
    sort=min(8,max(2,job//6))
    # Each sorted stream now has one independent merger-side decoder.
    merge=min(16,threads//6,threads-shards*(sort+2)-1)
    return dict(jobs=shards,merge=merge,sort=sort,align=align,
                sort_mib=memory_gib*1024//(shards*sort),gpu_bytes=device_bytes//shards)


def argv(mapping,sorting,*,splitter,merger,report,metrics,pairs,shards,threads,memory_gib,device_bytes,temp):
    allocation=plan(shards,threads,memory_gib,device_bytes)
    return [sys.executable,"-B",str(Path(__file__).resolve()),"--splitter",str(splitter),
            "--merger",str(merger),"--report",str(report),"--metrics",str(metrics),"--pairs",str(pairs),"--temp",str(temp),
            "--plan",json.dumps(allocation,sort_keys=True),"--cpus",str(threads),"--map",json.dumps(mapping),
            "--sort",json.dumps(sorting)]


def check_ranges(result,pairs,jobs):
    if (result.get("schema")!=1 or result["batch_bases"]!=10000000 or len(result["shards"])!=jobs
            or type(pairs) is not int or pairs<=0 or result["pairs"]!=pairs):
        raise RuntimeError("Unexpected BWA batch split")
    seen=batches=0
    for i,shard in enumerate(result["shards"]):
        if (shard["index"]!=i or shard["first_pair"]!=seen or shard["first_read"]!=2*seen
                or type(shard["pairs"]) is not int or shard["pairs"]<=0
                or type(shard["batches"]) is not int or shard["batches"]<=0
                or any(shard["r"+str(m)]!=f"part{i:02d}.R{m}.fq.gz" for m in (1,2))):
            raise RuntimeError("Discontinuous BWA split")
        seen+=shard["pairs"]
        batches+=shard["batches"]
    if seen!=pairs or batches!=result["batches"]:raise RuntimeError("Split counts do not match input")


def _replace_env(cmd,name,value):
    indices=[i for i,v in enumerate(cmd) if v.startswith(name+"=")]
    if len(indices)!=1:raise ValueError("Missing environment option "+name)
    cmd[indices[0]]=name+"="+str(value)


def _join_reports(report,inputs,shards,limit):
    peak=0
    with report.open("x") as out:
        for i,shard in enumerate(shards):
            first=shard["first_read"]
            count=0
            largest=0
            with inputs[i].open() as source:
                for row in source:
                    r=json.loads(row)
                    if (r.get("first_read")!=first or type(r["input_tasks"]) is not int or r["input_tasks"]<=0
                            or not 0<r["device_workspace_bytes"]<=limit):
                        raise RuntimeError("Inconsistent BWA read offset, count or GPU workspace")
                    largest=max(largest,r["device_workspace_bytes"])
                    first+=2*r["input_tasks"]
                    count+=1
                    out.write(row.rstrip()+"\n")
            if first!=shard["first_read"]+2*shard["pairs"] or count!=shard["batches"]:
                raise RuntimeError("Incomplete BWA batch range")
            peak+=largest
    return peak

def _buffer_pipe(pipe):
    """Keep SAM and uncompressed BAM flowing between producers and consumers."""
    fd=pipe.fileno()
    if not hasattr(fcntl,"F_GETPIPE_SZ"):return None
    current=fcntl.fcntl(fd,fcntl.F_GETPIPE_SZ)
    if current>=1<<20:return current
    try:return fcntl.fcntl(fd,fcntl.F_SETPIPE_SZ,1<<20)
    except OSError as exc:
        if exc.errno not in (errno.EPERM,errno.EACCES,errno.EINVAL,errno.ENOMEM):
            raise
        return current


def run(a):
    m,s,quota=a.map,a.sort,a.plan
    if (m[0]!="/usr/bin/env" or "FUDAN_ALIGN_SEEDS=1" not in m or not (
            (m.count("FUDAN_ALIGN_EXTEND=0")==1 and m.count("FUDAN_ALIGN_BULK=0")==1) or
            (m.count("FUDAN_ALIGN_EXTEND=1")==1 and m.count("FUDAN_ALIGN_BULK=1")==1))
            or any(sum(z.startswith(key+'=') for z in m)!=1 for key in
                   ("FUDAN_ALIGN_SEEDS","FUDAN_ALIGN_EXTEND","FUDAN_ALIGN_BULK"))
            or m[m.index("-K")+1]!="10000000" or s[1]!="sort" or s[-1]!="-"
            or any(v.startswith(("FUDAN_ALIGN_ALLOW_OFFSET=","FUDAN_ALIGN_FIRST_READ=")) for v in m)):
        raise ValueError("Expected the paired seed or seed_bulk BWA and samtools sort commands")
    jobs=quota["jobs"]
    # The entry point already pins the child. Keep the same cap for standalone
    # invocation, including periods when a disk spill overlaps other workers.
    allowed=sorted(os.sched_getaffinity(0))
    if a.cpus<16*jobs or len(allowed)<a.cpus:
        raise RuntimeError("BWA CPU allocation unavailable")
    if len(allowed)>a.cpus:os.sched_setaffinity(0,allowed[:a.cpus])
    dest=s[s.index("-o")+1]
    out=Path(dest.split("##idx##")[0])
    if any(x.exists() or x.is_symlink() for x in (out,Path(str(out)+".bai"),a.report,a.metrics)):
        raise ValueError("New alignment paths required")
    t=time.monotonic()
    with tempfile.TemporaryDirectory(dir=a.temp,prefix="parallel_bwa_") as td:
        root=Path(td)
        fragments=root/"inputs"
        result=json.loads(subprocess.check_output([a.splitter,m[-2],m[-1],fragments,
                                    str(a.pairs),str(jobs),str(min(64,a.cpus))],stdin=subprocess.DEVNULL))
        check_ranges(result,a.pairs,jobs)
        split_wall=time.monotonic()-t
        print("Paired reads split into complete BWA batches",a.pairs,result["batches"],round(split_wall,3),flush=True)
        pipes=[]
        pipe_bytes=[]
        reports=[]
        children=[]
        stream_seconds=[None]*(jobs*2+1)
        try:
            for j,part in enumerate(result["shards"]):
                cmd=m.copy()
                cmd[cmd.index("-t")+1]=str(quota["align"])
                cmd[-2:]=[str(fragments/part[v]) for v in ("r1","r2")]
                report=root/("progress_"+str(j)+".jsonl")
                reports.append(report)
                _replace_env(cmd,"FUDAN_ALIGN_AUDIT",report)
                _replace_env(cmd,"FUDAN_ALIGN_MAX_BYTES",quota["gpu_bytes"])
                cmd[1:1]=["FUDAN_ALIGN_ALLOW_OFFSET=1","FUDAN_ALIGN_FIRST_READ="+str(part["first_read"])]
                producer=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE)
                children.append(producer)
                pipe_bytes.append(_buffer_pipe(producer.stdout))
                # Each stream is stable internally. The stable merge resolves
                # equal coordinate/strand ties by stream number, then file order.
                sort=[s[0],"sort","-@",str(quota["sort"]),"-m",str(quota["sort_mib"])+"M",
                      "-T",str(root/("sort_"+str(j))),"-O","BAM","-l","0",
                      "--reference",s[s.index("--reference")+1],"-"]
                worker=subprocess.Popen(sort,stdin=producer.stdout,stdout=subprocess.PIPE)
                children.append(worker)
                producer.stdout.close()
                pipes.append(worker.stdout)
                pipe_bytes.append(_buffer_pipe(worker.stdout))
            fds=[f.fileno() for f in pipes]
            merge=[str(a.merger),str(out),str(quota["merge"]),*["/dev/fd/"+str(n) for n in fds]]
            last=subprocess.Popen(merge,pass_fds=fds,stdin=subprocess.DEVNULL)
            children.append(last)
            for f in pipes:f.close()
            while True:
                codes=[c.poll() for c in children]
                for k,code in enumerate(codes):
                    if stream_seconds[k] is None and code is not None:
                        stream_seconds[k]=time.monotonic()-t-split_wall
                if any(v not in (None,0) for v in codes):
                    raise RuntimeError("BWA or coordinate merge failed: "+repr(codes))
                if all(v==0 for v in codes):break
                time.sleep(0.25)
        finally:
            for f in pipes:f.close()
            for p in children:
                if p.poll() is None:p.terminate()
            for p in children:
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:p.kill();p.wait()
        combined_peak=_join_reports(a.report,reports,result["shards"],quota["gpu_bytes"])
        subprocess.run([s[0],"quickcheck","-v",str(out)],check=True)
        if Path(str(out)+".bai").stat().st_size<=8:raise RuntimeError("Missing sorted BAM index")
        result.update(plan=quota,split_seconds=split_wall,seconds=time.monotonic()-t,
                      mapping_finished_seconds=stream_seconds[:-1:2],
                      sorting_finished_seconds=stream_seconds[1:-1:2],
                      merge_finished_seconds=stream_seconds[-1],pipe_bytes=pipe_bytes,
                      aggregate_device_workspace_bound=combined_peak)
        with a.metrics.open("x") as f:json.dump(result,f,sort_keys=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("map","sort","plan"):parser.add_argument("--"+key,type=json.loads,required=True)
    for key in ("splitter","merger","temp","report","metrics"):parser.add_argument("--"+key,type=Path,required=True)
    for key in ("pairs","cpus"):parser.add_argument("--"+key,type=int,required=True)
    run(parser.parse_args())
