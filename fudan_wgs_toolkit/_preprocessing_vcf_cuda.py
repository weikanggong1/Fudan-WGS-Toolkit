"""CUDA validation of normalized single-sample VCF bodies for PLINK2 readback.

This module never writes the primary PLINK results.  It computes an independent
ordered allele stream and hard-call BED bytes, checked against PLINK2 by the
usual splitter.  Only the standard library, CUDA driver and supplied CUDA
compiler are needed.  The controller may run without a Python GPU framework.
"""
from __future__ import annotations

from array import array
from contextlib import contextmanager, nullcontext
import ctypes as ct
import gzip
import json
import stat
import fcntl
import os
import hashlib
from itertools import accumulate
import math
from pathlib import Path
import re
import subprocess
import tempfile
import time
from uuid import UUID


# No architecture-specific intrinsics. Both NVRTC and nvcc build this same
# integer-only code. One thread parses one VCF row. The output key is always
# shorter than the input so it can be written back to that thread's own row.
_KERNEL = r"""
typedef unsigned int u32;
typedef unsigned char u8;

__device__ bool dna(char c) {
    return c=='A' || c=='C' || c=='G' || c=='T' || c=='N' ||
           c=='a' || c=='c' || c=='g' || c=='t' || c=='n';
}

__device__ int genotype(const char* s, u32 size) {
    if (size==1 && s[0]=='.') return 1;
    if (size!=3 || (s[1]!='/' && s[1]!='|')) return -1;
    if (s[0]=='.' && s[2]=='.') return 1;
    if ((s[0]!='0' && s[0]!='1') || (s[2]!='0' && s[2]!='1')) return -1;
    // PLINK A1 = ALT. In the one-subject SNP-major file the high six
    // bits of each BED record must be zero.
    return s[0]!=s[2] ? 2 : (s[0]=='0' ? 3 : 0);
}

extern "C" __global__ void parse_rows(
        char* raw,const u32* starts,u32 count,u32* lengths,u32* positions,
        u8* status,u8* calls,u32* max_allele) {
    const u32 k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=count) return;
    char* s=raw+starts[k];
    u32 n=starts[k+1]-starts[k];
    status[k]=100; calls[k]=255; lengths[k]=0; positions[k]=0;
    if (n && s[n-1]=='\n') --n;
    if (n && s[n-1]=='\r') --n;
    if (n && s[0]=='#') { status[k]=99; return; }
    u32 b[11]; b[0]=0; b[10]=n+1;
    int col=1;
    for(u32 i=0;i<n;++i) {
        if(s[i]=='\t') {
            if (col==10) return;
            b[col++]=i+1;
        }
    }
    if(col!=10) return;
    const u32 cend=b[1]-1;
    const u32 cb=cend>=3 && s[0]=='c' && s[1]=='h' && s[2]=='r' ? 3 : 0;
    status[k]=0;  // Non-autosomes do not enter the PLINK export.
    if(cb==cend || cend-cb>2 || s[cb]=='0') return;
    u32 chrom=0;
    for(u32 i=cb;i<cend;++i) {
        if (s[i]<'0' || s[i]>'9') return;
        chrom=chrom*10+(s[i]-'0');
    }
    if(chrom>22) return;
    status[k]=101;
    u32 pos=0;
    for(u32 i=b[1];i<b[2]-1;++i) {
        if(s[i]<'0' || s[i]>'9') return;
        u32 digit=s[i]-'0';
        if(pos>(2147483647U-digit)/10) return;
        pos=pos*10+digit;
    }
    if(!pos) return;
    u32 pos_start=b[1];
    while(s[pos_start]=='0') ++pos_start;
    const u32 ref=b[4]-1-b[3], alt=b[5]-1-b[4];
    status[k]=102;
    if(!ref || !alt || (alt==1 && s[b[4]]=='.')) return;
    for(u32 i=0;i<ref;++i) if(!dna(s[b[3]+i])) return;
    bool equal=ref==alt;
    for(u32 i=0;i<alt;++i) {
        const u8 c=s[b[4]+i];
        if(c==',' || c<=32 || c>=127) return;
        if(equal && s[b[3]+i]!=c) equal=false;
    }
    if(equal) return;
    int gt=-1, field=0;
    status[k]=103;
    u32 start=b[8];
    for(u32 i=start;i<b[9];++i) {
        if(s[i]==':' || s[i]=='\t') {
            if(i-start==2 && s[start]=='G' && s[start+1]=='T') {
                if(gt>=0) return;
                gt=field;
            }
            ++field; start=i+1;
        }
    }
    if(gt<0) return;
    start=b[9];
    while(gt>0 && start<n) if(s[start++]==':') --gt;
    if(gt>0) return;
    u32 stop=start;
    while(stop<n && s[stop]!=':') ++stop;
    int call=genotype(s+start,stop-start);
    if(call<0) {status[k]=104;return;}
    atomicMax(max_allele, ref>alt?ref:alt);
    u32 out=0;
    for(u32 i=cb;i<cend;++i) s[out++]=s[i];
    s[out++]='\t';
    for(u32 i=pos_start;i<b[2]-1;++i) s[out++]=s[i];
    s[out++]='\t';
    for(u32 i=b[3];i<b[5]-1;++i) s[out++]=s[i];
    s[out++]='\n';
    calls[k]=u8(call); status[k]=u8(chrom); positions[k]=pos; lengths[k]=out;
}

extern "C" __global__ void compact_axis(
        const char* raw, const u32* starts, u32 count, const u32* ends, char* axis) {
    const u32 k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=count) return;
    for(u32 i=ends[k];i<ends[k+1];++i) axis[i]=raw[starts[k]+i-ends[k]];
}
"""


_ARCH = "compute_75"
_CACHE_LIMIT = 2**20


def _nvcc(prefix, tool, directory):
    with tempfile.TemporaryDirectory(dir=directory) as folder:
        src = Path(folder) / "parse.cu"
        ptx = src.with_suffix(".ptx")
        src.write_text(_KERNEL)
        command = [str(tool), "--ptx", "--std=c++14", "-arch=" + _ARCH,
                   "-I" + str(prefix / "include"), str(src), "-o", str(ptx)]
        for compiler in ("x86_64-conda-linux-gnu-g++", "g++"):
            if (prefix / "bin" / compiler).is_file():
                command.extend(["-ccbin", str(prefix / "bin" / compiler)])
                break
        env = dict(os.environ, PATH=f"{prefix}/bin:{prefix}/nvvm/bin:/usr/bin:/bin",
                   TMPDIR=folder, LD_LIBRARY_PATH=f"{prefix}/lib:{prefix}/lib64")
        for key in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "CPATH", "CPLUS_INCLUDE_PATH"):
            env.pop(key, None)
        subprocess.run(command, check=True, stdin=subprocess.DEVNULL, env=env)
        return ptx.read_bytes()


class _NVRTCUnavailable(RuntimeError):
    """Runtime compiler unavailable or unable to compile the kernel."""


def _nvrtc(tool):
    nvrtc = ct.CDLL(str(tool))
    program = ct.c_void_p()
    if nvrtc.nvrtcCreateProgram(ct.byref(program), _KERNEL.encode(), b'parse.cu', 0, None, None):
        raise RuntimeError("Cannot create VCF NVRTC program")
    try:
        opts = (ct.c_char_p * 1)(("--gpu-architecture=" + _ARCH).encode())
        if nvrtc.nvrtcCompileProgram(program, 1, opts):
            n = ct.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(program, ct.byref(n))
            info = ct.create_string_buffer(n.value)
            nvrtc.nvrtcGetProgramLog(program, info)
            raise RuntimeError("VCF NVRTC compilation failed: " + info.value.decode())
        n = ct.c_size_t()
        if nvrtc.nvrtcGetPTXSize(program, ct.byref(n)):
            raise RuntimeError("VCF NVRTC PTX size is unavailable")
        buf = ct.create_string_buffer(n.value)
        if nvrtc.nvrtcGetPTX(program, buf):
            raise RuntimeError("VCF NVRTC PTX extraction failed")
        return buf.raw
    finally:
        nvrtc.nvrtcDestroyProgram(ct.byref(program))


def _cache_directory(build_dir):
    location = build_dir or os.environ.get("FUDAN_WGS_VCF_PTX_DIR")
    if not location:
        root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        location = root / "fudan-wgs" / "vcf-ptx-v1"
    folder = Path(location).expanduser().absolute()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    meta = folder.lstat()
    if not stat.S_ISDIR(meta.st_mode) or meta.st_uid != os.getuid() or meta.st_mode & 0o077:
        raise PermissionError("CUDA VCF cache must be a private, owner-only directory")
    return folder


def _tool_identity(path):
    f = path.resolve(strict=True)
    s = f.stat()
    return [str(f), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def _compiler_files(prefix, name, tool):
    # Record a hash at build time. The full POSIX identity lets the warm path
    # avoid re-reading a large network-mounted compiler library on every sample.
    files = [tool]
    if name == "nvrtc":
        files.extend(sorted(tool.parent.glob("libnvrtc-builtins.so*")))
    else:
        files.extend(prefix / rel for rel in ("bin/cudafe++", "nvvm/bin/cicc",
                                              "bin/x86_64-conda-linux-gnu-g++", "bin/g++",
                                              "include/cuda_runtime.h"))
    return [_tool_identity(f) for f in files if f.is_file()]


@contextmanager
def _private_file(path, lock=False):
    flags = os.O_NONBLOCK | os.O_NOFOLLOW
    flags |= (os.O_CREAT | os.O_RDWR) if lock else os.O_RDONLY
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "r+b" if lock else "rb") as f:
        s = os.fstat(fd)
        if (not stat.S_ISREG(s.st_mode) or s.st_uid != os.getuid() or s.st_nlink != 1
                or s.st_mode & 0o077):
            raise PermissionError("Unsafe VCF PTX cache entry")
        if lock:
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield f


def _artifact(prefix, name, tool, folder):
    source = hashlib.sha256(_KERNEL.encode()).hexdigest()
    binding = dict(schema=1, source_sha256=source, arch=_ARCH, compiler=name, prefix=str(prefix),
                   module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   tool_files=_compiler_files(prefix, name, tool))
    key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    path = folder / (key + ".json")
    # A published record is immutable and read via a single descriptor. Only
    # writers need to take the (potentially remote) filesystem lock. Readers
    # still check permissions, the binding and the complete content hash.
    existing = path.is_file()
    guard = nullcontext() if existing else _private_file(folder / (key + ".lock"), lock=True)
    with guard:
        seconds = 0.
        try:
            with _private_file(path) as f:
                raw = f.read(_CACHE_LIMIT + 1)
        except FileNotFoundError:
            if existing:
                raise RuntimeError("Published VCF PTX disappeared while being read")
            raw = None
        if raw is None:
            started = time.monotonic()
            with tool.open("rb") as f:
                digest = hashlib.sha256()
                for chunk in iter(lambda: f.read(4 << 20), b""):
                    digest.update(chunk)
            if name == "nvrtc":
                try:
                    ptx = _nvrtc(tool)
                except (OSError, RuntimeError) as exc:
                    raise _NVRTCUnavailable(str(exc)) from exc
            else:
                ptx = _nvcc(prefix, tool, folder)
            if _compiler_files(prefix, name, tool) != binding["tool_files"]:
                raise RuntimeError("VCF compiler changed during compilation")
            if not ptx or b"parse_rows" not in ptx or b"compact_axis" not in ptx:
                raise RuntimeError("Incomplete CUDA VCF PTX")
            record = dict(binding=binding, compiler_sha256=digest.hexdigest(),
                          ptx_sha256=hashlib.sha256(ptx).hexdigest(), ptx=ptx.decode("ascii"))
            # Publish the binding and the exact PTX together. No sample or
            # device access is needed to precompile this portable artifact.
            with tempfile.TemporaryDirectory(dir=folder) as stage:
                tmp = Path(stage) / "build.json"
                with tmp.open("x") as f:
                    os.fchmod(f.fileno(), 0o600)
                    json.dump(record, f)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, path)
            seconds = time.monotonic() - started
        else:
            if len(raw) > _CACHE_LIMIT:
                raise ValueError("Invalid VCF PTX cache size")
            record = json.loads(raw)
            ptx = record["ptx"].encode("ascii")
            if (record["binding"] != binding or hashlib.sha256(ptx).hexdigest() != record["ptx_sha256"]
                    or not re.fullmatch("[a-f0-9]{64}", record["compiler_sha256"])):
                raise ValueError("VCF PTX cache binding or checksum mismatch")
    return dict(compiler=name, source_sha256=source, compiler_sha256=record["compiler_sha256"],
                ptx_sha256=record["ptx_sha256"], cache_key=key, cache_hit=raw is not None,
                compile_seconds=seconds, target_arch=_ARCH), ptx


def _compiler(prefix, *, build_dir=None):
    prefix = Path(prefix).resolve(strict=True)
    folder = _cache_directory(build_dir)
    nvcc = prefix / "bin/nvcc"
    for directory in (prefix/"lib", prefix/"lib64", prefix/"targets/x86_64-linux/lib"):
        tool = next((p for p in sorted(directory.glob("libnvrtc.so*")) if p.is_file()), None)
        if tool is not None:
            try:
                return _artifact(prefix, "nvrtc", tool, folder)
            except _NVRTCUnavailable:
                if not nvcc.is_file():
                    raise
                # Header-only runtime installers may lack NVRTC builtins.
                break
    if not nvcc.is_file():
        raise RuntimeError("VCF CUDA mode requires nvcc or NVRTC in the supplied prefix")
    return _artifact(prefix, "nvcc", nvcc, folder)


def precompile(conda_prefix, *, build_dir=None):
    """Prime the private PTX cache without a visible device or sample data.

    Both this command and scan() use FUDAN_WGS_VCF_PTX_DIR when set. For a
    custom build_dir, export that same path before running preprocessing.
    """
    info, _ = _compiler(conda_prefix, build_dir=build_dir)
    return info


def _checked(fn,*args):
    status=fn(*args)
    if status:
        raise RuntimeError(f'CUDA {fn.__name__} failed with status {status}')


@contextmanager
def _device(uuid, ptx, size):
    if not isinstance(uuid,str) or not re.fullmatch(r'GPU-[a-fA-F0-9-]{36}',uuid):
        raise ValueError('Supply the full allocated GPU UUID')
    key=UUID(uuid[4:]).bytes
    driver=ct.CDLL('libcuda.so.1')
    _checked(driver.cuInit,0)
    count=ct.c_int()
    _checked(driver.cuDeviceGetCount,ct.byref(count))
    gpu=ct.c_int()
    ident=(ct.c_ubyte*16)()
    for ordinal in range(count.value):
        _checked(driver.cuDeviceGet,ct.byref(gpu),ordinal)
        _checked(driver.cuDeviceGetUuid_v2,ct.byref(ident),gpu)
        if bytes(ident)==key:
            break
    else:
        raise RuntimeError('Requested VCF GPU UUID is not visible')
    ctx=ct.c_void_p()
    _checked(driver.cuCtxCreate_v2,ct.byref(ctx),0,gpu)
    try:
        mod=ct.c_void_p()
        _checked(driver.cuModuleLoadData,ct.byref(mod),ct.c_char_p(ptx))
        parse,pack=ct.c_void_p(),ct.c_void_p()
        _checked(driver.cuModuleGetFunction,ct.byref(parse),mod,b'parse_rows')
        _checked(driver.cuModuleGetFunction,ct.byref(pack),mod,b'compact_axis')
        buf=ct.c_uint64()
        _checked(driver.cuMemAlloc_v2,ct.byref(buf),ct.c_size_t(size))
        yield driver,buf.value,parse,pack
    finally:
        # The isolated context owns all allocations and modules, even on failure.
        _checked(driver.cuCtxDestroy_v2,ctx)


def _launch(driver,fn,n,*args):
    values=[ct.c_uint32(n) if a is None else ct.c_uint64(a) for a in args]
    params=(ct.c_void_p*len(args))(*(ct.addressof(v) for v in values))
    _checked(driver.cuLaunchKernel,fn,(n+127)//128,1,1,128,1,1,0,None,params,None)


def _parse(device,raw,starts,limit):
    driver,base,parse,pack=device
    n=len(starts)-1
    # One persistent arena. The prefix-sum output reuses the length storage.
    p=base+((len(raw)+3)&~3)
    lengths=p+4*(n+1)
    positions=lengths+4*(n+1)
    maximum=positions+4*n
    status=maximum+4
    calls=status+n
    axis=calls+n
    if n<=0 or axis+len(raw)-base>limit:
        raise MemoryError('Normalized VCF block exceeds the CUDA workspace limit')
    def put(addr,value):
        _checked(driver.cuMemcpyHtoD_v2,ct.c_uint64(addr),ct.c_char_p(value),ct.c_size_t(len(value)))
    def get(addr,count):
        buf=ct.create_string_buffer(count)
        _checked(driver.cuMemcpyDtoH_v2,buf,ct.c_uint64(addr),ct.c_size_t(count))
        return buf.raw
    put(base,raw)
    put(p,starts.tobytes())
    put(maximum,b'\0'*4)
    _launch(driver,parse,n,base,p,None,lengths,positions,status,calls,maximum)
    row_sizes=array('I',get(lengths,n*4))
    ends=array('I',accumulate(row_sizes,initial=0))
    if ends[-1]>len(raw):
        raise RuntimeError('Invalid VCF compacted axis length')
    put(lengths,ends.tobytes())
    _launch(driver,pack,n,base,p,None,lengths,axis)
    key_bytes=get(axis,ends[-1]) if ends[-1] else b''
    result=get(status,2*n)
    return (result[:n],result[n:].replace(b'\xff',b''),key_bytes,ends,
            array('I',get(positions,n*4)),int.from_bytes(get(maximum,4),'little'))

_ERRORS = {
    100:'Malformed single-sample VCF',
    101:'Invalid autosomal VCF coordinate',
    102:'BED requires normalized biallelic alleles; VCF is retained',
    103:'Missing hard-call GT',
    104:'Partial, haploid or non-biallelic GT cannot be silently coerced',
}


def _blocks(src,budget):
    # Split by both bytes and count. Keep a record whole across gzip/BGZF blocks.
    target=min(8*2**20,budget//6)
    max_rows=min(262144,budget//40)
    while True:
        data=src.read(target)
        if not data:return
        if not data.endswith(b'\n'):
            data+=src.readline(target)
            if not data.endswith(b'\n') and len(data)==2*target:
                raise ValueError('VCF line exceeds the bounded CUDA record buffer')
        if b'\0' in data:raise ValueError('Unexpected NUL in VCF')
        if b'\r' in data:data=data.replace(b'\r\n',b'\n')
        if not data.endswith(b'\n'):data+=b'\n'
        # bytes.splitlines treats an unexpected CR as a record separator.
        if b'\r' in data:raise ValueError('Malformed VCF line ending')
        lines=data.splitlines(keepends=True)
        for offset in range(0,len(lines),max_rows):
            portion=lines[offset:offset+max_rows]
            yield (data if len(lines)<=max_rows else b''.join(portion),
                   array('I',accumulate(map(len,portion),initial=0)))


def scan(vcf,sample_id,target,*,gpu_uuid,conda_prefix,gpu_memory_limit_gib):
    """Verify VCF fields and encode all autosomal hard calls on one named GPU."""
    from ._preprocessing_io import _BED_HEADER

    if (type(gpu_memory_limit_gib) not in (float,int) or not math.isfinite(gpu_memory_limit_gib)
            or not 0 < gpu_memory_limit_gib <= 18):
        raise ValueError('CUDA VCF memory budget must be finite and in (0,18] GiB')
    budget=min(32*2**20,int(gpu_memory_limit_gib*2**30))
    if budget<2**20:raise ValueError('CUDA VCF processing needs at least 1 MiB')
    if conda_prefix is None:raise ValueError('A CUDA tool prefix is required')
    if array('I').itemsize!=4:raise RuntimeError('Expected 32-bit unsigned array storage')
    started=time.monotonic()
    receipt,ptx=_compiler(conda_prefix)
    ptx_seconds=time.monotonic()-started
    counts,excluded={},{}
    chrom=pos=None
    seen=set()
    keys=b''
    previous=None
    header=False
    maximum=1
    blocks=checked=0
    target=Path(target)
    target.mkdir()
    with (_device(gpu_uuid,ptx,budget) as device, gzip.open(vcf,'rb') as stream,
          (target/'axis.tsv').open('xb') as axis,(target/'expected.bed').open('xb') as bed):
        bed.write(_BED_HEADER)
        setup=time.monotonic()-started
        for raw,starts in _blocks(stream,budget):
            status,encoded,keys,ends,positions,block_max=_parse(device,raw,starts,budget)
            blocks+=1
            maximum=max(maximum,block_max)
            last=-1
            for i,state in enumerate(status):
                if state==99:
                    if raw.startswith(b'#CHROM\t',starts[i]):
                        if header:raise ValueError('Duplicate VCF sample header')
                        names=raw[starts[i]:starts[i+1]].decode().rstrip('\r\n').split('\t')[9:]
                        if names!=[sample_id]:
                            raise ValueError('VCF must contain exactly the requested single sample')
                        header=True
                    continue
                if not header:raise ValueError('Malformed single-sample VCF')
                if state in _ERRORS:raise ValueError(_ERRORS[state])
                if not state:
                    name=raw[starts[i]:raw.index(b'\t',starts[i],starts[i+1])].decode()
                    excluded[name]=excluded.get(name,0)+1
                    continue
                if state!=chrom:
                    if state in counts:raise ValueError('Non-contiguous VCF chromosome order')
                    chrom=state
                    pos=-1
                    counts[chrom]=0
                value=positions[i]
                if value<pos:raise ValueError('VCF positions must be ordered')
                if value==pos:
                    if not seen:
                        seen.add(previous if last<0 else keys[ends[last]:ends[last+1]])
                    identity=keys[ends[i]:ends[i+1]]
                    if identity in seen:raise ValueError('Duplicate variant identity')
                    seen.add(identity)
                elif seen:seen.clear()
                pos=value
                counts[chrom]+=1
                last=i
            if last>=0:previous=keys[ends[last]:ends[last+1]]
            checked+=len(encoded)
            bed.write(encoded)
            axis.write(keys)
    if not header:raise ValueError('Missing VCF sample header')
    if sum(counts.values())!=checked:raise RuntimeError('CUDA genotype count mismatch')
    return dict(chromosome_counts={str(k):v for k,v in counts.items()},
                excluded_non_autosomal_records=excluded,variants=checked,samples=1,
                maximum_allele_length=maximum,
                retained='hard diploid GT, missing state, CHR/POS/REF/ALT and order',
                not_encoded_in_bed=['phase','INFO','QUAL','FILTER','FORMAT fields other than GT'],
                cuda=dict(backend='native_vcf_cuda',gpu_uuid=gpu_uuid,**receipt,
                          ptx_seconds=ptx_seconds,driver_setup_seconds=setup-ptx_seconds,
                          workspace_bytes=budget,
                          batches=blocks,kernel_launches=2*blocks,hard_calls=checked,
                          setup_seconds=setup,wall_seconds=time.monotonic()-started))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=precompile.__doc__)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(precompile(args.prefix, build_dir=args.build_dir), indent=2))
