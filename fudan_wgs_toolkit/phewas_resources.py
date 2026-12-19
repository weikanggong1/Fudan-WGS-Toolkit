"""Process and cgroup memory checks for the single-sample pipeline."""
from __future__ import annotations
import hashlib
import io
import os
from pathlib import Path
import posixpath
import re

_SMAPS_HEADER = re.compile(r"^([0-9a-fA-F]+)-([0-9a-fA-F]+) [r-][w-][x-][ps] "
    r"[0-9a-fA-F]+ [0-9a-fA-F]+:[0-9a-fA-F]+ [0-9]+(?:\s+.*)?$")


_SMAPS_FIELD_KEY = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


_MEMORY_KIB = re.compile(r"\s*[0-9]+\s+kB\s*")


_PSS_COUNTERS = frozenset(("Rss", "Pss", "SwapPss"))


_PSS_REQUIRED = frozenset(("Rss", "Pss"))


_SMAPS_CAPTURE_LIMIT_BYTES = 32 * 1024**2


_SMAPS_CAPTURE_CHUNK_BYTES = 1024**2


def _capture_smaps(path):
    """Capture with stable data storage while each proc endpoint is open.

    Allocate 1 MiB plus an EOF probe before opening; on overflow close it,
    grow geometrically and reread the whole endpoint, up to the original
    32 MiB cap. Never combine prefixes or cache a buffer between calls.
    """
    limit = _SMAPS_CAPTURE_LIMIT_BYTES
    capacity = min(_SMAPS_CAPTURE_CHUNK_BYTES, limit)
    while True:
        storage = bytearray(capacity + 1)
        view = memoryview(storage)
        size = 0
        try:
            with path.open("rb", buffering=0) as stream:
                while True:
                    part = view[size:min(size + _SMAPS_CAPTURE_CHUNK_BYTES, capacity + 1)]
                    try:
                        count = stream.readinto(part)
                        if type(count) is not int or not 0 <= count <= len(part):
                            raise ValueError("invalid smaps capture byte stream")
                    finally:
                        part.release()
                    if count == 0:
                        return bytes(view[:size])
                    size += count
                    if size > capacity:
                        break
        finally:
            view.release()
            view = storage = part = None
        if capacity >= limit:
            raise ValueError("smaps capture byte limit exceeded")
        capacity = min(capacity * 2, limit)


def _memory_kib(tail):
    if _MEMORY_KIB.fullmatch(tail) is None:
        raise ValueError("memory counter must be nonnegative integer kB")
    return int(tail.split()[0])*1024


def _read_rollup_pss(path):
    values = {}
    fields = _PSS_COUNTERS | {"Pss_Anon", "Pss_File", "Pss_Shmem"}
    with path.open(encoding="utf-8",errors="replace") as stream:
        for line in stream:
            if _SMAPS_HEADER.fullmatch(line.rstrip("\n")) is not None:
                continue
            key, separator, tail = line.partition(":")
            if not separator or _SMAPS_FIELD_KEY.fullmatch(key) is None:
                raise ValueError("invalid rollup field format")
            if separator and key in fields:
                if key in values:
                    raise ValueError("duplicate rollup memory counter")
                values[key] = _memory_kib(tail)
    if not _PSS_REQUIRED <= values.keys():
        raise ValueError("incomplete rollup memory counters")
    return values


def _parse_smaps_lines(text):
    """Parse one bounded capture; any invalid block invalidates every total.

    Older kernels expose PSS only here. Each complete mapping contributes
    exactly once. VMA path/type cannot reliably split proportional anonymous,
    file and shared memory, so this fallback reports only Rss/Pss/SwapPss.
    """
    totals = dict.fromkeys(_PSS_COUNTERS,0)
    swap_complete = True
    current, previous_end, count = None,0,0
    with io.StringIO(text) as stream:
        for line in stream:
            key, separator, tail = line.partition(":")
            # The first colon of a VMA header follows its address range,
            # permissions and offset, so its key cannot be a valid field name.
            # Most lines are fields; avoid testing their full text as a VMA.
            if separator and _SMAPS_FIELD_KEY.fullmatch(key) is not None:
                if current is None:
                    raise ValueError("invalid smaps VMA or field format")
                if key in _PSS_COUNTERS:
                    if key in current:
                        raise ValueError("duplicate smaps VMA memory counter")
                    current[key] = _memory_kib(tail)
                continue
            header = _SMAPS_HEADER.fullmatch(line.rstrip("\n"))
            if header is not None:
                if current is not None:
                    if not _PSS_REQUIRED <= current.keys():
                        raise ValueError("incomplete smaps VMA memory counters")
                    for key in totals:
                        if key in current:
                            totals[key] += current[key]
                        else:
                            swap_complete = False
                start,end = (int(value,16) for value in header.groups())
                if start<previous_end or start>=end:
                    raise ValueError("invalid or overlapping smaps VMA addresses")
                current,previous_end = {},end
                count += 1
                continue
            raise ValueError("invalid smaps VMA or field format")
    if current is None or not _PSS_REQUIRED <= current.keys():
        raise ValueError("empty or incomplete smaps memory counters")
    for key in totals:
        if key in current:
            totals[key] += current[key]
        else:
            swap_complete = False
    if not swap_complete:
        totals["SwapPss"] = None
    return totals,count


_SMAPS_BULK_HEADER = (_SMAPS_HEADER.pattern[1:-1]
    .replace(r"(?:\s+.*)?", r"(?:[^\S\n][^\n]*)?"))


_SMAPS_BULK_BLOCK = re.compile(_SMAPS_BULK_HEADER + r"(?:\n|\Z)"
    r"(?P<fields>(?:[A-Za-z][A-Za-z0-9_]*:[^\n]*(?:\n|\Z)){0,64})")


_SMAPS_BULK_COUNTER = re.compile(r"^(Rss|Pss|SwapPss):([^\n]*)", re.MULTILINE)


def _parse_smaps_bulk(text):
    """Return complete totals, or None for the exact frozen-line fallback.

    Blocks are matched only at the current position. Every field name and
    every character is covered; field tails end at LF and are otherwise
    unrestricted, as before. Delimiters make each repetition unambiguous.
    An invalid long field/header can be scanned a constant number of times,
    never by an unanchored retry at every offset. At most64 fields enter one
    regex match; longer legal blocks use the same-capture line fallback, so
    adversarial short fields cannot amplify regex repetition-state memory.
    """
    totals=dict.fromkeys(_PSS_COUNTERS,0)
    position=previous_end=count=0;swap_complete=True
    while position<len(text):
        block=_SMAPS_BULK_BLOCK.match(text,position)
        if block is None or block.end()<=position:return None
        current={}
        begin,end=block.span('fields')
        for counter in _SMAPS_BULK_COUNTER.finditer(text,begin,end):
            key,tail=counter.groups()
            if key in current:return None
            try:current[key]=_memory_kib(tail)
            except (ValueError,OverflowError):return None
        if not _PSS_REQUIRED<=current.keys():return None
        try:start,finish=(int(value,16) for value in block.group(1,2))
        except (ValueError,OverflowError):return None
        if start<previous_end or start>=finish:return None
        for key in totals:
            if key in current:totals[key]+=current[key]
            else:swap_complete=False
        previous_end=finish;count+=1;position=block.end()
    if count==0:return None
    if not swap_complete:totals['SwapPss']=None
    return totals,count


def _read_smaps_pss(path):
    """Fresh bounded capture, complete bulk grammar or same-capture fallback."""
    captured=_capture_smaps(path)
    text=captured.decode('utf-8',errors='replace')
    result=_parse_smaps_bulk(text)
    return _parse_smaps_lines(text) if result is None else result


def _pss_read_error(source, error):
    """Fixed private diagnostic categories; never copy paths or raw contents."""
    if isinstance(error, (FileNotFoundError, ProcessLookupError)):
        reason = "endpoint_unavailable"
    elif isinstance(error, PermissionError):
        reason = "endpoint_permission_denied"
    elif isinstance(error, OSError):
        reason = "endpoint_read_failed"
    else:
        known = {"memory counter must be nonnegative integer kB",
            "invalid rollup field format", "duplicate rollup memory counter",
            "incomplete rollup memory counters", "invalid smaps capture byte stream",
            "smaps capture byte limit exceeded", "incomplete smaps VMA memory counters",
            "invalid or overlapping smaps VMA addresses", "invalid smaps VMA or field format",
            "duplicate smaps VMA memory counter", "empty or incomplete smaps memory counters"}
        reason = str(error) if str(error) in known else "invalid_endpoint_data"
    return dict(source=source, error_type=type(error).__name__,
                errno=error.errno if isinstance(error, OSError) else None, reason=reason)


def _exiting_no_attached_mm(pid, *, proc_root=Path('/proc')):
    """Conservative procfs classification, never an exit or physical-free proof.

    Linux detaches task->mm before mmput/exit_mmap/filesystem close completes.
    All predicates below are required. Missing/denied/malformed data remains
    unknown. Other live threads are deliberately unsupported by this branch.
    """
    try:
        if type(pid) is not int or pid<=0:return None
        root=proc_root/str(pid)
        def bounded(path,cap):
            storage=bytearray(cap+1);view=memoryview(storage);used=0;part=None
            try:
                with path.open('rb',buffering=0) as stream:
                    while used<len(storage):
                        part=view[used:]
                        try:count=stream.readinto(part)
                        finally:part.release();part=None
                        if type(count) is not int or count<0 or count>len(storage)-used:
                            raise ValueError('invalid no-mm metadata byte stream')
                        if count==0:
                            return bytes(view[:used])
                        used+=count
                    raise ValueError('no-mm metadata exceeds bound')
            finally:
                if part is not None:part.release()
                view.release();part=view=storage=None
        def stat():
            raw=bounded(root/'stat',16384);fields=raw.rsplit(b')',1)[1].split()
            if int(raw.split(b'(',1)[0])!=pid or len(fields)<20:raise ValueError('invalid no-mm stat')
            row=dict(uid=root.stat().st_uid,start_ticks=int(fields[19]),flags=int(fields[6]),num_threads=int(fields[17]),state=fields[0].decode('ascii'))
            if row['uid']!=os.getuid() or row['start_ticks']<=0 or row['num_threads']!=1:raise ValueError('no-mm identity/threads unsupported')
            if not row['flags']&0x4 or row['flags']&0x200000:raise ValueError('not exiting userspace task')
            if row['state']not in ('R','S','D','T','t','W','K','P','I'):raise ValueError('not nonterminal exiting state')
            return row
        boot=bounded(proc_root/'sys/kernel/random/boot_id',128).decode('ascii').strip()
        if re.fullmatch('[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}',boot)is None:return None
        before=stat();tids=sorted(int(q.name)for q in (root/'task').iterdir())
        if tids!=[pid]:return None
        raw_status=bounded(root/'status',65536)
        if not raw_status.endswith(b'\n') or b'\x00'in raw_status:return None
        status={}
        for line in raw_status.decode('utf-8').splitlines():
            key,sep,value=line.partition(':')
            if not sep or not key or key in status:return None
            status[key]=value.strip()
        if int(status.get('Pid','0'))!=pid or int(status.get('Tgid','0'))!=pid or int(status.get('Threads','0'))!=1:return None
        uids=status.get('Uid','').split()
        if len(uids)!=4 or any(int(uid)!=before['uid']for uid in uids):return None
        if any(key.startswith(('Vm','Rss'))or key=='HugetlbPages'for key in status):return None
        statm=bounded(root/'statm',256).split()
        if len(statm)!=7 or any(value!=b'0'for value in statm):return None
        if bounded(root/'smaps',0)!=b'' or bounded(root/'maps',0)!=b'':return None
        after=stat();tids_after=sorted(int(q.name)for q in (root/'task').iterdir())
        if bounded(proc_root/'sys/kernel/random/boot_id',128).decode('ascii').strip()!=boot:return None
        if tids_after!=tids or any(before[k]!=after[k]for k in ('uid','start_ticks','num_threads')):return None
        # No attached mm says nothing about completion of mmput/kernel teardown.
        return dict(classification='verified_exiting_no_attached_mm',pid=pid,
            uid=before['uid'],start_ticks=before['start_ticks'],boot_id=boot,state_before=before['state'],state_after=after['state'],
            flags_before=before['flags'],flags_after=after['flags'],task_TIDs=tids,
            stat_num_threads=1,status_Threads=1,status_Vm_Rss_keys=[],statm_fields=[0]*7,
            smaps_bytes=0,maps_bytes=0,status_sha256=hashlib.sha256(raw_status).hexdigest(),
            process_exit_confirmed=False,lease_release_authorized=False,
            physical_teardown_memory_status='unknown_not_measured',PSS_zero_inferred=False)
    except (OSError,ValueError,IndexError,UnicodeError,TypeError):
        return None


def _process_memory_counters(pid, *, include_pss):
    """Read one endpoint; unavailable PSS remains unknown rather than zero."""
    status = {}
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            key, separator, tail = line.partition(":")
            if separator and key in ("VmRSS", "RssAnon", "RssFile", "RssShmem", "VmSwap"):
                status[key] = int(tail.split()[0])*1024
    except (OSError, ValueError, IndexError):
        pass
    rollup = {}
    pss_source,smaps_vma_count = None,None
    pss_read_errors = []
    exiting_no_attached_mm = None
    if include_pss:
        try:
            rollup = _read_rollup_pss(Path(f"/proc/{pid}/smaps_rollup"))
            pss_source = "smaps_rollup"
        except (OSError, ValueError, IndexError) as error:
            pss_read_errors.append(_pss_read_error("smaps_rollup", error))
            try:
                rollup,smaps_vma_count = _read_smaps_pss(Path(f"/proc/{pid}/smaps"))
                pss_source = "smaps"
            except (OSError, ValueError, IndexError) as error:
                pss_read_errors.append(_pss_read_error("smaps", error))
                # Never keep counters accumulated before a partial read or
                # malformed later VMA; RSS may still be diagnostic status data.
                rollup = {}
                if isinstance(error,ValueError) and str(error)=='empty or incomplete smaps memory counters':
                    exiting_no_attached_mm=_exiting_no_attached_mm(pid)
    return dict(rss_bytes=rollup.get("Rss",status.get("VmRSS")),
        pss_bytes=rollup.get("Pss"), anonymous_rss_bytes=status.get("RssAnon"),
        mapped_file_rss_bytes=status.get("RssFile"), shared_rss_bytes=status.get("RssShmem"),
        anonymous_pss_bytes=rollup.get("Pss_Anon"), mapped_file_pss_bytes=rollup.get("Pss_File"),
        shared_pss_bytes=rollup.get("Pss_Shmem"), swap_bytes=status.get("VmSwap"),
        swap_pss_bytes=rollup.get("SwapPss"),pss_source=pss_source,
        pss_coverage_complete=pss_source is not None,smaps_vma_count=smaps_vma_count,
        pss_read_errors=pss_read_errors,exiting_no_attached_mm=exiting_no_attached_mm)


def _verified_children(pid, *, strict=False):
    """Loader-spawned children are attached to their TID, not just the leader."""
    children = set()
    try:
        for task in Path(f"/proc/{pid}/task").iterdir():
            try:
                children.update(int(value) for value in (task/"children").read_text().split())
            except (FileNotFoundError, ProcessLookupError):
                continue
            except (OSError, ValueError):
                if strict:
                    raise RuntimeError("task descendant membership cannot be read safely")
    except (FileNotFoundError, ProcessLookupError):
        pass
    except OSError:
        if strict:
            raise RuntimeError("task thread membership cannot be read safely")
    result = []
    for child in children:
        try:
            fields = Path(f"/proc/{child}/stat").read_text().rsplit(")",1)[1].split()
            if int(fields[1]) == pid:
                result.append(child)
        except (FileNotFoundError, ProcessLookupError):
            pass
        except (OSError, ValueError, IndexError):
            if strict:
                raise RuntimeError("task child identity cannot be read safely")
    return result


def _unescape(value):
    return re.sub(r"\\(040|011|012|134)", lambda m: chr(int(m.group(1),8)), value)


def _memory_directories():
    """Resolve memory memberships against Linux mount and cgroup namespaces."""
    memberships, mounts = [], []
    try:
        raw = Path("/proc/self/cgroup").read_text()
        for line in raw.splitlines():
            parts = line.split(":",2)
            if len(parts) != 3:
                continue
            if parts[0] == "0" and not parts[1]:
                memberships.append((2,parts[2]))
            elif "memory" in parts[1].split(","):
                memberships.append((1,parts[2]))
        for line in Path("/proc/self/mountinfo").read_text().splitlines():
            left, separator, right = line.partition(" - ")
            a,b = left.split(),right.split()
            if not separator or len(a)<6 or len(b)<3:
                continue
            if b[0] == "cgroup2":
                version = 2
            elif b[0] == "cgroup" and "memory" in ",".join([b[1],b[2],a[5]]).split(","):
                version = 1
            else:
                continue
            mounts.append((version,_unescape(a[3]),Path(_unescape(a[4]))))
    except OSError:
        pass
    result = []
    for version,membership in memberships:
        group = posixpath.normpath("/"+membership.lstrip("/"))
        for candidate,root,mount in mounts:
            if candidate != version:
                continue
            root = posixpath.normpath("/"+root.lstrip("/"))
            if root == "/":
                relative = group.lstrip("/")
            elif group == root:
                relative = ""
            elif group.startswith(root+"/"):
                relative = group[len(root)+1:]
            else:
                relative = group.lstrip("/")
            leaf = mount/relative
            # A cgroup namespace may name its own root '/', while a host
            # mount exposes that root directly rather than another subdir.
            if not leaf.exists() and mount.exists():
                leaf = mount
            if leaf.exists():
                result.append((version,leaf,mount))
    if not result:
        for version,path in ((1,Path("/sys/fs/cgroup/memory")),(2,Path("/sys/fs/cgroup"))):
            if (path/("memory.limit_in_bytes" if version == 1 else "memory.max")).exists():
                result.append((version,path,path))
    return result


def _ancestors(leaf, mount):
    current = leaf
    while True:
        yield current
        if current == mount or mount not in current.parents:
            return
        current = current.parent


def _memory_constraint(version, directory):
    try:
        limit_text = (directory/("memory.limit_in_bytes" if version == 1 else "memory.max")).read_text().strip()
    except FileNotFoundError:
        # The cgroup v2 hierarchy root can expose counters without a max
        # controller file. No visible limit exists at that level.
        return None
    except OSError as error:
        raise RuntimeError("visible cgroup memory limit cannot be read safely") from error
    try:
        if limit_text == "max":
            return None
        maximum = int(limit_text)
        if maximum < 0:
            raise ValueError("negative memory limit")
        if maximum >= 2**60:
            return None
        current = int((directory/("memory.usage_in_bytes" if version == 1 else "memory.current")).read_text())
        stats = dict(line.split() for line in (directory/"memory.stat").read_text().splitlines())
        inactive = int(stats.get("total_inactive_file",stats.get("inactive_file",0))) if version == 1 else int(stats.get("inactive_file",0))
        if current < 0 or inactive < 0:
            raise ValueError("negative memory pressure counter")
        prefix = "total_" if version == 1 else ""
        def counter(*names):
            for name in names:
                if name in stats:
                    value = int(stats[name])
                    if value<0:raise ValueError("negative memory telemetry counter")
                    return value
            return None
        return dict(current_bytes=current,limit_bytes=maximum,inactive_file_bytes=inactive,
            effective_current_bytes=max(0,current-inactive),scope=f"cgroup_v{version}",
            anonymous_bytes=counter(prefix+"rss","anon","rss"),
            file_cache_bytes=counter(prefix+"cache","file","cache"),
            mapped_file_bytes=counter(prefix+"mapped_file","file_mapped","mapped_file"),
            shared_memory_bytes=counter(prefix+"shmem","shmem"),
            swap_bytes=counter(prefix+"swap","swap"),kernel_bytes=counter("kernel"),
            slab_bytes=counter("slab"),inactive_file_is_reclaimable_estimate=True,
            current_bytes_include_shared_background=True)
    except (OSError,ValueError) as error:
        # Never silently discard a finite ancestor because its usage/stat
        # read failed: the wider physical limit cannot substitute for it.
        raise RuntimeError("finite cgroup memory pressure cannot be read safely") from error


def read_host_memory():
    """Read all finite memory ancestors plus physical available memory.

    As in the established runner, inactive file-cache pages are reclaimable and
    excluded from current pressure. Every finite ancestor is checked; a parent
    with other jobs may constrain admission more than its child limit alone.
    Reports contain anonymous numerical constraints, not membership paths.
    """
    constraints, seen = [], set()
    for version,leaf,mount in _memory_directories():
        for directory in _ancestors(leaf,mount):
            key = (version,str(directory))
            if key not in seen:
                seen.add(key)
                constraint = _memory_constraint(version,directory)
                if constraint:
                    constraint["visible_ancestor_index"] = len(constraints)
                    constraints.append(constraint)
    try:
        values = {line.split(":",1)[0]:int(line.split()[1])*1024
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith(("MemTotal:","MemAvailable:"))}
        if "MemTotal" in values and "MemAvailable" in values:
            effective = max(0,values["MemTotal"]-values["MemAvailable"])
            constraints.append(dict(current_bytes=effective,limit_bytes=values["MemTotal"],
                inactive_file_bytes=0,effective_current_bytes=effective,scope="system_available_memory"))
    except (OSError,ValueError,IndexError) as error:
        raise RuntimeError("physical available memory cannot be read safely") from error
    if "MemTotal" not in values or "MemAvailable" not in values:
        raise RuntimeError("physical available memory counters are incomplete")
    if not constraints:
        raise RuntimeError("live host memory constraints cannot be read safely")
    chosen = min(constraints,key=lambda c:c["limit_bytes"]-c["effective_current_bytes"])
    return dict(chosen,constraints=constraints)
