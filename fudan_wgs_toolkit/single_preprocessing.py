"""One subject's paired FASTQ -> GVCF/VCF -> verified autosomal PLINK.

Conda supplies the established open-source callers. CUDA can clean paired
reads, evaluate PairHMM likelihoods and verify the VCF before PLINK readback.
All commands and evidence are local and may contain sensitive identifiers.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import stat
import subprocess
import sys
import time

from ._preprocessing_io import atomic, bind_outputs, bound, digest, identity, vcf_oracle, verify_and_split_plink


def _utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _limits():
    """Read physical memory and every finite ancestor cgroup constraint."""
    from .phewas_resources import _memory_directories, _ancestors, _memory_constraint, _unescape
    import posixpath
    info={line.split(':',1)[0]:int(line.split()[1])*1024
          for line in Path('/proc/meminfo').read_text().splitlines()
          if line.startswith(('MemTotal:','MemAvailable:'))}
    constraints=[]; seen=set()
    for version,leaf,mount in _memory_directories():
        for directory in _ancestors(leaf,mount):
            if (version,str(directory)) in seen:continue
            seen.add((version,str(directory)))
            item=_memory_constraint(version,directory)
            if item:
                event=directory/('memory.events' if version==2 else 'memory.failcnt')
                item.update(events=event.read_text().strip() if event.is_file() else None)
                constraints.append(item)
    available=min([info['MemAvailable']]+[max(0,x['limit_bytes']-x['current_bytes']) for x in constraints])
    # Reuse the established host policy for reclaimable inactive file pages.
    # Keep actual usage/headroom separate; no cache is cleared or counted as
    # already released, and no estimate is credited against task-owned PSS.
    admission_available=min([info['MemAvailable']]+[max(0,x['limit_bytes']-x['effective_current_bytes']) for x in constraints])
    cpu_count=len(os.sched_getaffinity(0)); quotas=[]
    memberships=[]
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        _,controllers,relative=line.split(':',2)
        if not controllers:memberships.append((2,relative))
        elif 'cpu' in controllers.split(','):memberships.append((1,relative))
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        left,sep,right=line.partition(' - ')
        a,b=left.split(),right.split()
        if not sep or len(a)<6 or len(b)<3:continue
        version=2 if b[0]=='cgroup2' else 1 if b[0]=='cgroup' and 'cpu' in ','.join((b[1],b[2],a[5])).split(',') else None
        if version is None:continue
        mount,root=Path(_unescape(a[4])),posixpath.normpath(_unescape(a[3]))
        for kind,group in memberships:
            if kind!=version:continue
            relative=group[len(root):].lstrip('/') if root!='/' and (group==root or group.startswith(root+'/')) else group.lstrip('/')
            leaf=mount/relative
            if not leaf.exists():leaf=mount
            for directory in _ancestors(leaf,mount):
                if version==2 and (directory/'cpu.max').is_file():
                    quota,period=(directory/'cpu.max').read_text().split()
                    if quota=='max':continue
                    quota,period=int(quota),int(period)
                elif version==1 and (directory/'cpu.cfs_quota_us').is_file():
                    quota=int((directory/'cpu.cfs_quota_us').read_text());period=int((directory/'cpu.cfs_period_us').read_text())
                    if quota<0:continue
                else:continue
                if quota<=0 or period<=0:raise RuntimeError('Invalid finite CPU quota')
                quotas.append(quota/period);cpu_count=min(cpu_count,max(1,math.floor(quota/period)))
    return dict(available_bytes=available,admission_available_bytes=admission_available,
                reclaimable_file_cache_is_an_estimate=True,physical_available_bytes=info['MemAvailable'],
                finite_cgroups=constraints,cpu_quota_count=cpu_count,finite_cpu_quotas=quotas)


def _descendants(root):
    from .phewas_resources import _verified_children
    result, pending = set(), [root]
    while pending:
        pid = pending.pop()
        if pid in result:
            continue
        result.add(pid)
        pending.extend(_verified_children(pid,strict=True))
    return result


def _pss_sample(pids, *, diagnostics):
    from .phewas_resources import _process_memory_counters
    # A single sample has a bounded settling window. Old kernels may stream
    # inconsistent smaps during exec/mmap; no partial endpoint contributes to
    # the sample, and a persistent unknown still stops the stage.
    # One dict can be reused across stages/samples; only cumulative counters survive.
    for key in ('current_endpoint','last_incomplete_endpoint','sample_error_type',
                'sample_error_errno','retry_deadline_seconds','failed_sample_elapsed_seconds'):
        diagnostics.pop(key,None)
    diagnostics.update(sample_coverage_complete=False,sample_elapsed_seconds=None,
        sample_verified_endpoints=0,sample_endpoint_failures=[],sample_no_attached_mm_endpoints=[],
        sample_no_attached_mm_count=0,sample_physical_teardown_memory_status='not_assessed',
        sample_coverage_scope='pending_current_sample')
    began=time.monotonic();deadline=began+2.0
    result=0; verified=0
    for pid in sorted(pids):
        identity_ticks=None;attempt=0
        while True:
            attempt+=1
            diagnostics['current_endpoint']=dict(pid=pid,attempt=attempt,phase='before_stat')
            try:
                before=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
            except (FileNotFoundError,ProcessLookupError) as error:
                diagnostics['current_endpoint'].update(endpoint_status='confirmed_absent',errno=error.errno)
                diagnostics['excluded_exited_endpoints']=diagnostics.get('excluded_exited_endpoints',0)+1
                break
            if before[0] in ('Z','X'):
                diagnostics['current_endpoint'].update(endpoint_status='confirmed_exited',state_before=before[0])
                diagnostics['excluded_exited_endpoints']=diagnostics.get('excluded_exited_endpoints',0)+1
                break
            if identity_ticks is None:identity_ticks=before[19]
            if before[19]!=identity_ticks:
                raise RuntimeError('Process identity changed during task PSS measurement')
            diagnostics['current_endpoint'].update(start_ticks=identity_ticks,state_before=before[0],phase='memory_counters')
            read_started=time.monotonic()
            measured=_process_memory_counters(pid,include_pss=True)
            read_seconds=time.monotonic()-read_started
            diagnostics['current_endpoint'].update(phase='after_stat',counter_read_seconds=read_seconds)
            try:
                after=Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()
            except (FileNotFoundError,ProcessLookupError) as error:
                diagnostics['current_endpoint'].update(endpoint_status='confirmed_absent',errno=error.errno)
                diagnostics['excluded_exited_endpoints']=diagnostics.get('excluded_exited_endpoints',0)+1
                break
            diagnostics['current_endpoint'].update(state_after=after[0],phase='validate_counters')
            if after[0] in ('Z','X'):
                diagnostics['current_endpoint'].update(endpoint_status='confirmed_exited')
                diagnostics['excluded_exited_endpoints']=diagnostics.get('excluded_exited_endpoints',0)+1
                break
            if after[19]!=identity_ticks:
                raise RuntimeError('Process identity changed during task PSS measurement')
            no_mm=measured.get('exiting_no_attached_mm')
            if (type(no_mm) is dict and no_mm.get('classification')=='verified_exiting_no_attached_mm'
                    and no_mm.get('pid')==pid and str(no_mm.get('start_ticks'))==identity_ticks
                    and no_mm.get('uid')==os.getuid()):
                diagnostics['current_endpoint'].update(endpoint_status='verified_exiting_no_attached_mm',
                    process_exit_confirmed=False,physical_teardown_memory_status='unknown_not_measured')
                diagnostics['sample_no_attached_mm_count']+=1
                diagnostics['excluded_no_attached_mm_endpoints']=diagnostics.get('excluded_no_attached_mm_endpoints',0)+1
                if len(diagnostics['sample_no_attached_mm_endpoints'])<16:
                    diagnostics['sample_no_attached_mm_endpoints'].append(no_mm)
                history=diagnostics.setdefault('no_attached_mm_endpoints',[])
                if len(history)<16:
                    history.append(no_mm)
                diagnostics['last_no_attached_mm_endpoint']=no_mm
                diagnostics['sample_physical_teardown_memory_status']='unknown_for_no_attached_mm_tasks'
                # No zero is fabricated and no lease/physical budget is released.
                # Sum only actual PSS from the other attached-mm endpoints.
                break
            if measured['pss_coverage_complete'] and measured['pss_bytes'] is not None:
                result+=measured['pss_bytes'];verified+=1
                if attempt>1 and diagnostics is not None:
                    diagnostics['recovered_endpoints']=diagnostics.get('recovered_endpoints',0)+1
                break
            # An exec/map change can make an old kernel's streamed smaps
            # temporarily inconsistent. Discard every partial total, retry
            # the entire endpoint with the same identity, and remain closed
            # on persistent unknowns rather than substituting RSS or zero.
            if diagnostics is not None:
                endpoint=dict(pid=pid,start_ticks=identity_ticks,attempt=attempt,
                    state_before=before[0],state_after=after[0],
                    elapsed_seconds=time.monotonic()-began,
                    read_errors=measured.get('pss_read_errors',[]),
                    pss_source=measured.get('pss_source'),smaps_vma_count=measured.get('smaps_vma_count'),
                    rss_bytes=measured.get('rss_bytes'),pss_bytes=measured.get('pss_bytes'),
                    counter_read_seconds=read_seconds)
                failures=diagnostics.setdefault('endpoint_failures',[])
                if len(failures)<16:
                    failures.append(endpoint)
                sample_failures=diagnostics['sample_endpoint_failures']
                if len(sample_failures)<16:
                    sample_failures.append(endpoint)
                diagnostics['last_incomplete_endpoint']=endpoint
                diagnostics['incomplete_endpoint_count']=diagnostics.get('incomplete_endpoint_count',0)+1
            remaining=deadline-time.monotonic()
            if remaining<=0 or attempt>=64:
                if diagnostics is not None:
                    diagnostics['retry_deadline_seconds']=2.0
                    diagnostics['failed_sample_elapsed_seconds']=time.monotonic()-began
                raise RuntimeError('PSS is unavailable for a live task process; memory budget cannot be verified')
            if diagnostics is not None:
                diagnostics['transient_endpoint_retries']=diagnostics.get('transient_endpoint_retries',0)+1
            time.sleep(min(.01*2**min(attempt-1,5),.2,remaining))
    diagnostics['sample_verified_endpoints']=verified
    diagnostics['sample_elapsed_seconds']=time.monotonic()-began
    diagnostics['sample_coverage_complete']=bool(verified)
    diagnostics['sample_coverage_scope']='attached-mm PSS plus separately verified no-attached-mm exclusions; physical teardown is not measured'
    return result if verified else None


def _pss(pids, *, diagnostics=None):
    """Keep strict sampling failures attributable even across a private wrapper."""
    if diagnostics is None:
        diagnostics={}
    try:
        return _pss_sample(pids,diagnostics=diagnostics)
    except BaseException as error:
        diagnostics['sample_error_type']=type(error).__name__
        # Fixed categories are diagnostic only; no RSS/old sample/zero fallback.
        diagnostics['sample_error_errno']=getattr(error,'errno',None)
        try:
            error.pss_diagnostics=copy.deepcopy(diagnostics)
        except BaseException:
            pass  # Preserve the original failure if metadata attachment fails.
        raise

def _group_members(group):
    """A stage starts its own session; only that session may be cleaned up."""
    result=[]
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields=path.read_text().rsplit(')',1)[1].split()
            if fields[0] not in ('Z','X') and int(fields[3])==group:
                result.append(int(path.parent.name))
        except (OSError,ValueError,IndexError):pass
    return result


def _cleanup_stage(process):
    """Drain the stage's own session, including children of an exited root."""
    deadline=time.monotonic()+5
    while True:
        members=_group_members(process.pid)
        if not members:break
        sig=signal.SIGKILL if time.monotonic()>=deadline else signal.SIGTERM
        for pid in members:
            try:os.kill(pid,sig)
            except ProcessLookupError:pass
        if sig==signal.SIGKILL:
            process.wait(timeout=5)
            until=time.monotonic()+1
            while _group_members(process.pid) and time.monotonic()<until:time.sleep(.05)
            if _group_members(process.pid):
                raise RuntimeError('Stage session did not drain after cleanup')
            return
        time.sleep(.05)
    process.wait(timeout=5)


def _tool_environment(prefix):
    """One exact environment for dependency preflight and scientific execution."""
    prefix=Path(prefix)
    result=dict(os.environ, PATH=str(prefix/'bin')+':/usr/bin:/bin', JAVA_HOME=str(prefix),
                LD_LIBRARY_PATH=str(prefix/'lib'), OMP_NUM_THREADS='1',
                OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', LC_ALL='C')
    for name in ('PYTHONPATH','JAVA_TOOL_OPTIONS','_JAVA_OPTIONS','JDK_JAVA_OPTIONS','CLASSPATH','GATK_LOCAL_JAR','GATK_SPARK_JAR'):
        result.pop(name,None)
    return result


def _asset_input_paths(value):
    """Collect explicit asset paths as data; never walk their source trees."""
    if isinstance(value,(str,os.PathLike)):
        path=Path(value).resolve(strict=True)
        return [path,*_asset_input_paths(json.loads(path.read_text()))]
    paths=[]
    def visit(item):
        if isinstance(item,dict):
            for key,child in item.items():
                if isinstance(key,str) and Path(key).is_absolute():paths.append(Path(key))
                visit(child)
        elif isinstance(item,(list,tuple)):
            for child in item:visit(child)
        elif isinstance(item,(str,os.PathLike)) and Path(item).is_absolute():
            paths.append(Path(item))
    visit(value)
    return paths


def _guard_preprocessing_output(root, protected_paths, generated_builds=()):
    """Refuse input overwrite and aliases before creating any output metadata.

    Only reserved output directories are inspected, without following links or
    reading file contents. The entry cap bounds metadata work on an unrelated
    existing directory. Default run-local adapter builds are generated outputs,
    not fixed source-patch assets, and remain valid for resume.
    """
    root=Path(root).resolve()
    paths={Path(path).resolve() for path in protected_paths}
    file_keys=set()
    for path in paths:
        if path==root or root in path.parents or (path.is_dir() and path in root.parents):
            raise ValueError('output_dir must not contain inputs/tools/source assets or lie inside a protected directory')
        if path.is_file():
            item=identity(path)
            if item['inode']>0:file_keys.add((item['device'],item['inode']))
    if not root.exists():return
    if not root.is_dir():raise ValueError('output_dir must be a directory')
    directories=[root/name for name in ('files','tmp','stages','finalization','runtime_build','bqsr_build','gpu_build','hc_guard_build','markdup_build','bwa_split_build')]
    generated=[Path(path).absolute() for path in generated_builds
               if Path(path).absolute()!=root and root in Path(path).absolute().parents]
    metadata=[root/name for name in ('run.lock','plan.private.json','journal.private.jsonl',
              'complete.private.json','bqsr_training.private.json','bqsr_sourcepatch.private.json','pairhmm.private.jsonl',
              'alignment_shards.private.json','markdup.private.json','extension.private.jsonl',
              'bins.private.jsonl','apply.private.json','sw.private.jsonl','hc_cuda.private.json',
              'qc.private.json','genotype.private.json')]
    checked=0
    def check(path):
        nonlocal checked
        checked+=1
        if checked>100000:raise ValueError('Existing output namespace exceeds the bounded metadata check')
        try:item=path.lstat()
        except FileNotFoundError:return False
        if stat.S_ISLNK(item.st_mode):
            raise ValueError('Output namespace must not contain symlinks: '+str(path))
        if stat.S_ISREG(item.st_mode):
            # Do not scan an entire Conda/source tree just to enumerate possible
            # aliases. A generated output has one private link; refuse any
            # pre-existing multi-link/unverifiable file before a tool can write.
            if (item.st_nlink!=1 or (item.st_dev,item.st_ino) in file_keys):
                raise ValueError('Existing output aliases a protected input/tool or has unverifiable hardlinks: '+str(path))
        elif not stat.S_ISDIR(item.st_mode):
            raise ValueError('Output namespace requires regular files and directories: '+str(path))
        return stat.S_ISDIR(item.st_mode)
    for path in metadata:check(path)
    for directory in generated:
        # Inspect every run-local ancestor before resolving a missing leaf.
        # Otherwise run/alias/missing could traverse an existing directory
        # symlink without lstat(missing) ever seeing that symlink. Keep explicit
        # external build directories outside this output-namespace inspection.
        normalized=Path(os.path.abspath(directory))
        if normalized!=root and root not in normalized.parents:continue
        for ancestor in dict.fromkeys((*reversed(directory.parents),*reversed(normalized.parents))):
            if root in ancestor.parents:check(ancestor)
        if normalized!=root and root in normalized.parents:directories.append(normalized)
    pending=list(dict.fromkeys(directories))
    while pending:
        directory=pending.pop()
        if not check(directory):continue
        with os.scandir(directory) as entries:
            for entry in entries:
                path=Path(entry.path)
                if check(path):pending.append(path)


class _Runner:
    def __init__(self, root, prefix, config, resume):
        self.root, self.prefix, self.config = root, prefix, config
        self.env=_tool_environment(prefix)
        self.cpuset=set(config['cpu_affinity'])
        self.budget=int(config['host_memory_limit_gib']*2**30)
        self.reserve=int(config['host_memory_reserve_gib']*2**30)
        self.events=[]
        plan=root/'plan.private.json'
        if plan.exists():
            previous=json.loads(plan.read_text())
            # The HC planner uses tuples for CPU partitions. Compare the same
            # JSON representation on both sides of the persisted plan.
            if not resume or previous != json.loads(json.dumps(config,allow_nan=False)):
                raise ValueError('Existing output requires resume=True with identical source, tools, inputs and options')
        else:
            if resume:
                raise ValueError('No bound plan exists to resume')
            atomic(plan, config)

    def tool(self,name):
        return str(self.prefix/'bin'/name)

    def gatk(self,name,*args,heap_gib=4,active_cpus=None):
        cpus=active_cpus or len(self.cpuset)
        return [self.tool('gatk'),'--java-options',
                f'-Xmx{heap_gib}g -XX:ActiveProcessorCount={cpus} -XX:ParallelGCThreads=1 -Djava.io.tmpdir={self.root}/tmp',
                name,*map(str,args)]

    def stage(self,name,commands,outputs,future_gib=1):
        """Admit a serial estimate in GiB or a concurrent CPU and memory plan."""
        if isinstance(future_gib,dict):
            from . import _preprocessing_io
            from ._preprocessing_hc_parallel import Api37, parallel_stage
            api=Api37.checked(sys.modules[__name__],_preprocessing_io)
            return parallel_stage(self,api,name,commands,outputs,future_gib)
        directory=self.root/'stages'/name
        receipt=directory/'complete.private.json'
        if not directory.exists():
            for path in outputs:
                path=Path(path)
                if path.parent==self.root and path.name.endswith(('.private.jsonl','.private.json')) and (path.is_symlink() or path.exists()):
                    raise ValueError('Fresh stage requires a new private audit file: '+path.name)
        if receipt.exists():
            saved=json.loads(receipt.read_text())
            if (saved.get('commands') != commands or saved.get('stage') != name
                    or saved.get('status') != 'complete'
                    or saved.get('exit_codes') != [0]*len(commands)):
                raise ValueError('Resume command or successful exit record changed')
            if saved.get('outputs') != bind_outputs(outputs, len(self.cpuset)):
                raise ValueError('Committed output changed')
            self.events.append(saved)
            return saved
        if directory.exists():
            raise RuntimeError('Incomplete stage preserved; use a new output directory: '+name)
        limits=_limits()
        if future_gib*2**30 > self.budget or limits['admission_available_bytes'] < future_gib*2**30+self.reserve:
            raise MemoryError('Stage not admitted within task budget and actual finite ancestor/physical headroom: '+name)
        directory.mkdir(parents=True)
        began=time.monotonic()
        children_before=resource.getrusage(resource.RUSAGE_CHILDREN)
        controller_before=resource.getrusage(resource.RUSAGE_SELF)
        record=dict(stage=name,started_utc=_utc(),commands=commands,admission=limits,
                    future_peak_gib=future_gib,status='running')
        stage_env = self.env
        if name == 'HaplotypeCaller' and self.config.get('pairhmm_backend') == 'cpu':
            # Intel GKL caps PairHMM at omp_get_max_threads(), even with an
            # explicit GATK thread request. Keep this setting local to HC.
            count = len(self.cpuset)
            stage_env = dict(self.env, OMP_NUM_THREADS=str(count),
                             OMP_THREAD_LIMIT=str(count), OMP_DYNAMIC='FALSE')
            record['pairhmm_thread_budget'] = count
        atomic(directory/'started.private.json',record)
        maximum=None; exits=[]; pss_diagnostics={}
        process=None
        def setup():
            os.sched_setaffinity(0,self.cpuset)
            # RLIMIT_AS is unsuitable for JVM/CUDA; task PSS is monitored instead.
            resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        try:
            for number,command in enumerate(commands):
                with (directory/(str(number)+'.log')).open('wb') as stream:
                    process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,
                        env=stage_env,start_new_session=True,preexec_fn=setup,cwd=self.root)
                    while process.poll() is None:
                        used=_pss(_descendants(process.pid)|{os.getpid()},diagnostics=pss_diagnostics)
                        if used is not None:
                            maximum=max(maximum or 0,used)
                            if used>self.budget:
                                raise MemoryError('Task-owned process PSS exceeded configured shared stage budget')
                        time.sleep(.25)
                    exits.append(process.wait())
                    if exits[-1] != 0:
                        raise RuntimeError('Command exited nonzero; see private stage log: '+name)
                    if _group_members(process.pid):
                        raise RuntimeError('Stage root exited before all session children drained')
                    process=None
            command_wall=time.monotonic()-began
            hashing_started=time.monotonic()
            checked=bind_outputs(outputs, len(self.cpuset))
            hashing_wall=time.monotonic()-hashing_started
            if any(x['size']==0 for x in checked):
                raise RuntimeError('Stage produced an empty required output: '+name)
            children_after=resource.getrusage(resource.RUSAGE_CHILDREN)
            controller_after=resource.getrusage(resource.RUSAGE_SELF)
            record.update(status='complete',exit_codes=exits,outputs=checked,
                          wall_seconds=time.monotonic()-began,command_and_resource_observer_seconds=command_wall,
                          artifact_hashing_seconds=hashing_wall,peak_sampled_pss_bytes=maximum,
                          reaped_child_cpu_user_seconds=children_after.ru_utime-children_before.ru_utime,
                          reaped_child_cpu_system_seconds=children_after.ru_stime-children_before.ru_stime,
                          controller_cpu_user_seconds=controller_after.ru_utime-controller_before.ru_utime,
                          controller_cpu_system_seconds=controller_after.ru_stime-controller_before.ru_stime,
                          child_CPU_includes_reaped_descendants_once=True,
                          pss_diagnostics=pss_diagnostics,
                          pss_is_sampled_not_a_cgroup_hard_limit=True,
                          completed_utc=_utc(),resource_snapshot_after=_limits())
            atomic(receipt,record)
            with (self.root/'journal.private.jsonl').open('a') as out:
                out.write(json.dumps(record)+'\n');out.flush();os.fsync(out.fileno())
            self.events.append(record)
            return record
        except BaseException as error:
            if process is not None:
                try:_cleanup_stage(process)
                except BaseException as cleanup_error:
                    record['cleanup_error_type']=type(cleanup_error).__name__
                    record['cleanup_error']=str(cleanup_error)
            record.update(status='failed',error_type=type(error).__name__,error=str(error),
                          exit_codes=exits,wall_seconds=time.monotonic()-began,
                          peak_sampled_pss_bytes=maximum,pss_diagnostics=pss_diagnostics,
                          failed_utc=_utc())
            atomic(directory/'failed.private.json',record)
            raise


def _gpu_evidence(path,uuid,budget):
    from ._preprocessing_gpu.evidence import gpu_evidence
    return gpu_evidence(path,uuid,budget)


def _fastq_gpu_evidence(path,config):
    """Check the cleaner's evidence on both fresh and resumed stages."""
    data=json.loads(path.read_text())
    for key in ('gpu_pairs','kernel_launches','device_workspace_bytes','pairs_input',
                'pairs_written','input_reads','output_reads','threads'):
        if type(data.get(key)) is not int or data[key]<0:
            raise RuntimeError('Missing or invalid CUDA FASTQ counter: '+key)
    if (data.get('backend')!='native_cuda_fastq' or data.get('gpu_uuid')!=config['gpu_uuid']
            or data.get('source_sha256')!=config['source_sha256']['_preprocessing_fastq_cuda.cu']
            or data.get('input_gzip_crc_verified') is not True
            or data['threads']!=config['fastq_cuda_threads']
            or not 0<data['device_workspace_bytes']<=config['fastq_cuda_memory_mib']*2**20
            or not 0<data['kernel_launches']<=data['gpu_pairs']
            or data['gpu_pairs']!=data['pairs_input'] or data['pairs_written']>data['pairs_input']
            or data['input_reads']!=2*data['pairs_input'] or data['output_reads']!=2*data['pairs_written']):
        raise RuntimeError('CUDA FASTQ results do not match the assigned GPU, inputs or budget')
    return data


def single_subj_preprocessing(read1, read2, reference_fasta, known_sites, output_dir, *,
                             sample_id, conda_prefix=None, cpu_threads=None, cpu_affinity=None,
                             fastp_threads=1, fastq_backend='auto',
                             host_memory_limit_gib=None, host_memory_reserve_gib=4,
                             aligner='bwa', aligner_executable=None, index_prefix=None,
                             pairhmm_backend='auto', gpu_uuid=None, gpu_memory_limit_gib=2, gpu_build_dir=None,
                             cuda_toolkit_prefix=None, plink_backend='auto',
                             native_cuda_dir=None, alignment_min_batch=0, known_sites_index=None,
                             hc_cuda_dir=None, hc_cuda_mask=15, hc_replay=False, hc_pipeline=False,
                             alignment_mode='extension', seed_retry=False,
                             intervals=None, qc_mode='shared', bqsr_input='cram',
                             qc_exit_fix=True, runtime_build_dir=None, post_backend='original',
                             bqsr_mode='auto', bqsr_workers=None, bqsr_build_dir=None,
                             bqsr_bam_readers=None, stream_recalibration=False,
                             parallel_markdup=False, sort_memory_gib=None, alignment_shards=1,
                             haplotypecaller_workers=None, haplotypecaller_guard_assets=None,
                             haplotypecaller_guard_build_dir=None,
                             gatk_source_patch_assets=None, fastp_source_patch_assets=None,
                             bwa_source_patch_assets=None,
                             reference_validation_assets=None,
                             resume=False):
    """Process one real paired-end subject with established caller semantics.

    ``known_sites`` is a sequence of exactly three reference-matched indexed VCFs.
    Defaults cover the complete reference for calling and autosomes for PLINK.
    ``intervals`` restricts calling and coverage QC to the selected intervals.
    ``post_backend='cuda'`` combines BAM summaries in one CUDA scan
    and screens reference blocks on the same GPU. GATK retains final calls.
    All paths and command logs remain private.
    A prebuilt native_cuda_dir enables CUDA seed extension, BQSR histograms,
    quality application and assembly Smith-Waterman on that same GPU. This
    requires BWA, parallel BQSR and CUDA PairHMM. alignment_min_batch=0 keeps
    supported extensions on CUDA even at the end of a batch.
    alignment_mode='seed' offloads FM-index seed search and sampled hits,
    leaving extension on the CPU. 'seed_extension' offloads both stages.
    'seed_bulk' schedules the highest-ranked seed per chain on the GPU.
    Further dependent seeds and band retries retain the CPU implementation.
    seed_retry retries complex reads on the GPU before exact CPU fallback.
    bqsr_input='bam' trains directly on the BWA/markdup BAM and projects
    auxiliary tags at quality application. It requires the matching BWA index.
    hc_cuda_dir enables a separately built, version-locked caller overlay.
    hc_cuda_mask selects activity (1), graph (2), paths (4), genotype (8)
    or any sum (15 for all). Requires CUDA PairHMM and reserves 128 MiB
    per selected stage. Small or unsupported inputs use the exact CPU path.
    Whole-reference CUDA mode accepts 2..48 haplotypecaller_workers.
    hc_replay=True requires that multi-worker path and verifies every
    positional sampling draw before the GVCF merge. The default keeps
    sampling-sensitive contigs together.
    With bqsr_input='bam', bqsr_bam_readers selects up to 64 independent
    physical BAM readers with one GPU and a known-sites index.
    stream_recalibration writes the BAI inline, parallel_markdup preserves
    the single-read-group Sambamba 0.7.1 decisions in native C++.
    alignment_shards=2 or 3 splits whole -K batches in 'seed' or 'seed_bulk' mode.
    hc_pipeline uses ordered traversal, calling and writing with a compatible replay build.
    sort_memory_gib is shared across all active sorting threads.
    A supplied GPU UUID selects CUDA PairHMM by default. Both ``fastq_backend``
    and ``plink_backend`` default to the selected PairHMM backend. Supplying
    fastp source assets selects CPU cleaning in auto mode. Set any backend
    to 'cpu' for its original comparison or 'cuda' to require that one GPU.
    CPU cleaning uses ``fastp_threads`` and writes fastp JSON and HTML. CUDA
    cleaning checks gzip integrity during the paired read pass, uses up to
    64 assigned CPUs and 512 MiB of the device budget, and writes its own
    counts to ``files/cuda_fastq.json``. The CUDA input format is four-line
    paired FASTQ, uppercase ACGTN, Phred+33 and 1..4096 bases per read.
    Original tools retain operations outside the selected native paths.
    Optional ``gatk_source_patch_assets`` uses a separately committed original
    GATK 4.2.0.0 source overlay only for BQSR training, with a same-JVM class audit.
    None retains the existing original/parallel adapter selection.
    haplotypecaller_workers=None selects 2..3 original CPU
    HC JVMs only when their summed heaps/nonheap/controller fit one shared
    budget. 1 explicitly preserves the original serial command. On four or
    more CPUs with >=13 GiB, coverage and shared alignment/insert QC run
    concurrently, each on a separate subset of the assigned CPUs.
    """
    started=time.monotonic()
    if haplotypecaller_workers is not None and (type(haplotypecaller_workers) is not int or not 1<=haplotypecaller_workers<=48):
        raise ValueError('haplotypecaller_workers must be None or 1..48 (CPU 1..3)')
    if type(qc_exit_fix) is not bool:
        raise ValueError('qc_exit_fix must be a boolean')
    if bqsr_mode not in ('auto','original','parallel'):
        raise ValueError('bqsr_mode must be auto, original or parallel')
    if bqsr_workers is not None and (type(bqsr_workers) is not int or not 1<=bqsr_workers<=16):
        raise ValueError('bqsr_workers must be None or an integer of 1..16')
    if not isinstance(sample_id,str) or not re.fullmatch(r'[A-Za-z0-9_.-]+',sample_id) or sample_id=='0':
        raise ValueError('sample_id must be a nonzero whitespace-free identifier')
    if not isinstance(known_sites,(list,tuple)) or len(known_sites)!=3:
        raise ValueError('Supply exactly three explicit known-site VCF paths')
    if pairhmm_backend=='auto':
        pairhmm_backend='cuda' if gpu_uuid is not None else 'cpu'
    if fastq_backend=='auto':
        fastq_backend='cpu' if fastp_source_patch_assets is not None else pairhmm_backend
    if fastq_backend not in ('cpu','cuda'):
        raise ValueError('fastq_backend must be auto, cpu or cuda')
    if fastq_backend=='cuda' and fastp_source_patch_assets is not None:
        raise ValueError('fastp_source_patch_assets requires CPU FASTQ cleaning')
    if plink_backend=='auto':
        plink_backend=pairhmm_backend
    if plink_backend not in ('cpu','cuda'):
        raise ValueError("plink_backend must be auto, cpu or cuda")
    if type(alignment_min_batch) is not int or not 0<=alignment_min_batch<=256:
        raise ValueError('alignment_min_batch must be an integer in [0,256]')
    if type(hc_cuda_mask) is not int or not 1<=hc_cuda_mask<=15:
        raise ValueError('hc_cuda_mask must be a bit mask in 1..15')
    if hc_cuda_dir is not None:
        if pairhmm_backend!='cuda':
            raise ValueError('hc_cuda_dir requires CUDA PairHMM and one GPU')
        hc_cuda_dir=Path(hc_cuda_dir).resolve(strict=True)
    elif hc_cuda_mask!=15:
        raise ValueError('hc_cuda_mask requires hc_cuda_dir')
    if alignment_mode not in ('extension','seed','seed_extension','seed_bulk'):
        raise ValueError('alignment_mode must be extension, seed, seed_extension or seed_bulk')
    if type(seed_retry) is not bool or (seed_retry and alignment_mode=='extension'):
        raise ValueError('seed_retry requires CUDA seed search')
    if alignment_mode in ('seed','seed_bulk') and alignment_min_batch:
        raise ValueError('alignment_min_batch is only for extension or seed_extension')
    if alignment_mode!='extension' and native_cuda_dir is None:
        raise ValueError('CUDA seed search requires native_cuda_dir')
    if alignment_min_batch and native_cuda_dir is None:
        raise ValueError('alignment_min_batch requires native_cuda_dir')
    if known_sites_index is not None:
        if native_cuda_dir is None:raise ValueError('known_sites_index requires native_cuda_dir')
        known_sites_index=Path(known_sites_index).resolve(strict=True)
    if native_cuda_dir is not None:
        if (aligner!='bwa' or aligner_executable is not None or bwa_source_patch_assets is not None
                or pairhmm_backend!='cuda' or bqsr_mode=='original' or gatk_source_patch_assets is not None):
            raise ValueError('Native CUDA requires BWA, parallel BQSR and CUDA PairHMM without competing source overlays')
        native_cuda_dir=Path(native_cuda_dir).resolve(strict=True)
    if post_backend not in ('original','cuda'):
        raise ValueError('post_backend must be original or cuda')
    if post_backend=='cuda' and (intervals is not None or qc_mode!='shared'):
        raise ValueError('CUDA postprocessing supports full-reference shared QC only')
    use_cuda='cuda' in (fastq_backend,pairhmm_backend,plink_backend,post_backend)
    if use_cuda and (not isinstance(gpu_uuid,str) or not re.fullmatch(
            r'GPU-[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}',gpu_uuid)):
        raise ValueError('Supply one assigned full GPU UUID for CUDA')
    if use_cuda:
        gpu_uuid='GPU-'+gpu_uuid[4:].lower()
        if (type(gpu_memory_limit_gib) not in (float,int)
                or not 0<gpu_memory_limit_gib<=18):
            raise ValueError('CUDA requires a device workspace budget in (0, 18] GiB')
    hc_reserve=0
    if hc_cuda_dir is not None:
        from ._preprocessing_hc_cuda import build as hc_ext
        hc_reserve=hc_ext.LIMIT*hc_cuda_mask.bit_count()
        if int(gpu_memory_limit_gib*2**30)<hc_reserve+(19*2**20 if native_cuda_dir else 0)+(64<<20):
            raise ValueError('Insufficient GPU budget for HC components and PairHMM')
    if native_cuda_dir is not None and gpu_memory_limit_gib<0.25:
        raise ValueError('CUDA training and alignment require at least 0.25 GiB workspace')
    if fastq_backend=='cuda' and gpu_memory_limit_gib<8/1024:
        raise ValueError('CUDA FASTQ cleaning requires at least 8 MiB of device workspace')
    if aligner not in ('bwa','bwa-mem2') or pairhmm_backend not in ('cpu','cuda') or qc_mode not in ('shared','separate') or bqsr_input not in ('cram','bam') or (bqsr_input=='bam' and native_cuda_dir is None):
        raise ValueError('Unsupported aligner, PairHMM, QC or BQSR mode')
    if bwa_source_patch_assets is not None and aligner!='bwa':
        raise ValueError('BWA source assets require aligner=bwa')
    selected_intervals=[] if intervals is None else list(intervals)
    if intervals is not None and not selected_intervals:
        raise ValueError('Use intervals=None for whole-reference calling or supply at least one interval')
    if any(not isinstance(x,str) or not re.fullmatch(r'[A-Za-z0-9_.-]+:[1-9][0-9]*-[1-9][0-9]*',x) for x in selected_intervals):
        raise ValueError('intervals must contain explicit contig:start-end strings')
    direct=bqsr_input=='bam'
    if type(hc_replay) is not bool or (hc_replay and (intervals is not None or
            pairhmm_backend!='cuda' or (haplotypecaller_workers or 1)<2)):
        raise ValueError('hc_replay requires full-reference CUDA HC with 2..48 JVMs')
    if type(hc_pipeline) is not bool or (hc_pipeline and (not hc_replay or hc_cuda_dir is None or hc_cuda_mask!=15)):
        raise ValueError('hc_pipeline requires ordered HC replay and all four CUDA HC modules')
    if type(alignment_shards) is not int or not 1<=alignment_shards<=3:
        raise ValueError('Use 1, 2 or 3 alignment_shards')
    if alignment_shards>1 and (not direct or alignment_mode not in ('seed','seed_bulk') or not sort_memory_gib or fastq_backend!='cuda'):
        raise ValueError('Split BWA requires seed or seed_bulk mode, CUDA cleaning, direct BAM and sort_memory_gib')
    if type(parallel_markdup) is not bool or (parallel_markdup and not direct):
        raise ValueError('parallel_markdup requires the native direct BAM path')
    if sort_memory_gib is not None and (not direct or type(sort_memory_gib) is not int or not 1<=sort_memory_gib<=256):
        raise ValueError('sort_memory_gib expects the direct BAM path and an integer in 1..256')
    if pairhmm_backend=='cpu' and (haplotypecaller_workers or 1)>3:raise ValueError('CPU HC supports 1..3 JVMs')
    if type(stream_recalibration) is not bool or (stream_recalibration and not direct):
        raise ValueError('stream_recalibration requires native direct BAM input')
    if bqsr_bam_readers is not None:
        if (type(bqsr_bam_readers) is not int or not 1<=bqsr_bam_readers<=64 or not direct
                or known_sites_index is None or bqsr_workers is not None):
            raise ValueError('Use 1..64 bqsr_bam_readers with direct BAM, a known-sites index and no bqsr_workers')
    root=Path(output_dir).resolve()
    prefix=Path(conda_prefix or os.environ.get('CONDA_PREFIX','')).resolve()
    reference=Path(reference_fasta).resolve(strict=True)
    idx=Path(index_prefix).resolve() if index_prefix else reference
    toolkit=Path(cuda_toolkit_prefix).resolve(strict=True) if cuda_toolkit_prefix else prefix
    protected=[toolkit,Path(read1),Path(read2),reference,Path(str(reference)+'.fai'),reference.with_suffix('.dict'),
               *map(Path,known_sites),*[Path(str(path)+'.tbi') for path in known_sites],
               prefix,Path(__file__).parent,
               *[prefix/'bin'/name for name in ('fastp','bwa','samtools','sambamba','gatk','bcftools','plink2','java','javac','jar','python','gzip')],
               *[Path(str(idx)+suffix) for suffix in
                 (('.amb','.ann','.bwt','.pac','.sa') if aligner=='bwa' else ('.0123','.amb','.ann','.bwt.2bit.64','.pac'))],
               Path(str(reference)+'.alt'),Path(str(idx)+'.alt')]
    protected += list((prefix/'share').glob('*/gatk-package-4.2.0.0-local.jar'))
    if native_cuda_dir is not None:protected.append(native_cuda_dir)
    if hc_cuda_dir is not None:protected.append(hc_cuda_dir)
    if known_sites_index is not None:protected.append(known_sites_index)
    if aligner_executable is not None:
        executable=Path(aligner_executable).resolve(strict=True)
        protected.append(executable)
        if aligner=='bwa-mem2':
            protected += [path for path in executable.parent.glob(executable.name+'.*')
                          if path.is_file() and os.access(path,os.X_OK)]
    for assets in (gatk_source_patch_assets,fastp_source_patch_assets,bwa_source_patch_assets,reference_validation_assets,haplotypecaller_guard_assets):
        if assets is not None:protected += _asset_input_paths(assets)
    _guard_preprocessing_output(root,protected,
        [path for path in (runtime_build_dir,bqsr_build_dir,gpu_build_dir,haplotypecaller_guard_build_dir) if path is not None])
    root.mkdir(parents=True,exist_ok=True,mode=0o700)
    if root.stat().st_uid!=os.getuid() or root.stat().st_mode & 0o077:
        raise ValueError('output_dir must be owned by the current user and private (mode 0700)')
    saved_affinity=set(os.sched_getaffinity(0))
    lock=(root/'run.lock').open('a')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close();raise RuntimeError('Another controller owns this output directory') from None
    try:
        prefix=Path(conda_prefix or os.environ.get('CONDA_PREFIX','')).resolve()
        tools=('bwa','samtools','sambamba','gatk','bcftools','plink2','java')
        if bwa_source_patch_assets is not None:tools=tuple(name for name in tools if name!='bwa')
        if fastq_backend=='cpu':
            tools=(*tools,'gzip')
            if fastp_source_patch_assets is None:tools=('fastp',*tools)
        if cpu_threads is not None and (type(cpu_threads) is not int or cpu_threads<2):
            raise ValueError('cpu_threads must be an integer of at least two')
        if any(not (prefix/'bin'/name).is_file() for name in tools):
            raise ValueError('Use the documented preprocessing Conda environment')
        allowed=sorted(os.sched_getaffinity(0))
        cpus=allowed if cpu_affinity is None else list(cpu_affinity)
        if len(set(cpus))!=len(cpus):raise ValueError('CPU affinity must contain distinct IDs')
        limits=_limits()
        threads=min(len(cpus),limits['cpu_quota_count'],cpu_threads or limits['cpu_quota_count'])
        if type(threads) is not int or threads<2 or not cpus or any(type(x) is not int or x not in allowed for x in cpus):
            raise ValueError('At least two actually available CPU cores are required')
        cpus=sorted(set(cpus))[:threads]
        selected_bqsr_mode=('parallel' if threads>=4 else 'original') if bqsr_mode=='auto' else bqsr_mode
        if native_cuda_dir is not None and (not 4<=threads<=256 or selected_bqsr_mode!='parallel'):
            raise ValueError('Native CUDA training requires parallel BQSR and 4 to 256 CPUs')
        training_workers=(bqsr_workers or min(16,max(1,threads-2))) if selected_bqsr_mode=='parallel' else None
        if bqsr_workers is not None and selected_bqsr_mode!='parallel':
            raise ValueError('bqsr_workers requires the parallel BQSR mode')
        if training_workers is not None and training_workers>max(1,threads-2):
            raise ValueError('BQSR workers must leave the producer and writer within the CPU budget')
        if bqsr_bam_readers is not None and bqsr_bam_readers>threads:
            raise ValueError('Parallel BAM readers exceed the CPU limit')
        if stream_recalibration and threads<8:raise ValueError('Streamed recalibration needs at least 8 CPUs')
        cleaning_threads=None
        if fastq_backend=='cpu':
            cleaning_threads=min(6,threads) if fastp_threads is None else fastp_threads
            if type(cleaning_threads) is not int or not 1<=cleaning_threads<=min(16,threads):
                raise ValueError('fastp_threads must be 1..min(16, CPU budget); None explicitly enables parallel cleaning')
        os.sched_setaffinity(0,set(cpus))
        budget=host_memory_limit_gib
        if budget is None:
            plan=root/'plan.private.json'
            # Reuse the committed auto ceiling. Every new launch still needs
            # live headroom; free RAM fluctuates between invocations.
            if resume and plan.is_file():
                budget=json.loads(plan.read_text())['host_memory_limit_gib']
            else:
                budget=min(64,limits['admission_available_bytes']/2**30-host_memory_reserve_gib)
        if not all(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) and x>0 for x in (budget,host_memory_reserve_gib,gpu_memory_limit_gib)) or budget<12:
            raise ValueError('Host budget must be at least 12 GiB; all budgets/reserves must be finite positive numbers')
        reads=[str(Path(x).resolve(strict=True)) for x in (read1,read2)]
        if reads[0]==reads[1]:raise ValueError('R1 and R2 must be different files')
        reference=Path(reference_fasta).resolve(strict=True)
        if reference.name.endswith(('.gz','.bgz')):
            raise ValueError('This entry requires an uncompressed reference FASTA with matching indices')
        sites=[Path(x).resolve(strict=True) for x in known_sites]
        if len(set(sites))!=3:raise ValueError('Supply three different known-site VCF files')
        reference_index=[Path(str(reference)+'.fai'),reference.with_suffix('.dict')]
        if selected_intervals:
            lengths={}
            for row in reference_index[0].read_text().splitlines():
                sn,ln,*_=row.split('\t')
                lengths[sn]=int(ln)
            for region in selected_intervals:
                contig, span = region.split(':')
                left, right = map(int,span.split('-'))
                if not 1 <= left <= right <= lengths.get(contig,0):
                    raise ValueError('Calling interval outside the reference dictionary')
        bwa_assets=None;bwa_asset_record=None
        if bwa_source_patch_assets is not None:
            from .build_preprocessing_bwa import validate_bwa_assets
            if isinstance(bwa_source_patch_assets,(str,os.PathLike)):
                bwa_asset_record=bound(bwa_source_patch_assets)
                bwa_source_patch_assets=json.loads(Path(bwa_source_patch_assets).read_text())
            bwa_assets=validate_bwa_assets(bwa_source_patch_assets,runtime_env=_tool_environment(prefix))
            if Path(bwa_assets['condaPrefix']).resolve()!=prefix:
                raise ValueError('BWA assets must use the same Conda prefix')
            built_aligner=Path(bwa_assets['executable']['path']).resolve(strict=True)
            if aligner_executable is not None and Path(aligner_executable).resolve(strict=True)!=built_aligner:
                raise ValueError('aligner_executable differs from the bound BWA source assets')
            aligner_executable=str(built_aligner)
        align=Path(aligner_executable).resolve(strict=True) if aligner_executable else prefix/'bin'/aligner
        idx=Path(index_prefix).resolve() if index_prefix else reference
        indices=[Path(str(idx)+s) for s in (('.amb','.ann','.bwt','.pac','.sa') if aligner=='bwa' else ('.0123','.amb','.ann','.bwt.2bit.64','.pac'))]
        inputs={str(p):identity(p) for p in [*map(Path,reads),reference,*reference_index,*sites,*[Path(str(x)+'.tbi') for x in sites],*indices]}
        ref_alt,idx_alt=Path(str(reference)+'.alt'),Path(str(idx)+'.alt')
        if ref_alt.exists()!=idx_alt.exists() or (ref_alt.exists() and digest(ref_alt)!=digest(idx_alt)):
            raise ValueError('ALT sidecar presence/content must match the reference and selected aligner index')
        for sidecar in {ref_alt,idx_alt}:
            if sidecar.exists():inputs[str(sidecar)]=identity(sidecar)
        binaries={name:bound(prefix/'bin'/name) for name in tools}
        binaries['aligner']=bound(align)
        if aligner=='bwa-mem2':
            for binary in sorted(align.parent.glob(align.name+'.*')):
                if binary.is_file() and os.access(binary,os.X_OK):binaries[binary.name]=bound(binary)
        jars=list((prefix/'share').glob('*/gatk-package-4.2.0.0-local.jar'))
        if len(jars)!=1:raise ValueError('The tested GATK 4.2.0.0 local jar is required')
        binaries['gatk_jar']=bound(jars[0])
        source_files=[Path(__file__),Path(__file__).with_name('_preprocessing_io.py'),Path(__file__).with_name('phewas_resources.py'),Path(__file__).with_name('_preprocessing_hc_parallel.py')]
        if fastq_backend=='cuda':
            from ._preprocessing_fastq_cuda import _executable
            fastq_script=Path(__file__).with_name('_preprocessing_fastq_cuda.py')
            source_files.extend((fastq_script,fastq_script.with_suffix('.cu')))
            binaries['fastq_python']=bound(sys.executable)
            binaries['fastq_nvcc']=bound(toolkit/'bin/nvcc')
            # Bind the same cached executable used by the standalone stage.
            # Compilation occurs before the plan commit and reads no samples.
            build_env=_tool_environment(prefix)
            build_env['CUDA_VISIBLE_DEVICES']=gpu_uuid
            build_env['PATH']=f"{toolkit}/bin:{toolkit}/nvvm/bin:"+build_env['PATH']
            build_env['LD_LIBRARY_PATH']=f"{toolkit}/lib:{toolkit}/lib64:"+build_env['LD_LIBRARY_PATH']
            cleaner,codec=_executable(toolkit,build_env)
            binaries['fastq_cleaner']=bound(cleaner)
            for library in ('libz.so','libcudart.so','libdeflate.so'):
                if library=='libdeflate.so' and codec!='libdeflate':continue
                for folder in (toolkit/'lib',toolkit/'lib64',prefix/'lib'):
                    if (folder/library).is_file():
                        binaries['fastq_'+library]=bound(folder/library)
                        break
        if plink_backend=='cuda':
            source_files.append(Path(__file__).with_name('_preprocessing_vcf_cuda.py'))
        if bwa_assets is not None:
            binaries['bwa']=bound(align)
            binaries['bwa_build_receipt']=bound(bwa_assets['buildReceipt'])
            if bwa_asset_record is not None:binaries['bwa_asset_record']=bwa_asset_record
            bwa_package=Path(__file__).with_name('_preprocessing_bwa')
            bwa_manifest=bwa_package/'source_manifest.json'
            source_files += [Path(__file__).with_name('build_preprocessing_bwa.py'),
                Path(__file__).with_name('build_preprocessing_fastp.py'),bwa_manifest,
                *[bwa_package/name for name in json.loads(bwa_manifest.read_text())['packaged_files']]]
        fastp_assets=None
        if fastp_source_patch_assets is not None:
            from .build_preprocessing_fastp import validate_fastp_assets
            if isinstance(fastp_source_patch_assets,(str,os.PathLike)):
                binaries['fastp_asset_record']=bound(fastp_source_patch_assets)
                fastp_source_patch_assets=json.loads(Path(fastp_source_patch_assets).read_text())
            fastp_assets=validate_fastp_assets(fastp_source_patch_assets,runtime_env=_tool_environment(prefix))
            if Path(fastp_assets['condaPrefix']).resolve()!=prefix:
                raise ValueError('Fastp assets must use the same Conda prefix')
            binaries['fastp']=bound(fastp_assets['executable']['path'])
            binaries['fastp_build_receipt']=bound(fastp_assets['buildReceipt'])
            fastp_package=Path(__file__).with_name('_preprocessing_fastp')
            fastp_manifest=fastp_package/'source_manifest.json'
            source_files += [Path(__file__).with_name('build_preprocessing_fastp.py'),fastp_manifest,
                *[fastp_package/name for name in json.loads(fastp_manifest.read_text())['packaged_files']]]
        reference_assets=None
        if reference_validation_assets is not None:
            from .preprocessing_reference import verify_preprocessing_reference
            if isinstance(reference_validation_assets,(str,os.PathLike)):
                binaries['reference_asset_record']=bound(reference_validation_assets)
            reference_assets=verify_preprocessing_reference(reference_validation_assets,
                reference_fasta=reference,conda_prefix=prefix)
            binaries['reference_validation_receipt']=reference_assets['receipt']
            binaries['reference_computed_dictionary']=reference_assets['computed_dictionary']
            binaries['reference_copy_python']=bound(sys.executable)
            source_files += [Path(__file__).with_name('preprocessing_reference.py')]
        source_patch_assets=None
        source_patch_audit=root/'bqsr_sourcepatch.private.json'
        if gatk_source_patch_assets is not None:
            from .build_preprocessing_gatk_sourcepatch import verify_gatk_source_patch_assets
            source_patch_assets=verify_gatk_source_patch_assets(gatk_source_patch_assets,
                conda_prefix=prefix,gatk_jar=jars[0])
            patch_helper=Path(__file__).with_name('build_preprocessing_gatk_sourcepatch.py')
            patch_package=Path(__file__).with_name('_preprocessing_gatk_sourcepatch')
            patch_manifest=patch_package/'source_manifest.json'
            patch_sources=json.loads(patch_manifest.read_text())
            source_files += [patch_helper,patch_manifest,*[patch_package/path for path in patch_sources['files']]]
            binaries['gatk_source_patch_receipt']=bound(source_patch_assets['buildReceipt'])
            binaries['gatk_source_patch_asset_record']=bound(source_patch_assets['assetsFile'])
            for key in source_patch_assets['sha256']:
                binaries['gatk_source_patch_'+key]=bound(source_patch_assets[key])
        bqsr_assets=None
        if selected_bqsr_mode=='parallel':
            from .build_preprocessing_bqsr import build_preprocessing_bqsr, bqsr_training_argv
            bqsr_helper=Path(__file__).with_name('build_preprocessing_bqsr.py')
            bqsr_package=Path(__file__).with_name('_preprocessing_bqsr')
            bqsr_manifest=bqsr_package/'source_manifest.json'
            build=Path(bqsr_build_dir).resolve() if bqsr_build_dir else root/'bqsr_build'
            asset_file=build/'assets.private.json'
            if resume and not asset_file.is_file():
                raise ValueError('Resume requires the original committed BQSR build')
            bqsr_assets=json.loads(asset_file.read_text()) if asset_file.is_file() else build_preprocessing_bqsr(
                str(prefix),str(build),cpu_affinity=cpus[:1],
                host_memory_limit_gib=4,host_memory_reserve_gib=host_memory_reserve_gib)
            if (bqsr_assets.get('condaPrefix')!=str(prefix)
                    or Path(bqsr_assets.get('java','')).resolve()!=(prefix/'bin'/'java').resolve()
                    or Path(bqsr_assets.get('gatkJar','')).resolve()!=jars[0].resolve()):
                raise ValueError('BQSR assets must use the same Conda prefix')
            # The command builder verifies the committed receipt, packaged
            # sources, executable, jars and exact classpath before any input.
            bqsr_training_argv(bqsr_assets,input_cram=root/'files'/'marked.cram',reference_fasta=reference,
                known_sites=sites,recalibration_table=root/'files'/'recal.table',
                canonical_bam=root/'files'/'canonical_bqsr.bam',audit_json=root/'bqsr_training.private.json',
                temporary_directory=root/'tmp',cpu_threads=threads,heap_gib=4,
                training_workers=training_workers,queue_capacity=min(32,256//training_workers),
                gatk_source_patch_assets=source_patch_assets,
                source_patch_audit_json=source_patch_audit if source_patch_assets is not None else None)
            binaries['bqsr_build_receipt']=bound(bqsr_assets['buildReceipt'])
            binaries['bqsr_asset_record']=bound(asset_file)
            for key in bqsr_assets['sha256']:
                binaries['bqsr_'+key]=bound(bqsr_assets[key])
            manifest=json.loads(bqsr_manifest.read_text())
            source_files += [bqsr_helper,bqsr_manifest,*[bqsr_package/path for path in manifest['files']]]
        from . import _preprocessing_io as hc_io
        from ._preprocessing_hc_parallel import (Api37, Scope, Unsupported, budget_plan,
            run_haplotypecaller, select_workers)
        stage_api=Api37.checked(sys.modules[__name__],hc_io)
        qc_budget=budget_plan(cpus,budget,4,2) if qc_mode=='shared' and threads>=4 and budget>=13 else None
        post_budget=None
        if post_backend=='cuda':
            from . import _preprocessing_post as post
            post_budget=post.plan(cpus,budget,gpu_memory_limit_gib,reference)
            post.bind(prefix,toolkit,source_files,binaries,bound)
            qc_budget=None
        # The two QC programs and genotyping use different files and independent CPUs.
        if post_budget is None and pairhmm_backend=='cuda' and qc_mode=='shared' and threads>=6 and budget>=25:
            qc_budget=budget_plan(cpus,budget,4,3,nonheap_gib=4)
        hc_heap=min(8,max(4,int(budget/3)))
        hc_capacity=None;hc_fallback_reason=None;hc_guard_assets=None
        from ._preprocessing_hc_multi import plan as plan_cuda_hc, run_multi
        source_files.append(Path(__file__).with_name('_preprocessing_hc_multi.py'))
        if pairhmm_backend=='cuda' and intervals is None and (haplotypecaller_workers or 1)>1:
            hc_capacity=plan_cuda_hc(cpus,budget,int(gpu_memory_limit_gib*2**30),haplotypecaller_workers,
                                    sw=native_cuda_dir is not None,hc_mask=hc_cuda_mask if hc_cuda_dir else 0,
                                    replay=hc_replay,pipeline=hc_pipeline)
        elif pairhmm_backend!='cpu' or intervals is not None:
            hc_fallback_reason='unsupported HC scope: retain original interval/CUDA command'
        else:
            try:
                hc_capacity,hc_selection_reason=select_workers(cpus,budget,hc_heap,haplotypecaller_workers)
                if hc_capacity is None:hc_fallback_reason=hc_selection_reason
            except Unsupported as unsupported:hc_fallback_reason=str(unsupported)
        if hc_capacity is not None:
            missing=[name for name in ('bgzip','tabix','javac','jar') if not (prefix/'bin'/name).is_file() or not os.access(prefix/'bin'/name,os.X_OK)]
            if missing:
                if hc_replay:raise ValueError('Missing mandatory replay tools: '+','.join(missing))
                hc_fallback_reason='optional original HC parallel build/index tools unavailable: '+','.join(missing)
                hc_capacity=None
        if hc_capacity is not None:
            from .build_preprocessing_hc_guard import build_preprocessing_hc_guard,verify_hc_guard_assets
            hc_helper=Path(__file__).with_name('build_preprocessing_hc_guard.py')
            hc_package=Path(__file__).with_name('_preprocessing_hc_guard')
            hc_manifest=hc_package/'source_manifest.json'
            if haplotypecaller_guard_assets is None:
                build=Path(haplotypecaller_guard_build_dir).resolve() if haplotypecaller_guard_build_dir else root/'hc_guard_build'
                asset_file=build/'assets.private.json'
                if resume and not asset_file.is_file():raise ValueError('Resume requires the original committed HC guard build')
                hc_guard_assets=verify_hc_guard_assets(asset_file,conda_prefix=prefix,gatk_jar=jars[0]) if asset_file.is_file() else build_preprocessing_hc_guard(
                    str(prefix),str(build),cpu_affinity=cpus[:1],host_memory_limit_gib=4,host_memory_reserve_gib=host_memory_reserve_gib)
            else:
                asset_file=Path(haplotypecaller_guard_assets).resolve(strict=True) if isinstance(haplotypecaller_guard_assets,(str,os.PathLike)) else None
                hc_guard_assets=verify_hc_guard_assets(haplotypecaller_guard_assets,conda_prefix=prefix,gatk_jar=jars[0])
            hc_guard_assets=verify_hc_guard_assets(hc_guard_assets,conda_prefix=prefix,gatk_jar=jars[0])
            if asset_file is not None:binaries['hc_guard_asset_record']=bound(asset_file)
            binaries['hc_guard_build_receipt']=bound(hc_guard_assets['buildReceipt'])
            for key in hc_guard_assets['sha256']:binaries['hc_guard_'+key]=bound(hc_guard_assets[key])
            for name in ('bgzip','tabix'):binaries[name]=bound(prefix/'bin'/name)
            hc_sources=json.loads(hc_manifest.read_text())
            source_files += [hc_helper,hc_manifest,*[hc_package/path for path in hc_sources['files']]]
            source_files.append(Path(__file__).with_name('_preprocessing_hc_merge.py'))
            if hc_replay:
                source_files.extend([hc_package/'replay.py',
                                     Path(__file__).with_name('_preprocessing_hc_merge.c'),
                                     Path(__file__).with_name('_preprocessing_hc_stream.py'),
                                     Path(__file__).with_name('_preprocessing_hc_index.py'),
                                     Path(__file__).with_name('_preprocessing_hc_index.c')])
                binaries['hc_replay_python']=bound(sys.executable)
                binaries['hc_index_library']=bound(prefix/'lib/libhts.so')
        qc_assets=None
        if qc_exit_fix and post_budget is None:
            from ._preprocessing_runtime import build_preprocessing_runtime, qc_argv
            runtime_helper=Path(__file__).with_name('_preprocessing_runtime.py')
            runtime_source=Path(__file__).with_name('_preprocessing_runtime_assets')/'QcMain.java'
            build=Path(runtime_build_dir).resolve() if runtime_build_dir else root/'runtime_build'
            asset_file=build/'assets.private.json'
            if resume and not asset_file.is_file():
                raise ValueError('Resume requires the original committed QC runtime build')
            qc_assets=json.loads(asset_file.read_text()) if asset_file.is_file() else build_preprocessing_runtime(
                str(prefix),str(build),cpu_affinity=cpus[:1],
                host_memory_limit_gib=4,host_memory_reserve_gib=host_memory_reserve_gib)
            if (qc_assets.get('condaPrefix')!=str(prefix)
                    or qc_assets.get('source_sha256')!=digest(runtime_source)
                    or qc_assets.get('builder_sha256')!=digest(runtime_helper)
                    or Path(qc_assets.get('java','')).resolve()!=(prefix/'bin'/'java').resolve()
                    or Path(qc_assets.get('gatkJar','')).resolve()!=jars[0].resolve()):
                raise ValueError('QC runtime build is bound to different Conda or packaged sources')
            # Check committed-build integrity before admitting any scientific stage.
            qc_argv(qc_assets,'CollectMultipleMetrics','--help')
            binaries['qc_build_receipt']=bound(qc_assets['build_receipt'])
            binaries['qc_asset_record']=bound(asset_file)
            for key,expected in qc_assets['sha256'].items():
                if digest(qc_assets[key])!=expected:
                    raise ValueError('QC runtime build artifact SHA changed')
                binaries['qc_'+key]=bound(qc_assets[key])
            source_files += [runtime_helper,runtime_source]
        gpu_assets=None
        if pairhmm_backend=='cuda':
            if not gpu_uuid or not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}',gpu_uuid) or gpu_memory_limit_gib>18:
                raise ValueError('CUDA requires one explicit authorized GPU UUID and at most 18 GiB of owned buffers')
            from .build_preprocessing_gpu import build_preprocessing_gpu
            build=Path(gpu_build_dir).resolve() if gpu_build_dir else root/'gpu_build'
            asset_file=build/'assets.private.json'
            if resume and not asset_file.is_file():raise ValueError('Resume requires the original bound GPU build')
            gpu_assets=json.loads(asset_file.read_text()) if asset_file.exists() else build_preprocessing_gpu(str(prefix),str(build),cpu_affinity=cpus[:4],gpu_selftest_uuid=gpu_uuid,cuda_toolkit_prefix=toolkit)
            build_receipt=build/'build_receipt.private.json'
            if not build_receipt.is_file():raise ValueError('GPU assets have no completed build receipt')
            built=json.loads(build_receipt.read_text())
            manifest=Path(__file__).with_name('_preprocessing_gpu')/'source_manifest.json'
            if (gpu_assets.get('status')!='compiled_components_passed_not_WGS'
                    or built.get('status')!=gpu_assets.get('status') or built.get('artifacts')!=gpu_assets
                    or gpu_assets.get('source_manifest_sha256')!=digest(manifest)):
                raise ValueError('GPU build is incomplete or bound to different packaged sources')
            if gpu_assets.get('cudaToolkitPrefix',gpu_assets['condaPrefix'])!=str(toolkit):
                raise ValueError('GPU build belongs to another CUDA toolchain')
            binaries['gpu_build_receipt']=bound(build_receipt)
            binaries['gpu_asset_record']=bound(asset_file)
            if gpu_assets['condaPrefix']!=str(prefix):raise ValueError('GPU assets must use the same Conda prefix')
            for key,expected in gpu_assets['sha256'].items():
                if digest(gpu_assets[key])!=expected:raise ValueError('GPU build artifact SHA changed')
                binaries['gpu_'+key]=bound(gpu_assets[key])
            source_files += [Path(__file__).with_name('build_preprocessing_gpu.py'),Path(__file__).with_name('_preprocessing_gpu')/'source_manifest.json',Path(__file__).with_name('_preprocessing_gpu')/'evidence.py']
        native=None
        native_work={}
        hc_assets=None
        if hc_cuda_dir is not None:
            hc_assets=hc_ext.verify(hc_cuda_dir,prefix,toolkit,jars[0])
            if hc_pipeline and not hc_assets.get('ordered_pipeline'):
                raise ValueError('Rebuild the HC overlay with --ordered-pipeline before using hc_pipeline')
            source_files.extend(hc_ext.source_files())
            binaries['hc_cuda_manifest']=bound(hc_cuda_dir/'assets.json')
            for i,relative in enumerate(sorted(hc_assets['sha256'])):
                path=hc_cuda_dir/relative
                info=bound(path)
                if info['sha256']!=hc_assets['sha256'][relative]:
                    raise RuntimeError('HC component changed during validation')
                binaries['hc_cuda_artifact_'+str(i)]=info
        if native_cuda_dir is not None:
            from .build_preprocessing_native import Native
            native=Native(native_cuda_dir,prefix,toolkit,jars[0],_tool_environment(prefix),gpu_uuid,
                          int(gpu_memory_limit_gib*2**30),bqsr_bam_readers or training_workers,alignment_min_batch,
                          alignment_mode,seed_retry,Path(str(idx)+'.amb') if direct else None)
            binaries.update(native.binaries)
            binaries['aligner']=bound(native.align)
            source_files.extend(native.sources)
            if known_sites_index is not None:
                from . import _preprocessing_known_intervals as known_index
                checked=known_index.validate(known_sites_index,sites)
                source_files.append(Path(known_index.__file__))
                binaries['known_intervals']=bound(checked[0])
                for path in checked[1:]:inputs[str(path)]=identity(path)
        if alignment_shards>1:
            from . import _preprocessing_multi_bwa as mb
            shard_plan=mb.plan(alignment_shards,threads,sort_memory_gib,int(gpu_memory_limit_gib*2**30))
            align_overhead=18*alignment_shards+8
            if sort_memory_gib+align_overhead>budget:raise ValueError('Insufficient host memory for BWA jobs and sort')
            splitter=mb.build_splitter(prefix,root/'bwa_split_build')
            source_files.append(Path(mb.__file__))
            merger=mb.build_splitter(prefix,root/'bwa_split_build',merge=True)
            binaries['bwa_splitter']=bound(splitter)
            binaries['bwa_merger']=bound(merger)
            binaries['bwa_deflate']=bound(prefix/'lib/libdeflate.so')
        if parallel_markdup:
            from . import _preprocessing_parallel_sort as md
            md_path=Path(md.__file__)
            source_files.extend([md_path,md_path.with_suffix('.cpp')])
            md_build=root/'markdup_build'
            md_binary=md.build_markdup(prefix,md_build)
            binaries['parallel_markdup']=bound(md_binary)
            binaries['markdup_deflate']=bound(prefix/'lib/libdeflate.so')
            if budget<24:raise ValueError('Parallel markdup needs at least 24 GiB of host memory')
        config=dict(schema=2,sample_id=sample_id,inputs=inputs,tools=binaries,
            native_cuda_dir=str(native_cuda_dir) if native else None,alignment_min_batch=alignment_min_batch,
            alignment_mode=alignment_mode,seed_retry=seed_retry,
            known_sites_index=str(known_sites_index) if known_sites_index else None,
            source_sha256={p.relative_to(Path(__file__).parent).as_posix():digest(p) for p in source_files},cpu_affinity=cpus,fastp_threads=cleaning_threads,
            fastq_backend=fastq_backend,fastq_cuda_threads=min(64,threads) if fastq_backend=='cuda' else None,
            fastq_cuda_memory_mib=min(512,int(gpu_memory_limit_gib*1024)) if fastq_backend=='cuda' else None,
            host_memory_limit_gib=budget,host_memory_reserve_gib=host_memory_reserve_gib,
            aligner=aligner,index_prefix=str(idx),pairhmm_backend=pairhmm_backend,
            plink_backend=plink_backend,cuda_toolkit_prefix=str(toolkit) if use_cuda else None,
            post_backend=post_backend,post_budget=post_budget,
            concurrent_genotyping=bool(post_budget or (qc_budget and qc_budget['workers']==3)),
            gpu_uuid=gpu_uuid,gpu_memory_limit_gib=gpu_memory_limit_gib,
            gpu_build_dir=str(Path(gpu_build_dir).resolve()) if gpu_build_dir else None,
            intervals=selected_intervals,qc_mode=qc_mode,bqsr_input=bqsr_input,
            qc_exit_fix=qc_exit_fix,concurrent_qc=bool(qc_budget or post_budget),
            runtime_build_dir=str(Path(runtime_build_dir).resolve()) if runtime_build_dir else None,
            bqsr_mode=bqsr_mode,selected_bqsr_mode=selected_bqsr_mode,bqsr_workers=training_workers,
            bqsr_build_dir=str(Path(bqsr_build_dir).resolve()) if bqsr_build_dir else None,
            haplotypecaller_workers=haplotypecaller_workers,haplotypecaller_planned_capacity=hc_capacity,
            haplotypecaller_serial_reason=hc_fallback_reason,
            haplotypecaller_guard_build_dir=str(Path(haplotypecaller_guard_build_dir).resolve()) if haplotypecaller_guard_build_dir else None,
            haplotypecaller_guard_assets=hc_guard_assets,
            calling_scope='selected_intervals' if selected_intervals else 'complete_reference',
            plink_scope='autosomal_biallelic_hard_calls',input_content_SHA_assessed=False)
        if source_patch_assets is not None:
            config['gatk_source_patch_assets']={
                'assets_file':source_patch_assets['assetsFile'],
                'build_receipt_sha256':source_patch_assets['build_receipt_sha256'],
                'class_binding_sha256':source_patch_assets['sha256']['classBinding'],
                'training_entrypoint':selected_bqsr_mode}
        if fastp_assets is not None:config['fastp_source_patch_assets']=fastp_assets
        if bwa_assets is not None:config['bwa_source_patch_assets']=bwa_assets
        if reference_assets is not None:config['reference_validation_assets']=reference_assets
        if bqsr_bam_readers is not None:
            if budget<22:raise ValueError('Parallel BAM training needs at least 22 GiB host memory')
            config.update(bqsr_bam_readers=bqsr_bam_readers,bqsr_workers=bqsr_bam_readers)
        if hc_replay:
            if hc_capacity is None or not hc_capacity['replay']:raise RuntimeError('Requested HC replay is unavailable')
            config.update(hc_replay=True)
            if hc_pipeline:config.update(hc_pipeline=True)
        if stream_recalibration:config.update(stream_recalibration=True)
        if sort_memory_gib is not None:
            if sort_memory_gib+20>budget:raise ValueError('Leave 20 GiB for BWA and sort overhead')
            config.update(sort_memory_gib=sort_memory_gib)
        if parallel_markdup:config.update(parallel_markdup=True)
        if alignment_shards>1:config.update(alignment_shards=alignment_shards,alignment_plan=shard_plan)
        if hc_assets is not None:
            config.update(hc_cuda_dir=str(hc_cuda_dir),hc_cuda_mask=hc_cuda_mask,hc_cuda_reserved_bytes=hc_reserve)
        run=_Runner(root,prefix,config,resume)
        run.env['GATK_LOCAL_JAR']=str(jars[0])
        run.env['CUDA_VISIBLE_DEVICES']=''
        (root/'tmp').mkdir(exist_ok=True)
        files=root/'files';files.mkdir(exist_ok=True)
        gatk=run.gatk
        def qc(name,*args,active_cpus=None):
            original=gatk(name,*args,active_cpus=active_cpus)
            if qc_assets is None:return original
            import shlex
            from ._preprocessing_runtime import qc_argv
            return qc_argv(qc_assets,name,*original[4:],java_options=shlex.split(original[2]))
        clean1,clean2=files/'clean_1.fq.gz',files/'clean_2.fq.gz'
        staged_bytes=0
        if resume:
            staged_bytes=sum(p.stat().st_size for p in files.iterdir() if p.is_file())
        if (not (root/'complete.private.json').exists()
                and shutil.disk_usage(root).free+staged_bytes < sum(Path(p).stat().st_size for p in reads)*8+10*2**30):
            raise OSError('Insufficient free storage for conservative FASTQ/intermediate staging reserve')
        dictionary=files/'reference.recomputed.dict'
        if reference_assets is None:
            run.stage('reference_dictionary',[[run.tool('samtools'),'dict','-o',str(dictionary),str(reference)]],[dictionary],1)
        else:
            # Copy only the small committed dictionary; the original reference
            # scan is a separately timed, cohort-level preparation.
            run.stage('reference_validation_reuse',[[sys.executable,'-c',
                'import shutil,sys;shutil.copyfile(sys.argv[1],sys.argv[2])',
                reference_assets['computed_dictionary']['path'],str(dictionary)]],[dictionary],.01)
        def sequences(path):
            rows=[]
            for line in Path(path).read_text().splitlines():
                if line.startswith('@SQ\t'):
                    fields=dict(x.split(':',1) for x in line.split('\t')[1:] if ':' in x)
                    rows.append((fields.get('SN'),fields.get('LN'),fields.get('M5')))
            return rows
        if sequences(dictionary)!=sequences(reference.with_suffix('.dict')):
            raise ValueError('FASTA sequence content differs from the input dictionary')
        fai=[tuple(line.split('\t')[:2]) for line in Path(str(reference)+'.fai').read_text().splitlines()]
        if fai != [row[:2] for row in sequences(dictionary)]:raise ValueError('FAI differs from actual reference sequences')
        fastq_evidence=None
        if fastq_backend=='cuda':
            report=files/'cuda_fastq.json'
            clean_command=[sys.executable,'-B',str(fastq_script),'--prefix',str(toolkit),
                           '--read1',reads[0],'--read2',reads[1],'--out1',str(clean1),'--out2',str(clean2),
                           '--report',str(report),'--gpu-uuid',gpu_uuid,
                           '--threads',str(config['fastq_cuda_threads']),
                           '--memory-mib',str(config['fastq_cuda_memory_mib'])]
            run.stage('cuda_fastq',[clean_command],[clean1,clean2,report],8 if threads>24 else 4)
            fastq_evidence=_fastq_gpu_evidence(report,config)
        else:
            run.stage('raw_gzip_integrity',
                [[run.tool('gzip'),'-t','--',path] for path in reads],[],
                dict(cpu_sets=[[cpu] for cpu in cpus[:2]],prospective_total_gib=1))
            fastp_command=[run.tool('fastp'),'-i',reads[0],'-I',reads[1],'-o',str(clean1),'-O',str(clean2),'-j',str(files/'fastp.json'),'-h',str(files/'fastp.html'),'-w',str(cleaning_threads)]
            if fastp_assets is not None:
                from .build_preprocessing_fastp import fastp_argv
                fastp_command=fastp_argv(fastp_assets,read1=reads[0],read2=reads[1],
                    output1=clean1,output2=clean2,json_report=files/'fastp.json',html_report=files/'fastp.html',
                    runtime_env=run.env,workers=cleaning_threads)
            run.stage('fastp',[fastp_command],
                      [clean1,clean2,files/'fastp.json',files/'fastp.html'],2)
        import shlex
        sorted_bam,marked,cram,recal,table=[files/name for name in ('sorted.bam','marked.bam','marked.cram','recalibrated.bam','recal.table')]
        rg='@RG\\tID:'+sample_id+'\\tSM:'+sample_id+'\\tLB:'+sample_id+'\\tPL:ILLUMINA'
        sort_threads=min(7,max(1,threads//8)) if native and budget>=24 else 1
        if sort_memory_gib is not None:
            sort_threads=min(16,max(1,threads//6))
        sort_mib=1024 if sort_memory_gib is None else (1024*sort_memory_gib//sort_threads)
        mapping=[str(align),'mem','-K','10000000','-M','-Y','-t',str(max(1,threads-sort_threads)),'-R',rg,str(idx),str(clean1),str(clean2)]
        if bwa_assets is not None:validate_bwa_assets(bwa_assets,runtime_env=run.env)
        mapping_outputs=[sorted_bam,Path(str(sorted_bam)+'.bai')]
        if native:
            extension_report=root/'extension.private.jsonl'
            mapping=native.mapping(mapping,extension_report)
            mapping_outputs.append(extension_report)
        # samtools 1.10 derives spill names from -o unless -T is explicit.
        # The indexed-output separator must never enter a temporary BAM name.
        sorting=[run.tool('samtools'),'sort','-@',str(sort_threads),
                 *(['-l','1','-m',str(sort_mib)+'M'] if sort_threads>1 or sort_memory_gib is not None else ['-m','512M']),'-T',str(root/'tmp'/'sort'),'-O','BAM','--write-index','--reference',str(reference),'-o',str(sorted_bam)+'##idx##'+str(sorted_bam)+'.bai','-']
        if alignment_shards>1:
            shard_report=root/'alignment_shards.private.json'
            split_cmd=mb.argv(mapping,sorting,splitter=splitter,merger=merger,report=extension_report,
                              metrics=shard_report,pairs=fastq_evidence['pairs_written'],
                              shards=alignment_shards,threads=threads,memory_gib=sort_memory_gib,
                              device_bytes=int(gpu_memory_limit_gib*2**30),temp=root/'tmp')
            run.stage('mapping_sort_index',[split_cmd],mapping_outputs+[shard_report],sort_memory_gib+align_overhead)
            split_stats=json.loads(shard_report.read_text())
            mb.check_ranges(split_stats,fastq_evidence['pairs_written'],alignment_shards)
            if (split_stats['plan']!=shard_plan or not
                    0<split_stats['aggregate_device_workspace_bound']<=gpu_memory_limit_gib*2**30):
                raise RuntimeError('Unexpected alignment GPU workspace or plan')
            native_work['alignment_shards']=split_stats
        else:
            run.stage('mapping_sort_index',[['/bin/bash','-c','set -o pipefail\n'+shlex.join(mapping)+' | '+shlex.join(sorting)]],mapping_outputs,32 if aligner=='bwa-mem2' else (20+sort_memory_gib if sort_memory_gib is not None else (16 if sort_threads>1 else 8)))
        if native:
            native_work['extension']=native.mapping_stats(extension_report)
            if fastq_evidence and native_work['extension']['input_tasks']!=fastq_evidence['pairs_written']:
                raise RuntimeError('Alignment and FASTQ pair counts disagree')
        if parallel_markdup:
            mark_report=root/'markdup.private.json'
            memory=min(256,int(budget)-2)
            command=md.markdup_argv(prefix=prefix,input_bam=sorted_bam,output_bam=marked,
                                    report=mark_report,threads=threads,memory_gib=memory,build_dir=md_build)
            run.stage('markdup',[command],[marked,Path(str(marked)+'.bai'),mark_report],memory)
            r=json.loads(mark_report.read_text())
            if (r.get('executable_sha256')!=binaries['parallel_markdup']['sha256']
                    or r.get('source_sha256')!=digest(md_path.with_suffix('.cpp'))
                    or r.get('total_records')!=r.get('index_verified_records') or not r['total_records']
                    or r['duplicates']>r['mapped_primary']):
                raise RuntimeError('Parallel markdup binding or index check failed')
            native_work['markdup']=r
        else:
            mark_threads=min(threads,16) if direct else threads
            mark=[run.tool('sambamba'),'markdup','-t',str(mark_threads)]
            if direct:mark.extend(['-l','1'])
            mark.extend(['--sort-buffer-size=6144','--tmpdir='+str(root/'tmp'),str(sorted_bam),str(marked)])
            run.stage('markdup',[mark],[marked,Path(str(marked)+'.bai')] if direct else [marked],4)
        if not direct:
            run.stage('cram',[[run.tool('samtools'),'view','-@',str(max(0,threads-1)),'-h','-O','CRAM','--write-index','--no-PG','--reference',str(reference),'-o',str(cram)+'##idx##'+str(cram)+'.crai',str(marked)]],[cram,Path(str(cram)+'.crai')],2)
        if bqsr_assets is None:
            cmd=gatk('BaseRecalibrator','-R',reference,'-I',cram,'-O',table)
            for site in sites:cmd+=['--known-sites',str(site)]
            outputs=[table]
            if source_patch_assets is not None:
                import shlex
                from .build_preprocessing_gatk_sourcepatch import gatk_source_patch_training_argv
                cmd=gatk_source_patch_training_argv(source_patch_assets,cmd[3:],
                    audit_json=source_patch_audit,entrypoint='original',java_options=shlex.split(cmd[2]),
                    conda_prefix=prefix,gatk_jar=jars[0])
                outputs.append(source_patch_audit)
            run.stage('BaseRecalibrator',[cmd],outputs,8)
            apply_input=cram
        else:
            from .build_preprocessing_bqsr import bqsr_training_argv
            canonical_bam=files/'canonical_bqsr.bam'
            apply_input=marked if direct else canonical_bam
            bqsr_audit=root/'bqsr_training.private.json'
            cmd=bqsr_training_argv(bqsr_assets,input_cram=marked if direct else cram,reference_fasta=reference,known_sites=sites,
                recalibration_table=table,canonical_bam=canonical_bam,audit_json=bqsr_audit,
                temporary_directory=root/'tmp',cpu_threads=threads,heap_gib=4,
                training_workers=training_workers,queue_capacity=min(32,256//training_workers),
                gatk_source_patch_assets=source_patch_assets,
                source_patch_audit_json=source_patch_audit if source_patch_assets is not None else None)
            outputs=[table,bqsr_audit] if direct else [table,apply_input,bqsr_audit]
            if native:
                bins_report=root/'bins.private.jsonl'
                cmd=native.training(cmd,bins_report,known_sites_index,parallel_bam=bqsr_bam_readers is not None)
                outputs.append(bins_report)
            if source_patch_assets is not None:outputs.append(source_patch_audit)
            run.stage('BaseRecalibrator',[cmd],outputs,22 if bqsr_bam_readers else 8)
        if source_patch_assets is not None:
            from .build_preprocessing_gatk_sourcepatch import verify_gatk_source_patch_audit
            verify_gatk_source_patch_audit(source_patch_assets,source_patch_audit,entrypoint=selected_bqsr_mode)
        if native:
            native_work['training']=native.training_stats(bins_report)
            index_used=json.loads(bqsr_audit.read_text()).get('shared_interval_index')
            if index_used is not (known_sites_index is not None):raise RuntimeError('Unexpected BQSR index mode')
            native_work['training']['shared_interval_index']=index_used
            apply_report=root/'apply.private.json'
            if alignment_shards>1 or parallel_markdup or bqsr_bam_readers:
                records=json.loads(bqsr_audit.read_text())
                total=records['all_decoded_records']
                if fastq_evidence and total-records['secondary_records']-records['supplementary_records']!=2*fastq_evidence['pairs_written']:
                    raise RuntimeError('Primary BWA count differs from cleaned paired FASTQ')
                if parallel_markdup and (native_work['markdup']['total_records']!=total or
                        native_work['markdup']['duplicates']!=records['duplicate_records']):
                    raise RuntimeError('Duplicate or total counts differ between markdup and BQSR')
            if bqsr_bam_readers:
                evidence=json.loads(bqsr_audit.read_text())
                if (evidence.get('parallel_bam_readers')!=bqsr_bam_readers or evidence.get('bam_chunks',0)<1
                        or evidence.get('bam_index_records')!=evidence['all_decoded_records']
                        or evidence['original_engine_calls']!=evidence['standard_training_filter_passed_records']):
                    raise RuntimeError('Incomplete or inconsistent indexed BAM traversal')
                native_work['training'].update(readers=bqsr_bam_readers,chunks=evidence['bam_chunks'])
            command=native.apply(apply_input,reference,table,recal,apply_report,threads,stream=stream_recalibration)
            apply_outputs=[recal,apply_report]
            if stream_recalibration:apply_outputs.append(Path(str(recal)+'.bai'))
            run.stage('ApplyBQSR',[command],apply_outputs,4)
            native_work['apply']=native.apply_stats(apply_report,table,bqsr_audit)
            if native_work['apply'].get('inline_bai') is not stream_recalibration:
                raise RuntimeError('Recalibration index mode did not match plan')
        else:
            run.stage('ApplyBQSR',[gatk('ApplyBQSR','-R',reference,'-I',apply_input,'--bqsr-recal-file',table,'-O',recal,'--create-output-bam-index','false')],[recal],8)
        if stream_recalibration:
            run.stage('recal_index',[[run.tool('samtools'),'quickcheck','-v',str(recal)]],[],1)
        else:
            run.stage('recal_index',[[run.tool('samtools'),'quickcheck','-v',str(recal)],[run.tool('samtools'),'index','-@',str(max(0,threads-1)),str(recal),str(recal)+'.bai']],[Path(str(recal)+'.bai')],1)
        region_args=[item for region in selected_intervals for item in ('-L',region)]
        gvcf=files/'sample.g.vcf.gz'
        heap=min(8,max(4,int(budget/3)))
        hc=gatk('HaplotypeCaller','-R',reference,'-I',recal,'-O',gvcf,'--emit-ref-confidence','GVCF','--native-pair-hmm-threads',str(threads),*region_args,heap_gib=heap)
        hc[2]+=' -Xms'+str(heap)+'g'
        if pairhmm_backend=='cuda':
            if not gpu_uuid or not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}',gpu_uuid) or gpu_memory_limit_gib>18:
                raise ValueError('CUDA requires one explicit authorized GPU UUID and at most 18 GiB of owned buffers')
            from .build_preprocessing_gpu import haplotypecaller_argv, gpu_environment
            assets=gpu_assets
            gpu_audit=root/'pairhmm.private.jsonl'
            hc=haplotypecaller_argv(assets,reference=reference,bam=recal,output=gvcf,
                mode='forceGPU',audit=gpu_audit,native_threads=threads,
                heap_gib=min(8,max(4,int(budget/3))),tmp_dir=root/'tmp',intervals=selected_intervals)
            hc.insert(1,'-XX:ActiveProcessorCount='+str(threads))
            hc=[value.replace('-XX:ParallelGCThreads=2','-XX:ParallelGCThreads=1') for value in hc]
            # The same JVM owns the SW trace buffers until HC closes.
            pairhmm_budget=int(gpu_memory_limit_gib*2**30)-(19*2**20 if native else 0)-hc_reserve
            gpu_env=gpu_environment(assets,gpu_uuid=gpu_uuid,max_device_bytes=pairhmm_budget,
                                    max_batch_pairs=2048)
            run.env['LD_LIBRARY_PATH']=gpu_env['LD_LIBRARY_PATH']
            run.env.update({key:value for key,value in gpu_env.items() if key.startswith('FNIT_') or key=='CUDA_VISIBLE_DEVICES'})

        original_library_path=run.env.get('LD_LIBRARY_PATH') if pairhmm_backend=='cpu' else _tool_environment(prefix).get('LD_LIBRARY_PATH')
        # Actual original HC command, including its existing Xms, is fixed above.
        # Explicit whole-reference CUDA scheduling has a separate evidence path.
        hc_outputs=[gvcf,Path(str(gvcf)+'.tbi')]
        if native:
            sw_report=root/'sw.private.jsonl'
            hc=native.caller(hc,sw_report)
            hc_outputs.extend([sw_report,gpu_audit])
        if hc_assets is not None:
            hc_report=root/'hc_cuda.private.json'
            hc=hc_ext.attach(hc,hc_assets,hc_report,hc_cuda_mask)
            hc_outputs.append(hc_report)
            if not native:hc_outputs.append(gpu_audit)
        cuda_workers=None
        if pairhmm_backend=='cuda' and hc_capacity is not None:
            cuda_workers=run_multi(run,stage_api,hc,hc_outputs,bam=recal,reference=reference,
                threads=threads,plan=hc_capacity,guard_assets=hc_guard_assets,
                bgzip_binding=binaries['bgzip'],tabix_binding=binaries['tabix'],gpu_uuid=gpu_uuid)
            if cuda_workers is None:
                if hc_replay:raise RuntimeError('No valid CUDA HC replay partition')
                hc_fallback_reason='contig or downsampling constraints require one CUDA JVM'
        if cuda_workers is not None:
            hc_execution=cuda_workers
            if hc_replay:
                if cuda_workers.get('replay',{}).get('verified') is not True:
                    raise RuntimeError('Missing verified HaplotypeCaller sampling evidence')
                native_work['hc_replay']=cuda_workers['replay']
        else:
            hc_execution=run_haplotypecaller(run,stage_api,hc,
                hc_outputs,bam=recal,reference=reference,threads=threads,
                requested_workers=haplotypecaller_workers,guard_assets=hc_guard_assets,
                scope=Scope(intervals=intervals,backend=pairhmm_backend),
                bgzip_binding=binaries.get('bgzip'),tabix_binding=binaries.get('tabix'),
                fallback_reason=hc_fallback_reason)
        if pairhmm_backend=='cuda':
            run.env['CUDA_VISIBLE_DEVICES']=''
            if original_library_path is not None:run.env['LD_LIBRARY_PATH']=original_library_path
            else:run.env.pop('LD_LIBRARY_PATH',None)
        if native:native_work['smith_waterman']=cuda_workers['smith_waterman'] if cuda_workers else native.caller_stats(sw_report)
        if hc_assets is not None:
            native_work['haplotypecaller']=cuda_workers['haplotypecaller'] if cuda_workers else hc_ext.evidence(hc_report,gpu_uuid,hc_cuda_mask)
        # Original QC opens the BAM twice. CUDA feeds both reductions in one pass.
        wgs=files/'wgs_metrics.txt'
        wgsargs=[]
        if selected_intervals:
            interval_list=files/'qc.interval_list'
            records=[]
            for i,region in enumerate(selected_intervals):
                contig,span=region.split(':')
                left,right=span.split('-')
                records.append(f'{contig}\t{left}\t{right}\t+\twindow{i}\n')
            qc_regions=reference.with_suffix('.dict').read_text()+''.join(records)
            if interval_list.exists():
                if interval_list.read_text()!=qc_regions:
                    raise ValueError('Coverage intervals changed')
            elif (root/'complete.private.json').exists():
                raise ValueError('Coverage intervals missing')
            else:
                interval_list.write_text(qc_regions)
            wgsargs=['--INTERVALS',str(interval_list)]
        wgs_cmd=gatk('CollectWgsMetrics','-R',reference,'-I',recal,'-O',wgs,*wgsargs,
                     active_cpus=len(qc_budget['cpu_sets'][0]) if qc_budget else None)
        raw,vcf=files/'genotyped.vcf.gz',files/'normalized.vcf.gz'
        genotype_cmd=gatk('GenotypeGVCFs','-R',reference,'-V',gvcf,'-O',raw,*region_args,
            active_cpus=len(qc_budget['cpu_sets'][2]) if qc_budget and config['concurrent_genotyping'] else None)
        genotype_outputs=[raw,Path(str(raw)+'.tbi')]
        if post_budget:
            native_work['postprocessing']=post.run_post(
                run,prefix,toolkit,reference,recal,gvcf,raw,wgs,files/'qc',gpu_uuid,post_budget)
        elif qc_budget is None:
            run.stage('wgs_metrics',[wgs_cmd],[wgs],4)
        if post_budget is None and qc_mode=='shared':
            q=files/'qc'
            qcoutputs=[Path(str(q)+x) for x in ('.alignment_summary_metrics','.insert_size_metrics','.insert_size_histogram.pdf','.read_length_histogram.pdf')]
            metrics_cmd=qc('CollectMultipleMetrics','-R',reference,'-I',recal,'-O',q,
                '--PROGRAM','null','--PROGRAM','CollectAlignmentSummaryMetrics',
                '--PROGRAM','CollectInsertSizeMetrics',
                active_cpus=len(qc_budget['cpu_sets'][1]) if qc_budget else None)
            if config['concurrent_genotyping']:
                run.stage('parallel_qc_genotype',[wgs_cmd,metrics_cmd,genotype_cmd],
                          [wgs,*qcoutputs,*genotype_outputs],qc_budget)
            elif qc_budget:
                run.stage('parallel_qc',[wgs_cmd,metrics_cmd],[wgs,*qcoutputs],qc_budget)
            else:
                run.stage('alignment_insert_metrics',[metrics_cmd],qcoutputs,4)
        elif post_budget is None:
            qcoutputs=[files/'alignment_metrics.txt',files/'insert_metrics.txt',files/'insert_metrics.pdf']
            run.stage('alignment_insert_metrics',[qc('CollectAlignmentSummaryMetrics','-R',reference,'-I',recal,'-O',qcoutputs[0]),qc('CollectInsertSizeMetrics','-I',recal,'-O',qcoutputs[1],'-H',qcoutputs[2])],qcoutputs,4)
        if not config['concurrent_genotyping']:
            run.stage('genotype',[genotype_cmd],genotype_outputs,8)
        run.stage('normalize',[[run.tool('bcftools'),'norm','-f',str(reference),'-m','-any','--threads',str(max(0,threads-1)),str(raw),'-Oz','-o',str(vcf)],[run.tool('bcftools'),'index','-t',str(vcf)]],[vcf,Path(str(vcf)+'.tbi')],2)
        def verify_runtime_bindings():
            for p,expected in inputs.items():
                if identity(p)!=expected:raise RuntimeError('Bound input changed during the run')
            if reference_assets is not None:
                verify_preprocessing_reference(reference_assets,reference_fasta=reference,conda_prefix=prefix)
            if fastp_assets is not None:validate_fastp_assets(fastp_assets,runtime_env=run.env)
            if bwa_assets is not None:validate_bwa_assets(bwa_assets,runtime_env=run.env)
            for p in source_files:
                if digest(p)!=config['source_sha256'][p.relative_to(Path(__file__).parent).as_posix()]:raise RuntimeError('Pipeline source changed during the run')
            for value in binaries.values():
                if bound(value['path'])!=value:raise RuntimeError('Bound tool changed during the run')
        complete=root/'complete.private.json'
        all_prefix=files/'autosomes'
        full_plink=[all_prefix.with_suffix(ext) for ext in ('.bed','.bim','.fam')]
        def convert_plink(scan):
            command=[run.tool('plink2'),'--vcf',str(vcf),'--double-id',
                     '--vcf-allow-no-nonvar','--vcf-half-call','error','--set-all-var-ids','@:#:$r:$a',
                     '--new-id-max-allele-len',str(scan['maximum_allele_length']),'error',
                     '--chr','1-22','--output-chr','26','--threads',str(threads),
                     '--memory',str(min(4096,int(budget*512))),'--make-bed','--out',str(all_prefix)]
            run.stage('plink',[command],full_plink,5)
        if complete.exists():
            verify_runtime_bindings()
            saved=json.loads(complete.read_text())
            if (saved.get('native_cuda_work')!=native_work
                    or saved.get('status')!='complete_verified' or saved.get('sample_id')!=sample_id
                    or saved.get('fastq_backend')!=fastq_backend or saved.get('fastq_GPU_evidence')!=fastq_evidence
                    or saved.get('scope')!=config['calling_scope'] or saved.get('gvcf')!=str(gvcf)
                    or saved.get('vcf')!=str(vcf)):
                raise RuntimeError('Final output identity changed')
            split=Path(saved['plink_directory']).resolve(strict=True)
            if split.parent.parent!=root/'finalization' or split.name!='plink':
                raise RuntimeError('Invalid committed PLINK directory')
            counts=saved['scan']['chromosome_counts']
            expected=sorted(split/('chr'+chrom+ext) for chrom in counts for ext in ('.bed','.bim','.fam'))
            if (sorted(split.iterdir())!=expected or saved['scan']['variants']!=sum(counts.values())
                    or saved['PLINK']['chromosome_counts']!=counts):
                raise RuntimeError('Final PLINK set changed')
            # Reverify the whole-autosome conversion as well as its per-CHR
            # partitions. This stage comes after normalization on a fresh run.
            if counts:
                receipt=root/'stages/plink/complete.private.json'
                if not receipt.is_file():
                    raise RuntimeError('Missing PLINK conversion receipt')
                convert_plink(saved['scan'])
            if (saved.get('stages')!=json.loads(json.dumps(run.events,allow_nan=False))
                    or bind_outputs([gvcf,vcf,*expected],threads)!=saved['final_output_bindings']
                    or saved['PLINK']['files']!=saved['final_output_bindings'][2:]):
                raise RuntimeError('Final output changed')
            return saved
        finalization=root/'finalization'
        finalization.mkdir(exist_ok=True)
        attempt=finalization/('attempt_'+str(time.time_ns()))
        attempt.mkdir()
        oracle=attempt/'vcf_oracle'
        conversion_started=time.monotonic()
        if plink_backend=='cuda':
            scan=vcf_oracle(vcf,sample_id,oracle,gpu_uuid=gpu_uuid,conda_prefix=toolkit,
                            gpu_memory_limit_gib=gpu_memory_limit_gib)
        else:
            scan=vcf_oracle(vcf,sample_id,oracle)
        if scan['variants']:
            convert_plink(scan)
            verification=verify_and_split_plink(all_prefix,oracle,attempt/'plink',sample_id,scan['chromosome_counts'])
        else:
            (attempt/'plink').mkdir()
            verification=dict(status='no_autosomal_variants',all_hard_calls_verified=None,variants=0,chromosome_counts={},files=[])
        verify_runtime_bindings()
        gpu_work=fastq_evidence is not None or any(z['gpu_units'] for z in native_work.get('haplotypecaller',{}).values())
        gpu_summary=None
        if pairhmm_backend=='cuda':
            gpu_summary=cuda_workers['pairhmm'] if cuda_workers else _gpu_evidence(gpu_audit,gpu_uuid,pairhmm_budget)
            gpu_work=gpu_work or gpu_summary['gpu_pairs']>0
        gpu_work=gpu_work or scan.get('cuda',{}).get('kernel_launches',0)>0 or 'postprocessing' in native_work
        result=dict(status='complete_verified',completed_utc=_utc(),scope=config['calling_scope'],
            sample_id=sample_id,gvcf=str(gvcf),vcf=str(vcf),plink_directory=str(attempt/'plink'),
            scan=scan,PLINK=verification,stages=run.events,
            final_output_bindings=[*bind_outputs([gvcf,vcf],threads),*verification['files']],
            total_wall_seconds=time.monotonic()-started,final_PLINK_readback_seconds=time.monotonic()-conversion_started,
            plink_backend=plink_backend, resumed=bool(resume),
            fastq_backend=fastq_backend,fastq_GPU_evidence=fastq_evidence,
            native_cuda_work=native_work,actual_GPU_work=gpu_work,GPU_evidence=gpu_summary,pairhmm_backend=pairhmm_backend,
            bqsr_mode=selected_bqsr_mode,bqsr_workers=bqsr_bam_readers or training_workers,
            haplotypecaller_workers_requested=haplotypecaller_workers,
            haplotypecaller_used_parallel=hc_execution['used_parallel'],
            haplotypecaller_serial_reason=hc_execution.get('fallback_reason'),
            gatk_source_patch_applied=source_patch_assets is not None,
            gatk_source_patch_class_audit=str(source_patch_audit) if source_patch_assets is not None else None,
            functional_annotations_created=False,association_performed=False,
            full_reference_calling_completed=not bool(selected_intervals))
        atomic(complete,result)
        return result
    finally:
        os.sched_setaffinity(0,saved_affinity)
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()


def main(argv=None):
    parser=argparse.ArgumentParser(description=single_subj_preprocessing.__doc__)
    parser.add_argument('--config',required=True,help='JSON object with the Python function parameter names')
    parser.add_argument('--haplotypecaller-workers',type=int,choices=range(1,49),help='1 serial, 2..3 CPU JVMs or 2..48 CUDA JVMs on one GPU, whole contigs only')
    args=parser.parse_args(argv)
    configuration=json.loads(Path(args.config).read_text())
    if args.haplotypecaller_workers is not None:
        if 'haplotypecaller_workers' in configuration and configuration['haplotypecaller_workers']!=args.haplotypecaller_workers:raise ValueError('CLI HC worker count conflicts with config')
        configuration['haplotypecaller_workers']=args.haplotypecaller_workers
    result=single_subj_preprocessing(**configuration)
    print(json.dumps({'status':result['status'],'scope':result['scope'],'variants':result['scan']['variants'],
                      'wall_seconds':result['total_wall_seconds']}))


if __name__=='__main__':
    main()
