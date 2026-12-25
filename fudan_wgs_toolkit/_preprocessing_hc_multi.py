"""Run one sample's complete contigs on one GPU with independent HC JVMs.

The parent binds the original JAR, CUDA overlays and requested serial argv.
A mapped-start guard runs before scheduling. Optional ordered replay preserves
the original sampler across disjoint, consecutive whole-contig assignments.
This module never opens a BAM for writing or slices contigs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import time

from . import _preprocessing_hc_parallel as hc
from ._preprocessing_gpu.evidence import gpu_evidence
from ._preprocessing_call_cuda.build import read_stats
from ._preprocessing_hc_cuda.build import evidence as hc_evidence

MIB = 1 << 20
GIB = 1 << 30
MAX_WORKERS = 48
# Rounded explicit cudaMalloc limits in activity, graph, paths and genotype.
# Neither GPU driver/context storage nor other processes are counted here.
HC_MIB = (1, 128, 4, 18)
SW_MIB = 19
MIN_PAIR_BYTES = 64 * MIB


def _check(value, message):
    hc.need(value, message, hc.BindingError)


def _hc_cpu_sets(cpus, workers, *, cpu_root=Path('/sys/devices/system/cpu')):
    """Group only admitted logical CPUs by socket, NUMA node and SMT core.

    Each whole core goes to one HC JVM when the physical allocation permits.
    Linux reports sibling lists even for CPUs outside this job. Use them only
    as a grouping key, never as additional CPUs. The resolved masks are
    persisted in the regular plan and checked again by the stage launcher.
    """
    admitted = sorted(cpus)
    try:
        cores = {}
        for logical in admitted:
            directory = cpu_root / ('cpu' + str(logical))
            topo = directory / 'topology'
            package = int((topo / 'physical_package_id').read_text())
            nodes = [int(f.name[4:]) for f in directory.glob('node[0-9]*')]
            if package < 0 or len(nodes) > 1:
                raise ValueError('Ambiguous CPU topology')
            siblings = (topo / 'thread_siblings_list').read_text().strip()
            # Retain a canonical list of ranges without expanding host CPUs.
            intervals = []
            for token in siblings.split(','):
                low, sep, high = token.partition('-')
                lo, hi = int(low), int(high if sep else low)
                if lo < 0 or hi < lo or (intervals and lo <= intervals[-1][1]):
                    raise ValueError('Invalid CPU sibling list')
                intervals.append((lo, hi))
            if not any(lo <= logical <= hi for lo, hi in intervals):
                raise ValueError('CPU missing from its own sibling list')
            key = (package, nodes[0] if nodes else -1, tuple(intervals))
            cores.setdefault(key, []).append(logical)
    except (OSError, ValueError, OverflowError):
        # Keep the former policy when virtualized hosts hide their topology.
        sets = [admitted[i::workers] for i in range(workers)]
        return dict(cpu_sets=sets, active_processors=list(map(len, sets)),
                    placement='logical_stride')

    # Split a physical core only when fewer cores than JVMs are available.
    units = []
    extra = max(0, workers - len(cores))
    for loc, siblings in sorted(cores.items()):
        split = min(extra, len(siblings) - 1)
        units.append((loc, siblings[split:]))
        units.extend((loc, [cpu]) for cpu in siblings[:split])
        extra -= split
    # Search all floor/ceil core counts in topology order. Prefer cuts at
    # sockets, then NUMA nodes, then more even logical CPU counts.
    width, larger = divmod(len(units), workers)
    choices = {0: (0, 0, 0, ())}
    for i in range(workers):
        options = {}
        for begin, (cross_socket, cross_node, spread, ends) in choices.items():
            for length in (width, width + 1):
                end = begin + length
                used = end - (i + 1) * width
                if not used <= larger <= used + workers - i - 1:
                    continue
                block = units[begin:end]
                sockets = {key[0] for key, _ in block}
                nodes = {key[:2] for key, _ in block}
                logical = sum(len(ids) for _, ids in block)
                score = (cross_socket + len(sockets) - 1,
                         cross_node + len(nodes) - 1, spread + logical**2,
                         ends + (end,))
                if end not in options or score < options[end]:
                    options[end] = score
        choices = options
    ends = choices[len(units)][-1]
    sets, active = [], []
    begin = 0
    for end in ends:
        sets.append(sorted(c for _, ids in units[begin:end] for c in ids))
        active.append(end - begin)
        begin = end
    _check(len(sets) == workers and all(sets) and
           sorted(c for row in sets for c in row) == admitted,
           'Inconsistent HC CPU placement')
    return dict(cpu_sets=sets, active_processors=active,
                placement='socket_numa_smt' if len(cores) >= workers else 'shared_smt')


def plan(cpus, task_gib, gpu_bytes, requested_workers, *, sw, hc_mask, replay=False,
         pipeline=False):
    """Return the capacity for an explicit CUDA whole-contig request."""
    if type(pipeline) is not bool or (pipeline and (not replay or hc_mask != 15)):
        raise ValueError("Pipelined HC requires ordered replay and all four HC modules")
    if type(replay) is not bool or (replay and (type(requested_workers) is not int
                                               or requested_workers < 2)):
        raise ValueError("Ordered HC replay requires explicit CUDA multi-JVM workers")
    if requested_workers is None:
        return None
    cpus = sorted(cpus)
    if (type(requested_workers) is not int or not 1 <= requested_workers <= MAX_WORKERS
            or not cpus or len(cpus) != len(set(cpus))
            or any(type(c) is not int or c < 0 for c in cpus)
            or type(task_gib) not in (float, int) or not math.isfinite(task_gib) or task_gib <= 0
            or type(gpu_bytes) is not int or gpu_bytes <= 0
            or type(sw) is not bool or type(hc_mask) is not int or not 0 <= hc_mask <= 15):
        raise ValueError("Invalid CUDA HC capacity request")
    if requested_workers == 1:
        return None
    task_gib = int(task_gib * GIB) / GIB
    workers = requested_workers
    # A separate JVM owns its CUDA workspaces for the entire traversal.
    extra = MIB * ((SW_MIB if sw else 0) +
                   sum(v for i, v in enumerate(HC_MIB) if hc_mask & (1 << i)))
    pair = min(18 * GIB, gpu_bytes // workers - extra)
    heap = min(8, math.floor((task_gib - 1) / workers) - 2)
    if workers > len(cpus) or heap < 2 or pair < MIN_PAIR_BYTES:
        raise hc.Unsupported("CUDA HC workers exceed the shared CPU, heap or explicit GPU budget")
    placement = _hc_cpu_sets(cpus, workers)
    if pipeline:
        if min(placement['active_processors']) < 3:
            raise hc.Unsupported("Pipelined HC needs three processors in each JVM")
        placement['pipeline'] = True
    return dict(workers=workers, **placement,
                heap_gib_per_worker=heap, nonheap_gib_per_worker=2, controller_gib=1,
                prospective_total_gib=1+workers*(heap+2), task_gib=task_gib,
                gpu_bytes=gpu_bytes, pair_bytes=pair, extension_bytes=extra,
                sw=sw, hc_mask=hc_mask, replay=replay, OMP_NUM_THREADS='1',
                driver_and_other_users_memory_included=False)


def partition(rows, workers, *, replay=False, pipeline=False):
    """Keep all starts requiring the default sampler in dictionary order.

    GATK 4.2 MultiIntervalLocalReadShard applies the read transformer and
    default filters before its positional downsampler. The pinned Java guard
    evaluates those very filters. Excess raw duplicates alone do not consume
    the sampler's RNG. No claim of general RNG independence is made.
    """
    normal, risk = [], []
    order = {}
    cost = {}
    for index, row in enumerate(rows):
        name = row['contig']
        passed = row.get('exact_original_filter_passing')
        peak = row.get('max_exact_filter_passing_at_alignment_start')
        excess = row.get('exact_filter_passing_starts_over_50')
        _check(name not in order and all(type(v) is int and v >= 0 for v in (passed, peak, excess))
               and peak <= min(passed, row['max_mapped_at_alignment_start'])
               and passed <= row['mapped_all_including_duplicates']
               and (peak > 50) == (excess > 0) and 51*excess <= passed
               and (peak > 0) == (passed > 0), "Invalid HC filtered-start proof")
        order[name] = index
        cost[name] = row['length'] + hc.READ_COST_BASES * passed
        (risk if peak > 50 else normal).append(name)
    if replay:
        from ._preprocessing_hc_guard.replay import contiguous
        return contiguous(order, cost, workers, balance_indivisible=pipeline), risk
    n = min(workers, len(normal) + int(bool(risk)))
    if n < 2:
        return (), risk
    groups = [[] for _ in range(n)]
    loads = [0]*n
    if risk:
        groups[0].extend(risk)
        loads[0] = sum(cost[c] for c in risk)
    for name in sorted(normal, key=lambda c: (-cost[c], order[c])):
        target = min(range(n), key=loads.__getitem__)
        groups[target].append(name)
        loads[target] += cost[name]
    for group in groups:
        group.sort(key=order.__getitem__)
    _check(all(groups) and sum(map(len, groups)) == len(order) and
           set().union(*groups) == set(order), "Incomplete CUDA HC contig partition")
    return groups, risk


def _place_pipeline(budget, rows, groups):
    """Assign the largest physical CPU masks to the busiest ordered groups.

    Use the actual guard scan and retain each whole mask, its NUMA affinity,
    and the sampler schedule. No time-dependent host counters enter a resume.
    """
    weights = {r['contig']: r['length'] + hc.READ_COST_BASES * r['exact_original_filter_passing']
               for r in rows}
    loads = [sum(weights[name] for name in group) for group in groups]
    active = budget['active_processors']
    cpus = budget['cpu_sets']
    _check(len(loads) == len(active) == len(cpus) == budget['workers'], "Missing HC worker")
    rank = sorted(range(len(loads)), key=lambda i: -loads[i])
    masks = sorted(range(len(cpus)), key=lambda i: -active[i])
    indices = dict(zip(rank, masks))
    budget['active_processors'] = [active[indices[i]] for i in range(len(active))]
    budget['cpu_sets'] = [cpus[indices[i]] for i in range(len(cpus))]
    # The shared native SW adapter serializes access to one device workspace.
    # For other SW implementations do not assume cross-thread safety.
    budget['pipeline_lanes'] = [min(5, cores) if budget['sw'] else 3
                                for cores in budget['active_processors']]


def _property(argv, key):
    entries = [v[len(key):] for v in argv if v.startswith(key)]
    _check(len(entries) == 1 and entries[0], "Invalid HC JVM property " + key)
    return entries[0]


def _validate_argv(serial, outputs, bam, reference, threads, budget, guard):
    cmd = list(serial)
    _check(cmd.count("HaplotypeCaller") == cmd.count("-cp") == 1, "Unexpected HC launcher")
    start = cmd.index("HaplotypeCaller")
    tail = ["HaplotypeCaller", "-R", str(reference), "-I", str(bam), "-O", str(outputs[0]),
            "--emit-ref-confidence", "GVCF", "--native-pair-hmm-threads", str(threads),
            "--pair-hmm-implementation", "AVX_LOGLESS_CACHING_OMP"]
    if budget['sw']:
        tail.extend(["--smith-waterman", "AVX_ENABLED"])
    _check(cmd[start:] == tail and cmd[start-1] == "org.broadinstitute.hellbender.Main"
           and cmd.index('-cp') == start-3 and Path(cmd[0]).resolve() == Path(guard['java']).resolve()
           and Path(guard['gatkJar']).resolve() in
           {Path(v).resolve() for v in cmd[start-2].split(':')},
           "Expected the bound whole-BAM GVCF command")
    _check(_property(cmd, '-Dfnit.pairhmm.mode=') == 'forceGPU' and
           _property(cmd, '-Dfnit.pairhmm.device=') == '0', "Expected forceGPU on device zero")
    _property(cmd, '-Dfnit.pairhmm.library=')
    if budget['sw']:
        _property(cmd, '-Dfudan.sw.library=')
    if budget['hc_mask']:
        _property(cmd, '-Dfudan.hc.library=')
        _check(_property(cmd, '-Dfudan.hc.flags=') == str(budget['hc_mask']), "HC stage mask changed")
    for key, active in (('-Dfudan.sw.', budget['sw']), ('-Dfudan.hc.', budget['hc_mask'])):
        _check(active or not any(a.startswith(key) for a in cmd), "Unexpected CUDA overlay")
    _check(str(outputs[0]).endswith('.g.vcf.gz') and str(outputs[1]) == str(outputs[0])+'.tbi',
           "Invalid GVCF output roles")


def _worker_commands(serial, folders, intervals, budget, uuid):
    """Every child reopens the same read-only indexed BAM, never another shard."""
    commands, roles = [], []
    for i, (folder, interval) in enumerate(zip(folders, intervals)):
        tmp = folder/'tmp'
        tmp.mkdir(exist_ok=True)
        paths = dict(gvcf=folder/'sample.g.vcf.gz', tbi=folder/'sample.g.vcf.gz.tbi',
                     pair=folder/'pairhmm.private.jsonl')
        replace = {'-XX:ActiveProcessorCount=': budget['active_processors'][i],
                   '-Djava.io.tmpdir=': tmp, '-Xmx': str(budget['heap_gib_per_worker'])+'G',
                   '-Xms': '1G', '-Dfnit.pairhmm.audit=': paths['pair']}
        if budget['sw']:
            paths['sw'] = folder/'sw.private.jsonl'
            replace['-Dfudan.sw.stats='] = paths['sw']
        if budget['hc_mask']:
            paths['hc'] = folder/'hc_cuda.private.json'
            replace['-Dfudan.hc.report='] = paths['hc']
        argv = list(serial)
        for key, value in replace.items():
            old = _property(argv, key)
            argv[argv.index(key+old)] = key+str(value)
        argv[argv.index('-O')+1] = str(paths['gvcf'])
        argv[argv.index('--native-pair-hmm-threads')+1] = '1'
        argv += ['-L', interval['path']]
        argv[1:1] = ['-Duser.language=en', '-Duser.country=US', '-Duser.timezone=UTC']
        if budget.get('pipeline'):
            paths['pipeline'] = folder/'ordered_calls.private.json'
            argv.insert(1, '-Dfudan.hc.pipeline.audit=' + str(paths['pipeline']))
            argv.insert(1, '-Dfudan.hc.pipeline.lanes=' + str(budget['pipeline_lanes'][i]))
        # parallel_stage hides GPUs for CPU users. env execs the JVM in-place
        # under its own original PID/session and restores only the chosen UUID.
        commands.append(['/usr/bin/env', 'CUDA_VISIBLE_DEVICES='+uuid,
                         'FNIT_PAIRHMM_MAX_DEVICE_BYTES='+str(budget['pair_bytes']),
                         'FNIT_PAIRHMM_MAX_BATCH_PAIRS=2048', *argv])
        roles.append(paths)
    return commands, roles

def _metrics(roles, uuid, budget):
    """Validate each provider independently, including its zero-work close."""
    results = []
    for index, files in enumerate(roles):
        pair = gpu_evidence(files['pair'], uuid, budget['pair_bytes'])
        peak = pair['owned_peak_bytes']
        sw = extensions = None
        if budget['sw']:
            sw = read_stats(files['sw'])
            _check(sw['gpu_uuid'] == uuid and 0 < sw['device_workspace_bytes'] <= SW_MIB * MIB,
                   "Unexpected CUDA Smith-Waterman device or workspace")
            peak += sw['device_workspace_bytes']
        if budget['hc_mask']:
            extensions = hc_evidence(files['hc'], uuid, budget['hc_mask'])
            for maximum, item in zip(HC_MIB, extensions.values()):
                _check(item['peak_device_bytes'] <= maximum * MIB, "HC stage exceeded its reservation")
                peak += item['peak_device_bytes']
        _check(peak <= budget['pair_bytes'] + budget['extension_bytes'], "HC worker exceeded its budget")
        results.append(dict(worker=index, pairhmm=pair, smith_waterman=sw, haplotypecaller=extensions,
                            sum_of_explicit_peaks=peak))
        if budget.get('pipeline'):
            audit = files['pipeline']
            _check(0 < audit.stat().st_size <= 4096, "Missing HC pipeline audit")
            report = json.loads(audit.read_bytes())
            _check(isinstance(report, dict) and
                   set(report) == {'submitted','called','written','call_ns','write_ns','enqueue_ns',
                                   'prepared','reference_only','lanes','prepare_ns','reference_ns'} and
                   all(type(v) is int and v >= 0 for v in report.values()) and
                   report['lanes'] == budget['pipeline_lanes'][index] and
                   (report['lanes'] == 5 or report['reference_only'] == 0) and
                   report['prepared'] + report['reference_only'] == report['submitted'] and
                   report['submitted'] == report['called'] == report['written'],
                   "Incomplete ordered HC worker")
            results[-1]['pipeline'] = report
    _check(len(results) == budget['workers'] and sum(r['sum_of_explicit_peaks'] for r in results)
           <= budget['gpu_bytes'], "Incomplete or over-budget CUDA cohort")
    return results


def _aggregate(workers, manifest):
    pairs = [w['pairhmm'] for w in workers]
    providers = {p['native_provider'] for p in pairs if p['actual_gpu_work_verified']}
    _check(len(providers) <= 1, "PairHMM provider mismatch")
    pair = {k: sum(p[k] for p in pairs) for k in (
        'gpu_pairs', 'gpu_kernel_launches', 'cpu_double_fallback_pairs', 'gpu_double_fallback_pairs',
        'invalid_gpu_result_pairs', 'completed_contexts', 'idle_contexts', 'owned_peak_bytes')}
    pair.update(actual_gpu_work_verified=bool(providers), native_provider=next(iter(providers), None),
                driver_and_other_users_memory_included=False, audit_sha256=manifest['sha256'],
                audit_scope='independently_verified_worker_manifest', worker_count=len(workers),
                peaks_are_sum_of_worker_maxima=True)
    result = dict(pairhmm=pair)
    if 'pipeline' in workers[0]:
        result['pipeline'] = dict(workers=len(workers),
                                  ordered_regions=sum(w['pipeline']['written'] for w in workers))
    if workers[0]['smith_waterman'] is not None:
        parts = [w['smith_waterman'] for w in workers]
        sw = dict(parts[0])
        for k in ('instances', 'calls', 'gpu_calls', 'gpu_cells', 'cpu_fallback_calls', 'device_workspace_bytes'):
            sw[k] = sum(p[k] for p in parts)
        result['smith_waterman'] = sw
    if workers[0]['haplotypecaller'] is not None:
        parts = [w['haplotypecaller'] for w in workers]
        result['haplotypecaller'] = {name: {key: sum(p[name][key] for p in parts)
                                           for key in stage} for name, stage in parts[0].items()}
    return result


def _same_or_write(api, path, obj, *, committed):
    if path.exists():
        _check(path.is_file() and not path.is_symlink() and json.loads(path.read_text()) == obj,
               "Changed CUDA HC receipt: " + path.name)
    else:
        _check(not committed, "Missing CUDA HC receipt: " + path.name)
        api.atomic(path, obj)
    return api.bound(path)


def _input_binding(runner, api, path):
    # A fresh pipeline already hashed ApplyBQSR and its BAI. The guard itself
    # independently hashes every compressed BAM byte during its full CRC scan.
    current = api.identity(path)
    for event in reversed(runner.events):
        for item in event.get('outputs', ()):
            if item.get('path') == current['path']:
                _check(event['status'] == 'complete' and dict(current, sha256=item['sha256']) == item,
                       "HC input changed since its original production stage")
                return item
    return api.bound(path)


def _groups_plan(runner, requested, n):
    return plan(runner.cpuset, runner.budget / GIB, requested['gpu_bytes'], n,
                sw=requested['sw'], hc_mask=requested['hc_mask'], replay=requested['replay'],
                pipeline=requested.get('pipeline', False))


@hc._record_hc_failure
def run_multi(runner, api, serial, outputs, *, bam, reference, threads, plan,
              guard_assets, bgzip_binding, tabix_binding, gpu_uuid):
    """Run the planned active CUDA cohort, or return None for serial calling.

    Leave the caller's serial audit and environment untouched. The aggregate
    manifest binds the separate worker logs, including overlapping local
    context IDs which must never be concatenated as one PairHMM lifecycle.
    """
    if plan is None:
        return None
    start = time.monotonic()
    utc = api.stage_module._utc()
    _check(re.fullmatch(r'GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', gpu_uuid)
           and runner.env.get('CUDA_VISIBLE_DEVICES') == gpu_uuid, "Expected one bound GPU UUID")
    _check(plan == _groups_plan(runner, plan, plan['workers']) and threads == len(runner.cpuset),
           "CUDA HC budget differs from the admitted task")
    replay = plan['replay']
    dictionary = hc.read_dictionary(str(reference)+'.fai')
    if len(dictionary) < 2:
        _check(not replay, "Ordered HC replay requires multiple contigs")
        return None
    _check(guard_assets and bgzip_binding and tabix_binding, "Missing CUDA HC guard or BGZF/index tools")
    from .build_preprocessing_hc_guard import guard_scan_argv, verify_hc_guard_assets
    assets = verify_hc_guard_assets(guard_assets, conda_prefix=runner.prefix)
    if plan['hc_mask'] or replay:
        from ._preprocessing_cuda_train.build import GATK_SHA
        _check(assets['sha256']['gatkJar'] == GATK_SHA, "Unexpected base JAR for the HC overlay")
    _validate_argv(serial, outputs, bam, reference, threads, plan, assets)
    bam_record = _input_binding(runner, api, bam)
    index_record = _input_binding(runner, api, str(bam)+'.bai')
    fai = api.bound(str(reference)+'.fai')
    refdict = api.bound(Path(reference).with_suffix('.dict'))
    api.verify(bgzip_binding)
    api.verify(tabix_binding)
    state = runner.root/'stages/HaplotypeCaller_selection'
    state.mkdir(parents=True, exist_ok=True)
    stage = runner.root/'stages/HaplotypeCaller'
    receipt = stage/'complete.private.json'
    committed = receipt.is_file()
    _check(committed or not stage.exists(), "Incomplete CUDA HC stage preserved")
    if replay:
        # Never reconstruct a consumed plan when resuming an interrupted merge.
        if (runner.root/'stages/HaplotypeCaller_guard').exists():
            _check(all((state/name).is_file() for name in
                       ('cuda_original.private.json', 'cuda_request.private.json')),
                   "Missing pre-guard replay binding")
        if (runner.root/'stages/HaplotypeCaller_shards').exists():
            _check(all((state/name).is_file() for name in
                       ('cuda_guard.private.json', 'cuda_starts.private.bin',
                        'cuda_replay.private.json', 'cuda_decision.private.json')),
                   "Missing committed replay plan or selection")
    args = state/'cuda_original.private.json'
    signature = _same_or_write(api, args, serial, committed=committed)
    request = dict(command=signature, capacity=plan, bam=bam_record, bai=index_record, fai=fai,
                   reference_dictionary=refdict, bgzip=bgzip_binding, tabix=tabix_binding,
                   gpu_uuid=gpu_uuid, guard_build=assets['build_receipt_sha256'])
    request_record = _same_or_write(api, state/'cuda_request.private.json', request, committed=committed)
    guard_file = state/'cuda_guard.private.json'
    starts = state/'cuda_starts.private.bin' if replay else None
    guard_workers = min(plan['workers'], len(runner.cpuset))
    guard = guard_scan_argv(assets, bam=bam, fai=fai['path'], hc_command_json=args,
                            output_json=guard_file, conda_prefix=runner.prefix,
                            workers=guard_workers, replay_starts=starts)
    guard_outputs = [guard_file, starts] if replay else [guard_file]
    checked = runner.stage('HaplotypeCaller_guard', [guard], guard_outputs, 4)
    _check(checked.get('exit_codes') == [0] and guard_file.stat().st_size <= 64*MIB,
           "Incomplete mapped-start guard")
    cert = json.loads(guard_file.read_text())
    _check(cert.get('parallel_guard_workers') == guard_workers and
           cert.get('bai_sha256') == index_record['sha256'] and
           cert.get('bai_expected_records') == cert.get('raw_records') and
           cert.get('raw_records') == (cert.get('mapped_records_including_duplicates', -1)
                                       + cert.get('unmapped_records', -1)) and
           0 < cert.get('guard_reader_tasks', 0) <= min(guard_workers, cert.get('physical_spans', 0)),
           "Parallel BAM guard coverage or BAI binding mismatch")
    # Some JDK 8 UnixFileAttributes providers truncate times to microseconds.
    # Accept only that exact projection for the Java certificate. Keep the
    # nanosecond Python identity before and after and the full SHA unchanged.
    projected = dict(bam_record)
    java_identity = cert.get('bam_identity', {})
    for key in ('mtime_ns', 'ctime_ns'):
        if java_identity.get(key) == bam_record[key] // 1000 * 1000:
            projected[key] = bam_record[key] // 1000 * 1000
    rows = hc.guard_rows(cert, dictionary, expected_bam=projected, expected_fai_sha=fai['sha256'],
                         expected_command_sha=signature['sha256'], expected_jar_sha=assets['sha256']['gatkJar'])
    verify_hc_guard_assets(assets, conda_prefix=runner.prefix)
    guard_record = checked['outputs'][0]
    api.verify(guard_record)
    groups, risky = partition(rows, plan['workers'], replay=replay, pipeline=plan.get('pipeline', False))
    if not groups:
        _check(not committed, "Previously committed CUDA HC partition disappeared")
        return None
    budget = _groups_plan(runner, plan, len(groups))
    if budget.get('pipeline'):
        _place_pipeline(budget, rows, groups)
    root = runner.root/'files/hc_cuda_contigs'
    folders = [root/('worker_'+str(i)) for i in range(len(groups))]
    if replay and (runner.root/'stages/HaplotypeCaller_shards').exists():
        _check(all((p/'whole_contigs.interval_list').is_file() for p in folders),
               "Missing replay interval list")
    intervals = hc.write_interval_lists(groups, dictionary, refdict['path'], root, api)
    commands, roles = _worker_commands(serial, folders, intervals, budget, gpu_uuid)
    decision = dict(request=request_record, guard=guard_record, groups=groups, budget=budget,
                    ordered_sampler_contigs=risky, exact_filtered_starts_limit=50,
                    intervals=intervals, universal_rng_independence_proved=False)
    if replay:
        from ._preprocessing_hc_guard import replay as rng
        starts_record = checked['outputs'][1]
        _check(api.verify(starts_record) == starts.resolve(), "Wrong ordered start file")
        schedule_binding, schedule = rng.prepare(
            commands, roles, intervals, rows, groups, assets, guard_record, starts_record, cert,
            state/'cuda_replay.private.json',
            lambda path, obj: _same_or_write(api, path, obj, committed=committed))
        decision.update(ordered_replay=schedule_binding, filtered_starts=starts_record,
                        group_costs=[sum(rows[i]['length'] + hc.READ_COST_BASES *
                                         rows[i]['exact_original_filter_passing']
                                         for i in range(t['lo'], t['hi']+1)) for t in schedule])
    selected = _same_or_write(api, state/'cuda_decision.private.json', decision, committed=committed)
    for item in (bam_record, index_record, fai, refdict):
        _check(api.identity(item['path']) == {k: v for k, v in item.items() if k != 'sha256'},
               "CUDA HC input changed after the guard")
    flat = [p for bundle in roles for p in bundle.values()]
    if not (runner.root/'stages/HaplotypeCaller_shards').exists():
        _check(not any(p.exists() or p.is_symlink() for p in flat), "Existing worker output")
    parallel = hc.parallel_stage(runner, api, 'HaplotypeCaller_shards', commands, flat, budget)
    hc.successful_waits(parallel['actual_waits'], len(groups))
    bindings = {b['path']: b for b in parallel['outputs']}
    _check(len(bindings) == len(flat), "Duplicated worker artifact")
    shards = [r['gvcf'] for r in roles]
    gvcfs = [bindings[str(f.resolve())] for f in shards]
    for item in intervals:
        api.verify(item)
    workers = _metrics(roles, gpu_uuid, budget)
    for files, row in zip(roles, workers):
        row['bindings'] = {k: bindings[str(p.resolve())] for k, p in files.items()}
        for role, value in row['bindings'].items():
            if role != 'gvcf':
                api.verify(value)
        _check(row['pairhmm']['audit_sha256'] == row['bindings']['pair']['sha256'],
               "Provider audit changed during CUDA HC validation")
    if replay:
        if (state/'cuda_merge.private.json').exists():
            _check((state/'cuda_workers.private.json').is_file(),
                   "Missing pre-merge evidence for ordered replay")
        for record in (guard_record, starts_record, selected, request_record, signature):
            api.verify(record)
        verify_hc_guard_assets(assets, conda_prefix=runner.prefix)
        for item in (bam_record, index_record, fai, refdict):
            _check(api.identity(item['path']) == {k: v for k, v in item.items() if k != 'sha256'},
                   "Ordered HC input changed before merge")
        replay_evidence = rng.verify(api, workers, schedule, schedule_binding)
    proof = _same_or_write(api, state/'cuda_workers.private.json',
                           dict(selection=selected, workers=workers), committed=committed)
    stats = _aggregate(workers, proof)
    if replay:
        stats['replay'] = replay_evidence
    merge_file = state/'cuda_merge.private.json'
    final = Path(outputs[0])
    plain = Path(str(final)[:-3])
    if replay:
        from . import _preprocessing_hc_stream as stream
        _check(merge_file.exists() or not committed, "Missing CUDA HC merge receipt")
        merged = stream.stage(runner, api, shards, groups, dictionary, final,
                              output_bindings=gvcfs, interval_arguments=[v['path'] for v in intervals],
                              cuda_overlay=bool(budget['hc_mask']), threads=min(16,len(runner.cpuset)))
        merged.update(selection=selected, shard_output_bindings=gvcfs)
        _same_or_write(api, merge_file, merged, committed=committed)
    elif merge_file.exists():
        merged = json.loads(merge_file.read_text())
        _check(merged['selection'] == selected and merged['shard_output_bindings'] == gvcfs and
               api.verify(merged['plain_output']) == plain.resolve(), "Merged CUDA HC inputs changed")
    else:
        _check(not committed, "Missing CUDA HC merge receipt")
        merged = hc.merge_shards(shards, groups, dictionary, plain, api=api, output_bindings=gvcfs,
                                 interval_arguments=[v['path'] for v in intervals],
                                 tick=lambda: hc.monitor(runner, api, [], 1), worker_limit=MAX_WORKERS,
                                 cuda_overlay=bool(budget['hc_mask']),
                                 ordered_prefix=runner.prefix if replay else None)
        merged.update(selection=selected, shard_output_bindings=gvcfs, plain_output=api.bound(plain))
        api.atomic(merge_file, merged)
    if replay:
        from . import _preprocessing_hc_index as index
        verification = index.stage(runner, api, final, merged, groups, dictionary, tabix_binding)
    else:
        verification = hc.compress_index_readback(
            runner, api, plain, final, merged['decoded_sha256'], merged['observed_contigs'],
            bgzip_binding=bgzip_binding, tabix_binding=tabix_binding, dictionary=dictionary,
            bgzip_threads=min(16, max(1, len(runner.cpuset)-1)))
    for item in (bam_record, index_record, fai, refdict):
        _check(api.identity(item['path']) == {k: v for k, v in item.items() if k != 'sha256'},
               "CUDA HC input changed during execution")
    stages = ['HaplotypeCaller_'+suffix for suffix in
              ('guard', 'shards', 'bgzip', 'tabix', 'index_names', 'index_full_readback')]
    stage_records = []
    for name in stages:
        f = runner.root/'stages'/name/'complete.private.json'
        record = json.loads(f.read_text())
        hc._verify_completed_journal(runner, record)
        stage_records.append(api.bound(f))
    event = dict(stage='HaplotypeCaller', status='complete', execution='cuda_whole_contigs',
                 is_aggregate_stage=True, aggregates_stage_bindings=stage_records,
                 aggregate_and_constituent_wall_times_must_not_be_added=True,
                 declared_no_additional_process_launch=True, commands=commands,
                 request=request_record, decision=selected, guard_receipt=guard_record,
                 worker_metrics=proof, merge=api.bound(merge_file), verification=verification,
                 actual_waits=parallel['actual_waits'], exit_codes=parallel['exit_codes'],
                 outputs=[verification['gvcf'], verification['tbi']],
                 separate_cuda_JVMs=len(groups), peak_sampled_pss_bytes=parallel['peak_sampled_pss_bytes'],
                 complete_worker_evidence=stats,
                 sum_of_explicit_peaks=sum(w['sum_of_explicit_peaks'] for w in workers))
    if committed:
        saved = json.loads(receipt.read_text())
        _check(all(saved.get(k) == v for k, v in event.items()), "CUDA HC aggregate receipt changed")
        hc._verify_completed_journal(runner, saved)
        event = saved
    else:
        stage.mkdir()
        event.update(started_utc=utc, completed_utc=api.stage_module._utc(), wall_seconds=time.monotonic()-start)
        api.atomic(receipt, event)
        hc._append_completed_journal(runner, event)
    runner.events.append(event)
    return dict(used_parallel=True, event=event, resumed_committed_stage=committed, **stats)
