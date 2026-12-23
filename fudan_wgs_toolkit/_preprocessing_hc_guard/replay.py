"""Opt-in replay of the locked HC positional sampler, whole dictionary only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import struct

from .. import _preprocessing_hc_parallel as hc
from ..build_preprocessing_hc_guard import REPLAY_MAIN


def _check(value, reason):
    hc.need(value, reason, hc.BindingError)


def contiguous(names, cost, workers, *, balance_indivisible=False):
    """Minimize the heaviest contiguous group for positive additive work.

    When a long unsplittable contig sets the optimum, several different
    partitions have the same worst load. For the pipelined traversal also
    minimize the largest *multi-contig* group. A contig above the candidate
    limit must occupy a worker alone. Every other group obeys the limit.
    Hence the worst load stays max(largest contig, optimal limit), but
    smaller chromosomes need not be packed up to the size of the largest.
    """
    names = list(names)
    weights = [cost[k] for k in names]
    n = min(len(names), workers)
    _check(n >= 2 and min(weights) > 0, "Replay needs at least two complete contigs")
    lower, upper = (min(weights) if balance_indivisible else max(weights)), sum(weights)
    while lower < upper:
        limit = (lower + upper) // 2
        groups, load = 1, 0
        for weight in weights:
            if load and load + weight > limit:
                groups += 1
                load = 0
            load += weight
        if groups <= n:
            upper = limit
        else:
            lower = limit + 1
    result, group, load = [], [], 0
    for i, weight in enumerate(weights):
        # Split early only when every remaining worker needs one last contig.
        if group and (load + weight > upper or len(names) - i == n - len(result) - 1):
            result.append(group)
            group, load = [], 0
        group.append(names[i])
        load += weight
    result.append(group)
    _check(len(result) == n and all(result) and [k for g in result for k in g] == names,
           "Replay partition lost whole-contig order")
    return result


def _expected(rows, groups, starts, cert):
    """Independent java.util.Random oracle, including bounded-int rejection.

    All starts and draw words use big-endian 32-bit integers. Hash the trace
    without ever persisting selected reads or keeping a per-draw table.
    """
    count = cert.get('replay_starts')
    draws = cert.get('replay_draws')
    _check(type(count) is int and 0 <= count <= 1 << 22 and type(draws) is int and draws >= 0
           and starts['sha256'] == cert.get('replay_sha256') and starts['size'] == 8 + 12*count,
           "Missing or changed filtered-start plan")
    _check([c for g in groups for c in g] == [r['contig'] for r in rows] and all(groups),
           "Replay requires the full ordered reference dictionary")
    result = []
    mask, multiplier = (1 << 48) - 1, 0x5DEECE66D
    state = 47382911 ^ multiplier
    word = struct.Struct('>IIII').pack
    prefix = 0
    lo = 0
    with Path(starts['path']).open('rb') as stream:
        _check(stream.read(8) == b'FHC50v1\n', "Unexpected ordered sampler format")
        for group in groups:
            hi = lo + len(group) - 1
            trace, calls = hashlib.sha256(), 0
            for ref in range(lo, hi + 1):
                row = rows[ref]
                passed = row['exact_original_filter_passing']
                previous = max_depth = used = 0
                for _ in range(row['exact_filter_passing_starts_over_50']):
                    key, pos, depth = struct.unpack('>III', stream.read(12))
                    used += depth
                    peak = row['max_exact_filter_passing_at_alignment_start']
                    _check(key == ref and previous < pos <= row['length'] and
                           50 < depth <= peak and depth < 2**31 - 1 and used <= passed,
                           "Invalid contig, order or depth in filtered-start plan")
                    previous = pos
                    max_depth = max(max_depth, depth)
                    calls += depth - 50
                    for bound in range(51, depth + 1):
                        while True:
                            state = (state * multiplier + 11) & mask
                            bits = state >> 17
                            if bound & (bound-1) == 0:
                                value = (bits * bound) >> 31
                                break
                            value = bits % bound
                            if bits - value + bound - 1 < 1 << 31:
                                break
                        trace.update(word(ref, pos, bound, value))
                _check(not used or max_depth == row['max_exact_filter_passing_at_alignment_start'],
                       "Filtered-start peak changed")
            result.append(dict(lo=lo, hi=hi, prefix=prefix, calls=calls, trace=trace.hexdigest()))
            prefix += calls
            lo = hi + 1
        _check(not stream.read(1) and prefix == draws,
               "Unconsumed sampler starts or inconsistent call count")
    return result


def prepare(commands, roles, intervals, rows, groups, assets, guard, starts, cert,
            plan_path, receipt):
    """Bind argv and exact interval files before starting any worker."""
    workers = _expected(rows, groups, starts, cert)
    adapter = assets['adapterJar']
    _check(':' not in adapter and '=' not in adapter, "Unsupported Java agent path")
    for i, task in enumerate(workers):
        command = commands[i]
        java = command.index('-cp')
        _check(command[java+2] == 'org.broadinstitute.hellbender.Main' and
               command[java+3] == 'HaplotypeCaller' and
               command[-2:] == ['-L', intervals[i]['path']] and
               not any(t.startswith(('-javaagent:', '-agentlib:', '-agentpath:', '-Xbootclasspath'))
                       for t in command[:java]), "Unexpected HC replay command")
        roles[i]['rng'] = roles[i]['gvcf'].parent/'rng.private.json'
        # /usr/bin/env, GPU UUID, workspace budget and batch bound precede java.
        _check(Path(command[4]).resolve() == Path(assets['java']).resolve(),
               "Unexpected Java launcher")
        task.update(interval=intervals[i], output=str(roles[i]['rng']),
                    argv=command[java+3:], jvm=['-javaagent:'+adapter, *command[5:java]],
                    classpath=adapter+':'+command[java+1])
    spec = dict(guard=guard, starts=starts, gatk=assets['gatkJar'], adapter=adapter,
                build=assets['build_receipt_sha256'], workers=workers,
                dictionary=[[r['contig'], r['length']] for r in rows])
    binding = receipt(plan_path, spec)
    for i, task in enumerate(workers):
        commands[i] = [*commands[i][:5], *task['jvm'], '-cp', task['classpath'], REPLAY_MAIN,
                       binding['path'], binding['sha256'], str(i), *task['argv']]
    return binding, workers


def verify(api, workers, schedule, binding):
    """Require exact replay traces, chained JVM states and a closed plan."""
    api.verify(binding)
    initial = previous = None
    _check(len(workers) == len(schedule) >= 2, "Missing ordered HC replay worker")
    for i, (worker, task) in enumerate(zip(workers, schedule)):
        record = worker['bindings']['rng']
        _check(record['size'] <= 8192 and record['path'] == task['output'],
               "Wrong RNG audit file")
        value = json.loads(api.verify(record).read_text())
        _check(type(value) is dict and all(
            type(value.get(k)) is str and re.fullmatch('[0-9a-f]{64}', value[k])
            for k in ('initial', 'begin', 'end')), "Invalid serialized RNG state digest")
        if i == 0:
            initial = previous = value['initial']
        expected = dict(plan=binding['sha256'], worker=i, lo=task['lo'], hi=task['hi'],
                        prefix=task['prefix'], initial=initial, begin=previous,
                        expected_end=value['end'], end=value['end'], trace=task['trace'],
                        calls=task['calls'], getters=task['calls'], resets=0, draw_sites=1,
                        get_sites=1, reset_sites=1, verified=True)
        _check(value == expected and all(type(value[k]) is type(v) for k, v in expected.items())
               and (task['calls'] != 0 or previous == value['end']),
               "HC draw order, observer coverage or RNG state mismatch")
        api.verify(record)
        worker['replay'] = expected
        previous = value['end']
    return dict(verified=True, starts_plan=binding, total_draws=sum(w['calls'] for w in schedule),
                initial=initial, end=previous)
