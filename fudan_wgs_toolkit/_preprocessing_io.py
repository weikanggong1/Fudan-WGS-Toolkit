"""Streaming single-sample VCF/BED validation; no phenotype or annotation creation."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import re
from concurrent.futures import ThreadPoolExecutor


_AUTOSOMES = frozenset(map(str, range(1, 23)))
_BED_HEADER = b'\x6c\x1b\x01'
_GT_TO_BED = {
    '.': 1, './.': 1, '.|.': 1,
    '0/0': 3, '0|0': 3, '1/1': 0, '1|1': 0,
    '0/1': 2, '1/0': 2, '0|1': 2, '1|0': 2,
}
_BLOCK = 65536


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 2**20), b''):
            result.update(chunk)
    return result.hexdigest()


def identity(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    if not path.is_file():
        raise ValueError('Expected a regular file')
    return dict(path=str(path), device=stat.st_dev, inode=stat.st_ino,
                size=stat.st_size, mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns)


def bound(path):
    before = identity(path)
    result = dict(before, sha256=digest(path))
    if identity(path) != before:
        raise RuntimeError('File changed during hashing')
    return result


def bind_outputs(paths, cpus):
    """Hash two independent large outputs together, retaining their original order."""
    paths = list(paths)
    if cpus < 2 or sum(Path(p).stat().st_size >= 1024 ** 2 for p in paths) < 2:
        return [bound(p) for p in paths]
    # All hashing workers exit before the next stage can fork an external tool.
    with ThreadPoolExecutor(max_workers=2) as workers:
        return list(workers.map(bound, paths))


def atomic(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.writing.' + str(os.getpid()))
    with tmp.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(tmp, path)


def vcf_oracle(vcf, sample_id, output_dir, *, gpu_uuid=None, conda_prefix=None,
               gpu_memory_limit_gib=2):
    """One bounded VCF scan, independent of PLINK, writing the expected BED axis.

    BED stores hard diploid genotypes, not phase or INFO/FORMAT quality fields.
    The complete VCF is retained. Only autosomes enter Toolkit's PLINK input.
    """
    if gpu_uuid is not None:
        from ._preprocessing_vcf_cuda import scan
        return scan(vcf, sample_id, output_dir, gpu_uuid=gpu_uuid, conda_prefix=conda_prefix,
                    gpu_memory_limit_gib=gpu_memory_limit_gib)
    target = Path(output_dir)
    target.mkdir()
    counts, excluded = {}, {}
    previous_chrom = None
    seen_chroms, seen_alleles = set(), set()
    previous_pos = -1
    maximum_allele_length=1
    samples = None
    with gzip.open(vcf, 'rt') as src, (target/'axis.tsv').open('w') as axis, (target/'expected.bed').open('wb') as bed:
        bed.write(_BED_HEADER)
        calls = bytearray()
        for line in src:
            if line.startswith('##'):
                continue
            if line.startswith('#CHROM\t'):
                if samples is not None:
                    raise ValueError('Duplicate VCF sample header')
                samples = line.rstrip('\r\n').split('\t')[9:]
                if samples != [sample_id]:
                    raise ValueError('VCF must contain exactly the requested single sample')
                continue
            if line.startswith('#'):
                continue
            values = line.rstrip('\r\n').split('\t')
            if samples is None or len(values) != 10:
                raise ValueError('Malformed single-sample VCF')
            chrom = values[0][3:] if values[0].startswith('chr') else values[0]
            if chrom not in _AUTOSOMES:
                excluded[values[0]] = excluded.get(values[0], 0) + 1
                continue
            pos, ref, alt = int(values[1]), values[3], values[4]
            if pos < 1 or not re.fullmatch('[ACGTNacgtn]+', ref) or not alt or alt=='.' or ',' in alt or re.search(r'\s',alt) or ref == alt:
                raise ValueError('BED requires normalized biallelic alleles; VCF is retained')
            maximum_allele_length=max(maximum_allele_length,len(ref),len(alt))
            if chrom != previous_chrom:
                if chrom in seen_chroms:
                    raise ValueError('Non-contiguous VCF chromosome order')
                seen_chroms.add(chrom)
                previous_chrom, previous_pos = chrom, -1
                seen_alleles.clear()
            if pos < previous_pos:
                raise ValueError('VCF positions must be ordered')
            if pos != previous_pos:
                seen_alleles.clear()
            if (ref, alt) in seen_alleles:
                raise ValueError('Duplicate variant identity')
            previous_pos = pos; seen_alleles.add((ref, alt))
            keys, fields = values[8].split(':'), values[9].split(':')
            if keys.count('GT') != 1 or keys.index('GT') >= len(fields):
                raise ValueError('Missing hard-call GT')
            gt = fields[keys.index('GT')]
            code = _GT_TO_BED.get(gt)
            if code is None:
                raise ValueError('Partial, haploid or non-biallelic GT cannot be silently coerced')
            calls.append(code)  # One subject; high six bits are zero padding.
            if len(calls) == _BLOCK:
                bed.write(calls)
                calls.clear()
            axis.write('\t'.join((chrom, str(pos), ref, alt)) + '\n')
            counts[chrom] = counts.get(chrom, 0) + 1
        bed.write(calls)
    if samples is None:
        raise ValueError('Missing VCF sample header')
    return dict(chromosome_counts=counts, excluded_non_autosomal_records=excluded,
                variants=sum(counts.values()), samples=1,maximum_allele_length=maximum_allele_length,
                retained='hard diploid GT, missing state, CHR/POS/REF/ALT and order',
                not_encoded_in_bed=['phase', 'INFO', 'QUAL', 'FILTER', 'FORMAT fields other than GT'])


def verify_and_split_plink(prefix, oracle_dir, output_dir, sample_id, counts):
    """Full readback plus bounded chromosome partition; no 22 repeated VCF scans."""
    prefix, oracle_dir, output_dir = Path(prefix), Path(oracle_dir), Path(output_dir)
    fam = Path(str(prefix)+'.fam').read_text().splitlines()
    if len(fam) != 1 or len(fam[0].split()) != 6 or fam[0].split()[:2] != [sample_id, sample_id]:
        raise ValueError('PLINK FID/IID differ from the true sample ID')
    if any(c not in _AUTOSOMES or type(n) is not int or n <= 0 for c, n in counts.items()):
        raise ValueError('Invalid chromosome counts')
    output_dir.mkdir()
    rows = 0
    seen = set()
    with (Path(str(prefix)+'.bed').open('rb') as bed,
          (oracle_dir/'expected.bed').open('rb') as expected,
          Path(str(prefix)+'.bim').open() as bim, (oracle_dir/'axis.tsv').open() as axis):
        if bed.read(3) != _BED_HEADER or expected.read(3) != _BED_HEADER:
            raise ValueError('Invalid variant-major BED header')
        while rows < sum(counts.values()):
            first = axis.readline()
            chrom = first.partition('\t')[0]
            if chrom not in counts or chrom in seen:
                raise ValueError('Unexpected or repeated PLINK chromosome')
            seen.add(chrom)
            chunk = output_dir / ('chr' + chrom)
            chunk.with_suffix('.fam').write_text(fam[0] + '\n')
            with chunk.with_suffix('.bed').open('xb') as bh, chunk.with_suffix('.bim').open('x') as mh:
                bh.write(_BED_HEADER)
                for start in range(0, counts[chrom], _BLOCK):
                    width = min(_BLOCK, counts[chrom] - start)
                    calls = bed.read(width)
                    if len(calls) != width or calls != expected.read(width):
                        raise ValueError('PLINK hard call or BED padding changed')
                    bh.write(calls)
                for i in range(counts[chrom]):
                    fields = (first if i == 0 else axis.readline()).rstrip('\n').split('\t')
                    if len(fields) != 4 or fields[0] != chrom:
                        raise ValueError('VCF axis does not match chromosome counts')
                    _, pos, ref, alt = fields
                    row = bim.readline().split()
                    if (len(row) != 6 or row[0] != chrom or row[1] != ':'.join(fields)
                            or row[3] != pos or row[4] != alt or row[5] != ref):
                        raise ValueError('PLINK allele direction, order or variant identity changed')
                    mh.write('\t'.join(row) + '\n')
                rows += counts[chrom]
        if bed.read(1) or expected.read(1) or bim.readline() or axis.readline() or seen != set(counts):
            raise ValueError('PLINK omitted or duplicated records')
    return dict(all_hard_calls_verified=True, variants=rows,
                chromosome_counts=counts,
                files=[bound(path) for path in sorted(output_dir.iterdir())])
