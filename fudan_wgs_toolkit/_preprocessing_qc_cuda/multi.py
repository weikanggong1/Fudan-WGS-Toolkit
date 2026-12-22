"""Aggregate CUDA counts into Picard 2.25.0 alignment and insert-size metrics.

Only aggregate counts and sparse histograms cross back to the host. The
installed GATK JAR supplies adapter defaults and the two plotting scripts.
The adapter helper does not open a BAM, FASTA or any other sample file.
"""
from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
from collections import Counter
from decimal import Decimal, ROUND_HALF_DOWN
from pathlib import Path
from zipfile import ZipFile


def _jar(home):
    jars = list(Path(home).glob("share/gatk4-4.2.0.0-*/gatk-package-4.2.0.0-local.jar"))
    if len(jars) != 1:
        raise RuntimeError("Expected a unique GATK 4.2.0.0 package")
    return jars[0]


def adapters(conda_prefix: Path) -> str:
    """Read the adapter list for this runtime, without redistributing it."""
    home = Path(conda_prefix)
    jar = _jar(home)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp, "AdapterDefaults.java")
        src.write_text("""
import picard.analysis.AdapterUtility;
public final class AdapterDefaults {
    public static void main(String[] args) {
        System.out.print(String.join(",", AdapterUtility.DEFAULT_ADAPTER_SEQUENCE));
    }
}
""", encoding="ascii")
        subprocess.run([home / "bin/javac", "-proc:none", "-cp", jar, src], check=True)
        result = subprocess.check_output([home / "bin/java", "-Xmx256m", "-XX:ActiveProcessorCount=2",
                                          "-cp", tmp + os.pathsep + str(jar), "AdapterDefaults"],
                                         text=True)
    if not re.fullmatch(r"[ACGTN]{16,512}(?:,[ACGTN]{16,512}){5}", result):
        raise ValueError("Unexpected Picard adapter defaults")
    return result


_ALIGNMENT = """CATEGORY TOTAL_READS PF_READS PCT_PF_READS PF_NOISE_READS PF_READS_ALIGNED
PCT_PF_READS_ALIGNED PF_ALIGNED_BASES PF_HQ_ALIGNED_READS PF_HQ_ALIGNED_BASES
PF_HQ_ALIGNED_Q20_BASES PF_HQ_MEDIAN_MISMATCHES PF_MISMATCH_RATE PF_HQ_ERROR_RATE
PF_INDEL_RATE MEAN_READ_LENGTH READS_ALIGNED_IN_PAIRS PCT_READS_ALIGNED_IN_PAIRS
PF_READS_IMPROPER_PAIRS PCT_PF_READS_IMPROPER_PAIRS BAD_CYCLES STRAND_BALANCE
PCT_CHIMERAS PCT_ADAPTER PCT_SOFTCLIP PCT_HARDCLIP AVG_POS_3PRIME_SOFTCLIP_LENGTH""".split()
_PERCENT = (10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99)
_INSERT = """MEDIAN_INSERT_SIZE MODE_INSERT_SIZE MEDIAN_ABSOLUTE_DEVIATION MIN_INSERT_SIZE
MAX_INSERT_SIZE MEAN_INSERT_SIZE STANDARD_DEVIATION READ_PAIRS PAIR_ORIENTATION""".split()
_INSERT += [f"WIDTH_OF_{p}_PERCENT" for p in _PERCENT]
_GROUPS = ["SAMPLE", "LIBRARY", "READ_GROUP"]
_ORIENTATIONS = ("FR", "RF", "TANDEM")


def _median(counts):
    """Median of values represented as a frequency table, including even N."""
    n = sum(counts.values())
    if not n:
        return 0
    seen = 0
    first = None
    for value in sorted(counts):
        seen += counts[value]
        if first is None and seen >= (n+1)//2:
            first = value
        if seen > n//2:
            return (first + value) / 2
    raise ValueError("Invalid frequency table")


def _insert_summary(counts, orientation):
    # Discard the far tail only for drawing the plot and estimating mean
    # and sample SD. Widths are based on all pairs, measured in integer bins
    # about floor(median), including unoccupied bins. No scan to max(TLEN).
    n = sum(counts.values())
    med = _median(counts)
    mode = min(counts, key=lambda k: (-counts[k], k))
    deviations = Counter()
    radii = Counter()
    for k, v in counts.items():
        deviations[abs(k-med)] += v
        radii[abs(k-int(med))] += v
    mad = _median(deviations)
    widths = []
    seen = 0
    for d in sorted(radii):
        seen += radii[d]
        while len(widths) < len(_PERCENT) and seen * 100 >= n * _PERCENT[len(widths)]:
            widths.append(2*d + 1)
        if len(widths) == len(_PERCENT):
            break
    cap = int(med + 10 * mad)
    kept = {k: counts[k] for k in sorted(counts) if k <= cap}
    m = sum(kept.values())
    mean = sum(k*v for k, v in kept.items()) / m
    squares = sum(v*(k-mean)**2 for k, v in kept.items())
    sd = math.sqrt(squares/(m-1)) if m > 1 else math.nan
    return [med, mode, mad, min(counts), max(counts), mean, sd, n, orientation, *widths], kept


def _ratio(x, y):
    return x/y if y else 0


def _alignment_summary(label, counts, hist, bad_cycles):
    (total, pf, noise, mapped, bases, hq, hq_bases, q20, mm, hq_mm,
     indels, both, improper, forward, chim, tested, adapters_n, soft,
     hard, end_soft, end_reads) = counts
    size = sum(k*v for k, v in hist[0].items())
    return [label, total, pf, _ratio(pf, total), noise, mapped, _ratio(mapped, pf),
            bases, hq, hq_bases, q20, _median(hist[2]), _ratio(mm, bases),
            _ratio(hq_mm, hq_bases), _ratio(indels, bases), _ratio(size, pf),
            both, _ratio(both, mapped), improper, _ratio(improper, mapped),
            bad_cycles, _ratio(forward, mapped), _ratio(chim, tested),
            adapters_n / pf if pf else (math.nan if total else 0),
            _ratio(soft, size), _ratio(hard, size), _ratio(end_soft, end_reads)]


def _parse(path):
    counts = [None] * 3
    hist = [[Counter() for _ in range(4)] for _ in range(3)]
    inserts = [Counter() for _ in range(3)]
    ended = False
    with path.open(encoding="ascii") as f:
        for line in f:
            if line == "END\n":
                ended = not f.read(1)
                break
            code, *fields = line.split()
            group, *values = map(int, fields)
            if not 0 <= group < 3 or any(x < 0 or x >= 2**63 for x in values):
                raise ValueError("Invalid GPU metrics counter")
            if code == "C" and len(values) == 21 and counts[group] is None:
                counts[group] = values
            elif code == "H" and len(values) == 5 and values[0] < 65536:
                for table, value in zip(hist[group], values[1:]):
                    if value:
                        table[values[0]] += value
            elif code == "I" and len(values) == 2 and 0 < values[0] < 2**31 and values[1]:
                inserts[group][values[0]] += values[1]
            else:
                raise ValueError("Unknown or malformed GPU metrics record")
    if not ended or None in counts:
        raise ValueError("Truncated GPU metrics")
    for c, (lengths, aligned, mismatch, _) in zip(counts, hist):
        if not (c[0] >= c[1] >= c[3] >= c[5] and c[4] >= c[6] >= c[7]
                and c[8] >= c[9] and sum(lengths.values()) == sum(aligned.values()) == c[1]
                and sum(mismatch.values()) == c[3]
                and sum(x*n for x, n in mismatch.items()) == c[9]):
            raise ValueError("Inconsistent GPU alignment counters")
    if sum(map(len, inserts)) == 0:
        raise ValueError("No eligible non-duplicate pairs for insert-size metrics")
    return counts, hist, inserts


def _tables(counts, hist, inserts):
    bad = [sum(5*v >= 4*c[0] for v in h[3].values()) for c, h in zip(counts, hist)]
    align_rows, align_bins = [], {}
    if counts[0][0]:
        for g, name in enumerate(("FIRST_OF_PAIR", "SECOND_OF_PAIR")):
            align_rows.append(_alignment_summary(name, counts[g], hist[g], bad[g]))
        pair = [a+b for a, b in zip(counts[0], counts[1])]
        ph = [a+b for a, b in zip(hist[0], hist[1])]
        align_rows.append(_alignment_summary("PAIR", pair, ph, bad[0]+bad[1]))
        align_bins["PAIRED_TOTAL_LENGTH_COUNT"] = ph[0]
        align_bins["PAIRED_ALIGNED_LENGTH_COUNT"] = ph[1]
    if counts[2][0] or not counts[0][0]:
        align_rows.append(_alignment_summary("UNPAIRED", counts[2], hist[2], bad[2]))
        align_bins["UNPAIRED_TOTAL_LENGTH_COUNT"] = hist[2][0]
        align_bins["UNPAIRED_ALIGNED_LENGTH_COUNT"] = hist[2][1]

    insert_rows, insert_bins = [], {}
    # Picard's default is the Java float value 0.05f, widened to double.
    cutoff = sum(sum(d.values()) for d in inserts) * 0.05000000074505806
    for kind, sizes in zip(_ORIENTATIONS, inserts):
        if sum(sizes.values()) >= cutoff:
            row, bins = _insert_summary(sizes, kind)
            insert_rows.append(row)
            insert_bins["All_Reads." + kind.lower() + "_count"] = bins
    return (align_rows, align_bins), (insert_rows, insert_bins)


def _number(value):
    if not isinstance(value, float):
        return str(value)
    if not math.isfinite(value):
        return "?"
    rounded = Decimal.from_float(value).quantize(Decimal("0.000001"), rounding=ROUND_HALF_DOWN)
    return format(rounded, "f").rstrip("0").rstrip(".")


def _write(path, kind, keys, label, rows, bins):
    bins = {k: h for k, h in bins.items() if h}
    if not rows or not bins:
        raise ValueError("Missing required QC summary or histogram")
    with path.open("w", encoding="ascii", newline="\n") as out:
        print("## htsjdk.samtools.metrics.StringHeader", file=out)
        print("# Fudan WGS CUDA metrics\n", file=out)
        print("## METRICS CLASS\tpicard.analysis." + kind, file=out)
        print("\t".join(keys + _GROUPS), file=out)
        for row in rows:
            if len(row) != len(keys):
                raise ValueError("Invalid metrics row")
            print("\t".join(map(_number, row)) + "\t\t\t", file=out)
        print("\n## HISTOGRAM\tjava.lang.Integer", file=out)
        print("\t".join([label, *bins]), file=out)
        for key in sorted(set().union(*bins.values())):
            print("\t".join(map(str, [key, *(h.get(key, 0) for h in bins.values())])), file=out)
        print(file=out)


def finalize(prefix: Path, output: Path, conda_prefix: Path) -> None:
    """Write two all-reads metrics tables and PDF plots from the CUDA counters."""
    alignment, inserts = _tables(*_parse(Path(str(prefix) + ".multi.counts")))
    home = Path(conda_prefix)
    specs = [
        ("alignment_summary_metrics", "AlignmentSummaryMetrics", _ALIGNMENT, "READ_LENGTH",
         alignment, "readLengthDistribution", "read_length_histogram.pdf"),
        ("insert_size_metrics", "InsertSizeMetrics", _INSERT, "insert_size",
         inserts, "insertSizeHistogram", "insert_size_histogram.pdf"),
    ]
    with tempfile.TemporaryDirectory(dir=Path(output).parent) as tmp, ZipFile(_jar(home)) as jar:
        artifacts = []
        for suffix, kind, names, label, table, resource, pdf in specs:
            metrics = Path(tmp, suffix)
            _write(metrics, kind, names, label, *table)
            chart = Path(tmp, pdf)
            # Run only the bundled plotting code from the pinned installation.
            r = jar.read("picard/analysis/" + resource + ".R")
            subprocess.run([home / "bin/Rscript", "--vanilla", "-", metrics, chart,
                            "recalibrated.bam"], check=True, input=r, stdout=subprocess.DEVNULL)
            if not chart.is_file() or chart.stat().st_size < 5 or chart.read_bytes()[:5] != b"%PDF-":
                raise RuntimeError("Invalid QC histogram PDF")
            artifacts.extend([metrics, chart])
        for src in artifacts:
            os.replace(src, Path(str(output) + "." + src.name))
