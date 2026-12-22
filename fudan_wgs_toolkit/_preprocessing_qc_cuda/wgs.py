"""Finish GPU coverage counts with Picard's own statistical estimator.

Only aggregate counts leave the CUDA engine. Java never opens the BAM or
reference. Use the pinned estimator and formatter because the theoretical
heterozygote sensitivity depends on implementation-specific random draws.
"""
from pathlib import Path
import os
import subprocess
import tempfile


_SUMMARY = r"""
import htsjdk.samtools.SAMFileHeader;
import htsjdk.samtools.metrics.MetricsFile;
import htsjdk.samtools.util.Histogram;
import htsjdk.samtools.util.IntervalList;
import picard.analysis.CollectWgsMetrics;
import picard.analysis.WgsMetrics;
import java.io.File;
import java.util.Scanner;

public final class SummarizeDepth extends CollectWgsMetrics {
    private static Histogram<Integer> histogram(Scanner in, int n, String key, String label) {
        Histogram<Integer> h = new Histogram<>(key, label);
        for (int i=0; i<n; ++i) h.increment(i, in.nextLong());
        return h;
    }

    private void summarize(Scanner in, File output) {
        if (COVERAGE_CAP != 250 || SAMPLE_SIZE != 10000)
            throw new IllegalStateException("Unexpected Picard defaults");
        Histogram<Integer> hq = histogram(in, 251, "coverage", "high_quality_coverage_count");
        Histogram<Integer> raw = histogram(in, 251, "coverage", "unfiltered_coverage_count");
        Histogram<Integer> qual = histogram(in, 127, "baseq", "unfiltered_baseq_count");
        double[] excluded = new double[7];
        double total = hq.getSum();
        for (int i=0; i<excluded.length; ++i) total += (excluded[i]=in.nextLong());
        if (total > 0) for (int i=0; i<excluded.length; ++i) excluded[i] /= total;
        double fraction = total == 0 ? 0 : (total-hq.getSum())/total;
        // Interval metadata is only used for subsequent merges. The territory
        // for a single survey is calculated directly from the depth histogram.
        WgsMetrics result = generateWgsMetrics(new IntervalList(new SAMFileHeader()), hq, raw,
            excluded[0], excluded[1], excluded[2], excluded[3], excluded[4], excluded[5],
            excluded[6], fraction, COVERAGE_CAP, qual, SAMPLE_SIZE);
        MetricsFile<WgsMetrics, Integer> m = new MetricsFile<>();
        m.addMetric(result);
        m.addHistogram(hq);
        m.write(output);
    }

    public static void main(String[] args) throws Exception {
        try (Scanner in = new Scanner(new File(args[0]), "US-ASCII")) {
            new SummarizeDepth().summarize(in, new File(args[1]));
        }
    }
}
"""


def finalize(prefix: Path, output: Path, conda_prefix: Path) -> None:
    """Convert 636 integer counters to the standard Picard WGS metrics file."""
    counts = Path(str(prefix) + ".wgs.counts")
    values = [int(s) for s in counts.read_text(encoding="ascii").split()]
    if len(values) != 636 or any(n < 0 or n >= 2**63 for n in values):
        raise ValueError("Invalid WGS histogram counters")
    hq, raw, qual = values[:251], values[251:502], values[502:629]
    if (not sum(hq) or sum(hq) != sum(raw) or sum(k*n for k, n in enumerate(raw)) != sum(qual)
            or any(sum(hq[i:]) > sum(raw[i:]) for i in range(1, 251))):
        raise ValueError("Inconsistent WGS histograms")
    home = Path(conda_prefix)
    jars = list(home.glob("share/gatk4-4.2.0.0-*/gatk-package-4.2.0.0-local.jar"))
    if len(jars) != 1:
        raise RuntimeError("Expected a unique GATK 4.2.0.0 package")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        source = Path(tmp, "SummarizeDepth.java")
        source.write_text(_SUMMARY, encoding="ascii")
        subprocess.run([home / "bin/javac", "-proc:none", "-cp", jars[0], source], check=True)
        dest = Path(tmp, "metrics.txt")
        subprocess.run([home / "bin/java", "-Xmx1g", "-XX:ActiveProcessorCount=2",
                        "-Duser.language=en", "-Duser.country=US", "-cp",
                        tmp + os.pathsep + str(jars[0]), "SummarizeDepth", counts, dest],
                       check=True)
        os.replace(dest, output)
