package org.fudan.wgs.hc;

import htsjdk.variant.variantcontext.GenotypeLikelihoods;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.function.Consumer;
import org.broadinstitute.hellbender.utils.MathUtils;
import org.broadinstitute.hellbender.utils.genotyper.LikelihoodMatrix;

/** Bounded, ordered queue for independent single-sample diploid events. */
public final class FudanDiploidBatch {
    private static final int MAX_SITES = 64, MAX_READS = 32768, MAX_ALLELES = 44;
    private static final int MAX_INPUT = 2 * 1024 * 1024, MAX_RESULTS = 65536;
    private static final int MIN_UNITS = Integer.getInteger("fudan.hc.glMin",1);
    private static final class Site {
        final LikelihoodMatrix<?, ?> matrix;
        final Consumer<GenotypeLikelihoods> complete;
        final int alleles, reads, genotypes;
        Site(LikelihoodMatrix<?, ?> m, Consumer<GenotypeLikelihoods> sink) {
            matrix = m;
            complete = sink;
            alleles = m.numberOfAlleles();
            reads = m.evidenceCount();
            genotypes = alleles * (alleles + 1) / 2;
        }
    }

    // Sample the locked caller's own lookup. This also covers its final bin
    // just below 8.0, where an exact log sum would yield a different PL.
    private static final class Constants {
        static final double LOG_TWO = MathUtils.log10(2);
        static final double[] TABLE = new double[80001];
        static {
            for (int k = 0; k < TABLE.length; ++k) {
                double delta = k == 80000 ? Math.nextDown(8.0) : k * 0.0001;
                TABLE[k] = MathUtils.approximateLog10SumLog10(-delta, 0.0);
            }
        }
    }

    private static final class Buffers {
        double[] input = new double[0], output = new double[0];
        int[] layout = new int[0];
        void reserve(int cells, int genotypes) {
            if (input.length < cells) input = new double[Math.min(MAX_INPUT, 2*cells)];
            if (output.length < genotypes) {
                output = new double[Math.min(MAX_RESULTS, 2*genotypes)];
                layout = new int[3*output.length];
            }
        }
    }
    private static final ThreadLocal<Buffers> LOCAL = ThreadLocal.withInitial(Buffers::new);
    private static native void evaluate(double[] input, int cells, int[] layout, int genotypes,
                                       double[] jacobian, double logTwo, double[] output);

    private final ArrayList<Site> pending = new ArrayList<>();
    private int cells, genotypes;
    private long units;

    public boolean accepts(LikelihoodMatrix<?, ?> matrix) {
        int a = matrix.numberOfAlleles(), n = matrix.evidenceCount();
        return a >= 2 && a <= MAX_ALLELES && n > 0 && n <= MAX_READS;
    }

    public void submit(LikelihoodMatrix<?, ?> matrix, Consumer<GenotypeLikelihoods> complete) {
        if (!accepts(matrix)) throw new IllegalArgumentException("Unsupported diploid matrix");
        Site site = new Site(matrix, complete);
        int add = site.alleles * site.reads;
        if (pending.size() == MAX_SITES || cells + add > MAX_INPUT
                || genotypes + site.genotypes > MAX_RESULTS) flush();
        pending.add(site);
        cells += add;
        genotypes += site.genotypes;
        units += (long)site.genotypes * site.reads;
    }

    public static void fallback(int reads, int alleles, int ploidy) {
        if (reads <= 0 || alleles <= 0) return;
        // Number of genotypes in the original model, including non-diploids.
        int terms = Math.min(alleles - 1, ploidy);
        long count = 1;
        for (int k = 1; k <= terms; ++k)
            count = Math.multiplyExact(count, (long)alleles + ploidy - 1 - terms + k) / k;
        HcRuntime.fallback(3, Math.multiplyExact(count, reads));
    }

    public void flush() {
        if (pending.isEmpty()) return;
        if (units < MIN_UNITS) {
            HcRuntime.fallback(3, units);
            for (Site site : pending) site.complete.accept(null);
        } else {
            Buffers b = LOCAL.get();
            b.reserve(cells, genotypes);
            int offset = 0, task = 0;
            for (Site site : pending) {
                if (site.reads != site.matrix.evidenceCount() || site.alleles != site.matrix.numberOfAlleles())
                    throw new IllegalStateException("Genotyping matrix changed while queued");
                // VCF diploid order AA, AB, BB, AC, BC, CC, ...
                for (int j = 0; j < site.alleles; ++j) {
                    int right = offset + j * site.reads;
                    site.matrix.copyAlleleLikelihoods(j, b.input, right);
                    for (int i = 0; i <= j; ++i) {
                        b.layout[task++] = offset + i * site.reads;
                        b.layout[task++] = right;
                        b.layout[task++] = site.reads;
                    }
                }
                offset += site.reads * site.alleles;
            }
            evaluate(b.input, cells, b.layout, genotypes, Constants.TABLE, Constants.LOG_TWO, b.output);
            offset = 0;
            for (Site site : pending) {
                double[] log10 = Arrays.copyOfRange(b.output, offset, offset + site.genotypes);
                site.complete.accept(GenotypeLikelihoods.fromLog10Likelihoods(log10));
                offset += site.genotypes;
            }
        }
        pending.clear();
        cells = genotypes = 0;
        units = 0;
    }
}
