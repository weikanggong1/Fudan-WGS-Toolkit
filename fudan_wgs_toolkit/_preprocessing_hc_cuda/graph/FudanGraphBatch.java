package org.broadinstitute.hellbender.tools.walkers.haplotypecaller.readthreading;

import java.util.Collection;
import java.util.HashSet;
import java.util.Set;
import org.broadinstitute.hellbender.tools.walkers.haplotypecaller.Kmer;
import org.broadinstitute.hellbender.tools.walkers.haplotypecaller.graphs.MultiSampleEdge;
import org.broadinstitute.hellbender.tools.walkers.haplotypecaller.readthreading.AbstractReadThreadingGraph.SequenceForKmers;
import org.fudan.wgs.hc.HcRuntime;

/** One complete pending read-threading graph per JNI call. */
final class FudanGraphBatch {
    private static final long DEVICE_LIMIT = 128L << 20;
    private static final int MAX_ROW = 4096;
    private final SequenceForKmers[] rows;
    private final int[] offsets, labels;
    private int current;
    final Set<Kmer> repeats = new HashSet<>();

    // The CUDA edge class is the exact directed (k+1)-mer. A repeated k-mer
    // can still have several vertices. Reuse only with the very same source.
    private final int[] keys;
    private final MultiDeBruijnVertex[] sources, targets;
    private final MultiSampleEdge[] edges;

    private static native void classify(byte[] bases, int[] offsets, int k, int[] labels);

    static FudanGraphBatch prepare(final int k, final Collection<SequenceForKmers> pending,
                                   final boolean standard) {
        if (!HcRuntime.enabled(1) || pending.isEmpty()) return null;
        long windows = 0, bytes = 0;
        boolean supported = standard && k > 0 && k <= 512;
        for (SequenceForKmers row : pending) {
            // GATK tests for repeated k-mers from index zero through stop-k,
            // even for a partial read. The later threading starts at row.start.
            int n = row.stop - k + 1;
            supported &= n > 0 && n <= MAX_ROW && row.stop <= row.sequence.length;
            windows += Math.max(0, n);
            bytes += row.stop;
        }
        if (windows == 0) return null;
        long slots = 1;
        while (slots < 2 * windows && slots <= DEVICE_LIMIT) slots <<= 1;
        long required = ((bytes + 3) & ~3L) + 4L * (pending.size() + 1L + windows + slots);
        if (!supported || required > DEVICE_LIMIT) {
            HcRuntime.fallback(1, windows);
            return null;
        }
        return new FudanGraphBatch(k, pending, (int) windows, (int) bytes);
    }

    private FudanGraphBatch(final int k, final Collection<SequenceForKmers> pending,
                            final int windows, final int nbytes) {
        rows = pending.toArray(new SequenceForKmers[0]);
        offsets = new int[rows.length + 1];
        final byte[] bases = new byte[nbytes];
        labels = new int[windows];
        int pos = 0;
        for (int r = 0; r < rows.length; ++r) {
            final SequenceForKmers row = rows[r];
            System.arraycopy(row.sequence, 0, bases, pos, row.stop);
            pos += row.stop;
            offsets[r + 1] = offsets[r] + row.stop - k + 1;
        }
        classify(bases, offsets, k, labels);
        for (int r = 0; r < rows.length; ++r) {
            for (int j = offsets[r]; j < offsets[r + 1]; ++j) {
                if (labels[j] < 0) repeats.add(new Kmer(rows[r].sequence, j - offsets[r], k));
            }
        }
        int slots = 1;
        while (slots < nbytes && slots < 65536) slots <<= 1;
        keys = new int[slots];
        sources = new MultiDeBruijnVertex[slots];
        targets = new MultiDeBruijnVertex[slots];
        edges = new MultiSampleEdge[slots];
    }

    int begin(final SequenceForKmers row) {
        if (rows[current] != row) throw new IllegalStateException("Unexpected graph sequence order");
        return offsets[current++];
    }

    void finish() {
        if (current != rows.length) throw new IllegalStateException("Incomplete graph batch");
    }

    int edgeKey(final int window) {
        return labels[window] & Integer.MAX_VALUE;
    }

    MultiDeBruijnVertex follow(final int key, final MultiDeBruijnVertex source, final int count) {
        final int slot = key & (keys.length - 1);
        if (keys[slot] != key || sources[slot] != source) return null;
        edges[slot].incMultiplicity(count);
        return targets[slot];
    }

    void remember(final int key, final MultiDeBruijnVertex source, final MultiDeBruijnVertex target,
                  final MultiSampleEdge edge) {
        if (edge == null) return;
        final int slot = key & (keys.length - 1);
        keys[slot] = key;
        sources[slot] = source;
        targets[slot] = target;
        edges[slot] = edge;
    }
}
