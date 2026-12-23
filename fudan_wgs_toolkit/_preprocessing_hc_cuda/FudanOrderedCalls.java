package org.broadinstitute.hellbender.tools.walkers.haplotypecaller;

import htsjdk.variant.variantcontext.VariantContext;
import htsjdk.variant.variantcontext.writer.VariantContextWriter;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.List;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import org.broadinstitute.hellbender.engine.AssemblyRegion;
import org.broadinstitute.hellbender.engine.FeatureContext;
import org.broadinstitute.hellbender.engine.FeatureManager;
import org.broadinstitute.hellbender.engine.ReferenceContext;
import org.broadinstitute.hellbender.engine.ReferenceDataSource;

/**
 * A single sampler and activity traversal, a single ordered caller and a
 * single writer. Keep the GVCF combiner alive across all region boundaries.
 * No queue owns an unfinalized read shared with the next region's pileup.
 */
final class FudanOrderedCalls {
    private static final class Job {
        final AssemblyRegion region;
        final int beforeClipping;
        final long number;
        List<VariantContext> output;

        Job(AssemblyRegion region, int beforeClipping, long number) {
            this.region = region;
            this.beforeClipping = beforeClipping;
            this.number = number;
        }
    }
    private static final Job END = new Job(null, 0, -1);
    private final ArrayBlockingQueue<Job> regions = new ArrayBlockingQueue<>(8);
    private final ArrayBlockingQueue<Job> results = new ArrayBlockingQueue<>(4);
    private final AtomicReference<Throwable> failed = new AtomicReference<>();
    private final Path audit;
    private final Thread caller;
    private final Thread writer;
    private final HaplotypeCallerEngine engine;
    private boolean closed;
    // Single-owner counters, read after both joins.
    private long submitted, called, written, callNanos, writeNanos, enqueueNanos;

    FudanOrderedCalls(final HaplotypeCallerEngine engine, final VariantContextWriter target,
                      final Path reference, final Path audit) {
        this.engine = engine;
        this.audit = audit;
        if (Files.exists(audit)) throw new IllegalStateException("Existing HC pipeline report");
        caller = new Thread(() -> {
            // AssemblyRegionWalker uses its own reference for isActive().
            // Recreate each padded ReferenceContext using a private FASTA
            // source so its mutable cache never races with the traversal.
            try (ReferenceDataSource source = ReferenceDataSource.of(reference)) {
                while (true) {
                    final Job job = receive(regions);
                    if (job == END) {
                        send(results, END);
                        return;
                    }
                    if (job.number != called) throw new IllegalStateException("Unordered HC input");
                    final long start = System.nanoTime();
                    job.output = engine.fudanCall(job.region, new FeatureContext((FeatureManager)null, job.region.getPaddedSpan()),
                            new ReferenceContext(source, job.region.getPaddedSpan()), job.beforeClipping);
                    callNanos += System.nanoTime() - start;
                    called++;
                    send(results, job);
                }
            } catch (Throwable failure) {
                failed.compareAndSet(null, failure);
            }
        }, "HC-ordered-call");
        writer = new Thread(() -> {
            try {
                while (true) {
                    final Job job = receive(results);
                    if (job == END) return;
                    if (job.number != written) throw new IllegalStateException("Unordered HC output");
                    final long start = System.nanoTime();
                    for (VariantContext value : job.output) target.add(value);
                    writeNanos += System.nanoTime() - start;
                    written++;
                }
            } catch (Throwable failure) {
                failed.compareAndSet(null, failure);
            }
        }, "HC-ordered-write");
        caller.setDaemon(true);
        writer.setDaemon(true);
        caller.start();
        try {
            writer.start();
        } catch (Throwable failure) {
            failed.compareAndSet(null, failure);
            join(caller);
            throw failure;
        }
    }

    void submit(final AssemblyRegion region, final ReferenceContext reference, final FeatureContext features) {
        check();
        if (closed || features.hasBackingDataSource() || !reference.hasBackingDataSource() ||
                !region.getPaddedSpan().equals(reference.getInterval()) ||
                !region.getPaddedSpan().equals(reference.getWindow()) ||
                !region.getPaddedSpan().equals(features.getInterval())) {
            throw new IllegalStateException("Expected standard HC assembly contexts");
        }
        final Job job = new Job(region, engine.fudanPrepare(region), submitted);
        final long start = System.nanoTime();
        send(regions, job);
        enqueueNanos += System.nanoTime() - start;
        submitted++;
    }

    private void check() {
        final Throwable cause = failed.get();
        if (cause != null) throw new IllegalStateException("HC pipeline failed", cause);
    }

    // A failure in either worker must unblock both the producer and consumer,
    // including the case of a full queue and no surviving reader.
    private void send(final ArrayBlockingQueue<Job> queue, final Job job) {
        try {
            do {
                check();
            } while (!queue.offer(job, 100, TimeUnit.MILLISECONDS));
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            failed.compareAndSet(null, e);
            check();
        }
    }

    private Job receive(final ArrayBlockingQueue<Job> queue) throws InterruptedException {
        while (true) {
            check();
            final Job job = queue.poll(100, TimeUnit.MILLISECONDS);
            if (job != null) return job;
        }
    }

    private void join(final Thread thread) {
        boolean interrupted = false;
        while (thread.isAlive()) {
            try {
                thread.join();
            } catch (InterruptedException e) {
                interrupted = true;
                failed.compareAndSet(null, e);
            }
        }
        if (interrupted) Thread.currentThread().interrupt();
    }

    void finish(final boolean success) {
        if (closed) return;
        closed = true;
        try {
            if (success) send(regions, END);
            else failed.compareAndSet(null, new IllegalStateException("HC traversal aborted"));
        } finally {
            join(caller);
            join(writer);
        }
        if (!success) return;
        check();
        if (submitted != called || submitted != written)
            throw new IllegalStateException("Incomplete HC pipeline");
        String stats = "{\"submitted\":" + submitted + ",\"called\":" + called +
                       ",\"written\":" + written + ",\"call_ns\":" + callNanos +
                       ",\"write_ns\":" + writeNanos + ",\"enqueue_ns\":" + enqueueNanos + "}\n";
        try {
            Files.write(audit, stats.getBytes(StandardCharsets.US_ASCII), StandardOpenOption.CREATE_NEW);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
