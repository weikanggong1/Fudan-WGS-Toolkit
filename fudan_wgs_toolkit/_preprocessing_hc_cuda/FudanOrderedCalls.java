package org.broadinstitute.hellbender.tools.walkers.haplotypecaller;

import htsjdk.samtools.reference.ReferenceSequenceFile;
import htsjdk.variant.variantcontext.VariantContext;
import htsjdk.variant.variantcontext.writer.VariantContextWriter;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.Supplier;
import org.broadinstitute.hellbender.engine.AssemblyRegion;
import org.broadinstitute.hellbender.engine.FeatureContext;
import org.broadinstitute.hellbender.engine.FeatureManager;
import org.broadinstitute.hellbender.engine.ReferenceContext;
import org.broadinstitute.hellbender.engine.ReferenceDataSource;

/**
 * One traversal and one combiner per JVM. Never divide a contig, reorder
 * sampling, or concurrently invoke the same mutable assembly/genotyping
 * component. The CUDA SW binding is synchronized and owns one workspace.
 */
final class FudanOrderedCalls {
    private static final class Job {
        final AssemblyRegion region;
        final int beforeClipping;
        final long number;
        final CountDownLatch ready = new CountDownLatch(1);
        Supplier<List<VariantContext>> finishCall;
        List<VariantContext> output;

        Job(AssemblyRegion region, int beforeClipping, long number) {
            this.region = region;
            this.beforeClipping = beforeClipping;
            this.number = number;
        }
    }
    private static final Job END = new Job(null, 0, -1);
    private final ArrayBlockingQueue<Job> regions = new ArrayBlockingQueue<>(8);
    // Limit retention of active-region likelihood matrices even if realignment stalls.
    private final ArrayBlockingQueue<Job> assembled = new ArrayBlockingQueue<>(2);
    private final ArrayBlockingQueue<Job> inactive = new ArrayBlockingQueue<>(8);
    private final ArrayBlockingQueue<Job> order = new ArrayBlockingQueue<>(16);
    private final AtomicReference<Throwable> failed = new AtomicReference<>();
    private final List<Thread> workers = new ArrayList<>();
    private final Path audit;
    private final HaplotypeCallerEngine engine;
    private final boolean split, offload;
    private boolean closed;
    // Each counter has just one writer. Read totals only after all joins.
    private long submitted, prepared, called, references, written;
    private long prepareNanos, callNanos, referenceNanos, writeNanos, enqueueNanos;

    @FunctionalInterface
    private interface Work { void run() throws Exception; }

    private void worker(String name, Work work) {
        final Thread thread = new Thread(() -> {
            try {
                work.run();
            } catch (Throwable failure) {
                failed.compareAndSet(null, failure);
            }
        }, name);
        thread.setDaemon(true);
        workers.add(thread);
    }

    FudanOrderedCalls(final HaplotypeCallerEngine engine, final VariantContextWriter target,
                      final Path reference, final Path audit, final Supplier<ReferenceSequenceFile> openReader) {
        this.engine = engine;
        this.audit = audit;
        if (Files.exists(audit)) throw new IllegalStateException("Existing HC pipeline report");
        final int lanes = Integer.getInteger("fudan.hc.pipeline.lanes", 3);
        if (lanes < 3 || lanes > 5) throw new IllegalArgumentException("Unexpected HC pipeline size");
        split = lanes >= 4;
        offload = lanes >= 5;
        if (offload) {
            engine.fudanWarmReference();
            worker("HC-reference", () -> {
                try (ReferenceSequenceFile reader = openReader.get()) {
                    while (true) {
                        final Job job = receive(inactive);
                        if (job == END) return;
                        final long start = System.nanoTime();
                        job.output = engine.fudanReference(job.region, true, Collections.emptyList(), reader);
                        referenceNanos += System.nanoTime() - start;
                        references++;
                        job.ready.countDown();
                    }
                }
            });
        }
        worker("HC-assembly", () -> {
            try (ReferenceDataSource source = ReferenceDataSource.of(reference);
                 ReferenceSequenceFile reader = split ? openReader.get() : null) {
                while (true) {
                    final Job job = receive(regions);
                    if (job == END) {
                        if (split) send(assembled, END);
                        return;
                    }
                    final long start = System.nanoTime();
                    final FeatureContext features = new FeatureContext((FeatureManager)null, job.region.getPaddedSpan());
                    final ReferenceContext context = new ReferenceContext(source, job.region.getPaddedSpan());
                    if (split) {
                        job.finishCall = engine.fudanAssemble(job.region, features, context, job.beforeClipping, reader);
                        prepareNanos += System.nanoTime() - start;
                        prepared++;
                        send(assembled, job);
                    } else {
                        job.output = engine.fudanCall(job.region, features, context, job.beforeClipping);
                        callNanos += System.nanoTime() - start;
                        prepared++;
                        called++;
                        job.ready.countDown();
                    }
                }
            }
        });
        if (split) worker("HC-genotype", () -> {
            while (true) {
                final Job job = receive(assembled);
                if (job == END) return;
                final long start = System.nanoTime();
                job.output = job.finishCall.get();
                job.finishCall = null;
                callNanos += System.nanoTime() - start;
                called++;
                job.ready.countDown();
            }
        });
        worker("HC-ordered-write", () -> {
            while (true) {
                final Job job = receive(order);
                if (job == END) return;
                if (job.number != written) throw new IllegalStateException("Unordered HC output");
                while (!job.ready.await(100, TimeUnit.MILLISECONDS)) check();
                final long start = System.nanoTime();
                for (VariantContext value : job.output) target.add(value);
                writeNanos += System.nanoTime() - start;
                written++;
            }
        });
        try {
            for (Thread thread : workers) thread.start();
        } catch (Throwable failure) {
            failed.compareAndSet(null, failure);
            for (Thread thread : workers) join(thread);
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
        // The exact early branches of GATK in the supported no-alleles,
        // no-priors mode. Test the size before clipping, as the original does.
        final boolean refOnly = offload && (!region.isActive() || job.beforeClipping == 0);
        send(order, job);
        send(refOnly ? inactive : regions, job);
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
            if (success) {
                send(regions, END);
                if (offload) send(inactive, END);
                send(order, END);
            } else failed.compareAndSet(null, new IllegalStateException("HC traversal aborted"));
        } finally {
            for (Thread thread : workers) join(thread);
        }
        if (!success) return;
        check();
        if (prepared != called || submitted != called + references || submitted != written)
            throw new IllegalStateException("Incomplete HC pipeline");
        String stats = "{\"submitted\":" + submitted + ",\"called\":" + (called + references) +
                       ",\"written\":" + written + ",\"call_ns\":" + callNanos +
                       ",\"prepared\":" + prepared + ",\"reference_only\":" + references +
                       ",\"lanes\":" + (workers.size() + 1) + ",\"prepare_ns\":" + prepareNanos +
                       ",\"reference_ns\":" + referenceNanos + ",\"write_ns\":" + writeNanos +
                       ",\"enqueue_ns\":" + enqueueNanos + "}\n";
        try {
            Files.write(audit, stats.getBytes(StandardCharsets.US_ASCII), StandardOpenOption.CREATE_NEW);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
