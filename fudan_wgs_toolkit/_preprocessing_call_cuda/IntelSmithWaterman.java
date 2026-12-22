
package com.intel.gkl.smithwaterman;

import java.io.File;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.util.Objects;
import org.broadinstitute.gatk.nativebindings.smithwaterman.SWAlignerNativeBinding;
import org.broadinstitute.gatk.nativebindings.smithwaterman.SWNativeAlignerResult;
import org.broadinstitute.gatk.nativebindings.smithwaterman.SWOverhangStrategy;
import org.broadinstitute.gatk.nativebindings.smithwaterman.SWParameters;
import org.broadinstitute.hellbender.utils.smithwaterman.SmithWatermanAlignment;
import org.broadinstitute.hellbender.utils.smithwaterman.SmithWatermanJavaAligner;

/** Project adapter for the GATK native Smith-Waterman binding. No Intel library is loaded. */
public final class IntelSmithWaterman implements SWAlignerNativeBinding {
    // A single GATK JVM has one reserved SW workspace, shared in time.
    private static long owner;
    private long context, calls, gpu, cells, fallback;
    private String gpuUuid;
    private boolean closed;
    private static native String deviceUuid();
    private static native long openCuda();
    private static native int[] computeCuda(long context, byte[] reference, byte[] alternate,
                                             int match, int mismatch, int open, int extend, int mode);
    private static native long releaseCuda(long context);
    private static final char[] CODES = {'M', 'I', 'D', 'S'};

    private static String required(String key) {
        String value = System.getProperty(key);
        if (value == null || !new File(value).isAbsolute())
            throw new IllegalArgumentException("Expected an absolute path for " + key);
        return value;
    }

    private static void record(String line) {
        try {
            Files.write(Paths.get(required("fudan.sw.stats")), line.getBytes(StandardCharsets.UTF_8),
                    StandardOpenOption.CREATE, StandardOpenOption.APPEND);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    @Override public synchronized boolean load(File unused) {
        if (closed) throw new IllegalStateException("Closed Smith-Waterman context");
        if (context != 0) return true;
        required("fudan.sw.stats");
        synchronized (IntelSmithWaterman.class) {
            if (owner != 0)
                throw new IllegalStateException("Only one active Smith-Waterman context per JVM is supported");
            String visible = System.getenv("CUDA_VISIBLE_DEVICES");
            if (visible == null || !visible.matches("GPU-[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"))
                throw new IllegalArgumentException("Select one full physical GPU UUID for Smith-Waterman");
            System.load(required("fudan.sw.library"));
            gpuUuid = deviceUuid();
            if (gpuUuid == null || !gpuUuid.equalsIgnoreCase(visible))
                throw new IllegalStateException("CUDA Smith-Waterman physical device differs from the assigned GPU");
            context = openCuda();
            if (context == 0) throw new IllegalStateException("CUDA Smith-Waterman failed to initialize");
            owner = context;
        }
        return true;
    }

    private static boolean largeScore(int weight, int n) {
        return Math.abs((long)weight) * n > 100000000L;
    }

    @Override public synchronized SWNativeAlignerResult align(byte[] ref, byte[] alt,
                                  SWParameters p, SWOverhangStrategy strategy) {
        if (context == 0 || closed) throw new IllegalStateException("Inactive Smith-Waterman context");
        Objects.requireNonNull(p);
        Objects.requireNonNull(strategy);
        int n = ref.length, m = alt.length;
        if (n == 0 || m == 0) throw new IllegalArgumentException("Both sequences must be nonempty");
        int match = p.getMatchValue(), miss = p.getMismatchPenalty();
        int open = p.getGapOpenPenalty(), extend = p.getGapExtendPenalty();
        calls++;
        if (n > 8192 || m > 1024 || largeScore(match, n + m) || largeScore(miss, n + m)
                || largeScore(open, n + m) || largeScore(extend, n + m)) {
            // An explicit out-of-domain binding call uses GATK's own Java implementation.
            SmithWatermanAlignment x = SmithWatermanJavaAligner.getInstance().align(ref, alt, p, strategy);
            fallback++;
            return new SWNativeAlignerResult(x.getCigar().toString(), x.getAlignmentOffset());
        }
        int mode;
        switch (strategy) {
            case SOFTCLIP: mode = 0; break;
            case INDEL: mode = 1; break;
            case LEADING_INDEL: mode = 2; break;
            case IGNORE: mode = 3; break;
            default: throw new IllegalArgumentException("Unknown overhang strategy");
        }
        int[] trace = computeCuda(context, ref, alt, match, miss, open, extend, mode);
        if (trace == null || trace.length < 2) throw new IllegalStateException("Missing CUDA traceback");
        StringBuilder cigar = new StringBuilder();
        for (int j = trace.length - 1; j >= 1; --j) {
            int x = trace[j];
            if (x < 4) throw new IllegalStateException("Invalid CUDA run length");
            cigar.append(x >>> 2).append(CODES[x & 3]);
        }
        gpu++;
        cells += (long)n * m;
        return new SWNativeAlignerResult(cigar.toString(), trace[0]);
    }

    @Override public synchronized void close() {
        if (closed || context == 0) return;
        closed = true;
        synchronized (IntelSmithWaterman.class) {
            if (owner != context) throw new IllegalStateException("Wrong Smith-Waterman context");
            long peakBytes = releaseCuda(context);
            owner = context = 0;
            record("{\"provider\":\"fudan-sw-cuda-i32-v1\",\"calls\":" + calls +
                  ",\"gpu_calls\":" + gpu + ",\"gpu_cells\":" + cells +
                  ",\"cpu_fallback_calls\":" + fallback +
                  ",\"gpu_uuid\":\"" + gpuUuid + "\",\"device_workspace_bytes\":" + peakBytes + "}\n");
        }
    }
}
