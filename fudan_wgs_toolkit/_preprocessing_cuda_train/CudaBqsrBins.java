package org.broadinstitute.hellbender.utils.recalibration;

import java.nio.file.Files;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.nio.charset.StandardCharsets;
import java.io.IOException;
import java.util.Arrays;

/** Accumulate unrounded substitution statistics on one CUDA device per JVM.
 * One instance is confined to one engine until its worker has joined.
 * The GATK caller supplies covariates and the known-site exclusion mask. */
final class CudaBqsrBins {
    static { System.load(System.getProperty("fudan.train.library")); }
    private static native long open(int bins, int rows, long limit, String uuid);
    private static native void count(long ptr, int[] records, int n, int contexts, int stride);
    private static native long[] finish(long ptr);
    private static final int ROWS = 1 << 17;
    private final int[] records = new int[4 * ROWS];
    private final int qualityCount, contextCount, cycleCount, groupCount, bins;
    private int fill;
    private long device, bases, contextBases, cycleBases, errors, launches;
    private boolean sealed;

    CudaBqsrBins(RecalibrationTables tables) {
        int[] q = tables.getQualityScoreTable().getDimensions();
        int[] ctx = tables.getTable(2).getDimensions();
        int[] cyc = tables.getTable(3).getDimensions();
        if (q.length != 3 || ctx.length != 4 || cyc.length != 4 ||
            q[0] != ctx[0] || q[0] != cyc[0] || q[1] != ctx[1] || q[1] != cyc[1])
            throw new IllegalStateException("Unexpected recalibration axes");
        groupCount = q[0]; qualityCount = q[1]; contextCount = ctx[2]; cycleCount = cyc[2];
        bins = Math.multiplyExact(Math.multiplyExact(groupCount,qualityCount),1+contextCount+cycleCount);
    }

    private void flush() {
        if (fill == 0) return;
        if (device == 0) device = open(bins, ROWS,
            Long.parseLong(System.getProperty("fudan.train.bytes")), System.getenv("CUDA_VISIBLE_DEVICES"));
        count(device,records,fill,contextCount,1+contextCount+cycleCount);
        launches++; fill = 0;
    }

    void add(ReadRecalibrationInfo info, EventType[] types) {
        if (sealed || types.length != 1 || types[0] != EventType.BASE_SUBSTITUTION)
            throw new IllegalStateException("CUDA training requires default substitution events only");
        final EventType type = types[0];
        int n = info.getRead().getLength();
        for (int i=0; i<n; ++i) {
            if (info.skip(i)) continue;
            int[] keys = info.getCovariatesValues().getKeySet(i,type);
            double error = info.getErrorFraction(type,i);
            if (keys.length!=4 || keys[0]<0 || keys[0]>=groupCount || keys[1]<0 ||
                keys[1]>=qualityCount || info.getQual(type,i)!=keys[1] ||
                keys[2]>=contextCount || keys[3]>=cycleCount || (error!=0.0 && error!=1.0))
                throw new IllegalStateException("Unsupported BQSR key or fractional BAQ error");
            int j=fill*4;
            records[j]=keys[0]*qualityCount+keys[1];
            records[j+1]=keys[2]; records[j+2]=keys[3]; records[j+3]=(int)error;
            ++bases; errors+=(int)error;
            if(keys[2]>=0)++contextBases;
            if(keys[3]>=0)++cycleBases;
            if(++fill==ROWS)flush();
        }
    }

    void commit(RecalibrationTables tables) {
        if (sealed) return;
        flush(); sealed=true;
        if (device==0) return;
        long[] a=finish(device); device=0;
        long[] totals=new long[3];
        long gpuErrors=0;
        int stride=1+contextCount+cycleCount;
        for (int i=0;i<bins;++i) {
            long n=a[2*i], e=a[2*i+1];
            if(e<0 || n<e)throw new IllegalStateException("Invalid GPU count");
            if(n==0) continue;
            int g=(i/stride)/qualityCount, q=(i/stride)%qualityCount, slot=i%stride;
            RecalDatum datum=new RecalDatum(n,(double)e,(byte)q);
            if(slot==0) {
                tables.getQualityScoreTable().put(datum,g,q,EventType.BASE_SUBSTITUTION.ordinal());
                totals[0]+=n;gpuErrors+=e;
            } else {
                int axis=slot<=contextCount ? 2 : 3;
                int key=slot-1-(axis==3 ? contextCount : 0);
                tables.getTable(axis).put(datum,g,q,key,EventType.BASE_SUBSTITUTION.ordinal());
                totals[axis-1]+=n;
            }
        }
        if(!Arrays.equals(totals,new long[]{bases,contextBases,cycleBases}) || gpuErrors!=errors)
            throw new IllegalStateException("GPU histogram failed conservation check");
        String audit="{\"bases\":"+bases+",\"errors\":"+errors+",\"context\":"+contextBases+
          ",\"cycle\":"+cycleBases+",\"kernel_launches\":"+launches+",\"bytes\":"+
          (16L*bins+16L*ROWS)+",\"uuid\":\""+System.getenv("CUDA_VISIBLE_DEVICES")+"\"}\n";
        try {
            Files.write(Paths.get(System.getProperty("fudan.train.report")),audit.getBytes(StandardCharsets.US_ASCII),
                        StandardOpenOption.CREATE,StandardOpenOption.APPEND);
        } catch (IOException ex) { throw new IllegalStateException(ex); }
    }
}
