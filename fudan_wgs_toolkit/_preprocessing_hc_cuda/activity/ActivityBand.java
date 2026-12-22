package org.fudan.wgs.hc;

import java.util.List;
import org.broadinstitute.hellbender.utils.SimpleInterval;
import org.broadinstitute.hellbender.utils.activityprofile.ActivityProfileState;

/**
 * Accumulate the currently unread probability updates. Coordinates, list
 * length and reference bounds remain visible synchronously to the walker.
 * Never advance the read iterator, perform sampling or decide region cuts.
 */
public final class ActivityBand {
    private static final int BATCH = 4096;
    private static final int MAX_RADIUS = 50;
    private static final int MAX_ELEMENTS = 3*BATCH + 4*MAX_RADIUS + 1;
    private static final int MIN_ROWS = 32;
    // Require a multi-locus batch and about two full 101-tap windows.
    // Most well-mapped reference loci have a probability of exactly zero.
    private static final int MIN_TERMS = 192;
    private final double[] packed = new double[MAX_ELEMENTS];
    private int first, count, width;
    private long terms;
    private int runAt, runsLeft;
    private static final int MAX_RUNS = 512;

    private static native void smooth(double[] data, int width, int sources,
                                       int targets, int displacement, long units, double threshold, boolean classify);

    // A zero can carry annotation metadata and need not produce any
    // neighboring states. Nonzero windows are extended only to the same
    // contig boundary reached by the pinned GATK band-pass implementation.
    public void add(final ActivityProfileState state, final List<ActivityProfileState> states,
                    final SimpleInterval start, final int contigLength,
                    final double[] kernel, final int maxDistance, double threshold) {
        runsLeft=0;
        final int pos = state.getLoc().getStart();
        final int center = pos - start.getStart();
        final int radius = kernel.length/2;
        final double p = state.isActiveProb();
        if (radius > MAX_RADIUS || kernel.length != 2*radius+1 ||
                center < 0 || center > states.size() || pos > contigLength ||
                !Double.isFinite(p) || p < 0) {
            throw new IllegalArgumentException("Unsupported activity profile or probability");
        }
        if (p == 0.0) {
            if (center == states.size()) states.add(state);
            if (count == 0) return;
        } else {
            final int last = center + Math.min(radius, contigLength-pos);
            for (int i=states.size(); i<=last; ++i) {
                int base=start.getStart()+i;
                states.add(new ActivityProfileState(new SimpleInterval(start.getContig(), base, base), 0.0));
            }
        }
        int copies=1;
        if (state.getResultState() == ActivityProfileState.Type.HIGH_QUALITY_SOFT_CLIPS) {
            // In GATK 4.2 the inner band is centered on the just-added
            // locus for EVERY propagated soft-clip state. Do not shift it
            // by the soft-clip offset or multiply the final increment.
            int reach = Math.min(maxDistance,state.getResultValue().intValue());
            copies += Math.min(pos-1,reach) + Math.min(contigLength-pos,reach);
        }
        if (count==0) {
            first=center;
            width=kernel.length;
            System.arraycopy(kernel,0,packed,0,width);
        }
        if (center!=first+count || width!=kernel.length) {
            throw new IllegalStateException("Activity profile was moved before materialization");
        }
        packed[width+2*count]=p;
        packed[width+2*count+1]=(p>0)?copies:0;
        if (p>0) {
            final int touched=1+Math.min(radius,center)+Math.min(radius,contigLength-pos);
            terms += (long)copies*touched;
        }
        if (++count==BATCH) flush(states,threshold);
    }

    // The device stores a signed remaining run length for every starting
    // offset. A forced close can trim only the right end of this table.
    public int firstRun(final int size) {
        if (runsLeft==0) return 0;
        if (size<=0 || size>runsLeft) throw new IllegalStateException("Activity run bounds changed");
        final int n=(int)packed[runAt];
        if (n==0 || n>runsLeft || n< -runsLeft) throw new IllegalStateException("Invalid activity run");
        return (n>0)?Math.min(n,size):Math.max(n,-size);
    }
    public void pop(final int used) {
        if (runsLeft>0) {
            if (used<=0 || used>runsLeft) throw new IllegalStateException("Invalid activity prefix length");
            runAt+=used;
            runsLeft-=used;
        }
    }

    public void flush(final List<ActivityProfileState> states, final double threshold) {
        if (count==0) return;
        final int radius=width/2;
        final boolean gpu=count>=MIN_ROWS && terms>=MIN_TERMS;
        final boolean classify=gpu && states.size()<=MAX_RUNS;
        final int begin=classify?0:Math.max(0,first-radius);
        final int end=classify?states.size():Math.min(states.size(),first+count+radius);
        final int target=width+2*count;
        final int n=end-begin;
        if (n<1 || target+(classify?2*n:n)>packed.length || terms<=0) {
            throw new IllegalStateException("Invalid activity batch extent");
        }
        for(int j=0;j<n;++j) packed[target+j]=states.get(begin+j).isActiveProb();
        if (gpu) {
            smooth(packed,width,count,n,first-begin,terms,threshold,classify);
            if (classify) {
                runAt=target+n;
                runsLeft=n;
            }
        } else {
            HcRuntime.fallback(0,terms);
            scalar(n,first-begin);
        }
        for(int j=0;j<n;++j) states.get(begin+j).setIsActiveProb(packed[target+j]);
        count=0;
        terms=0;
    }

    // Exact input-order updates on small tail batches, without JNI latency.
    private strictfp void scalar(final int n, final int delta) {
        final int radius=width/2, target=width+2*count;
        for(int i=0;i<count;++i) {
            int repeats=(int)packed[width+i*2+1];
            if (repeats==0) continue;
            int left=i+delta-radius;
            int stop=Math.min(n,left+width);
            double p=packed[width+i*2];
            for(int j=Math.max(0,left);j<stop;++j) {
                double increment=p*packed[j-left];
                for(int k=0;k<repeats;++k) packed[target+j]+=increment;
            }
        }
    }
}
