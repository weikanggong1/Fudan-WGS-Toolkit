package org.fnit.wgs.bqsr.parallel;

import htsjdk.samtools.*;
import org.broadinstitute.hellbender.engine.ReferenceDataSource;
import org.broadinstitute.hellbender.engine.filters.ReadFilter;
import org.broadinstitute.hellbender.tools.walkers.bqsr.BaseRecalibrator;
import org.broadinstitute.hellbender.utils.SimpleInterval;
import org.broadinstitute.hellbender.utils.read.SAMRecordToGATKReadAdapter;
import org.broadinstitute.hellbender.utils.recalibration.BaseRecalibrationEngine;
import java.io.*;
import java.nio.*;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.atomic.*;

/**
 * Split the physical BAM stream at BAI record offsets. Half-open spans
 * partition all records, including unmapped, secondary and repeated rows.
 * No genomic overlap queries, per-interval clipping or cross-shard de-dup.
 * Only used with the pipeline's sorted, indexed BAM and frozen site axes.
 */
final class ParallelBam {
    final File bam;
    final long[] edges;
    final long expected;
    final AtomicInteger next = new AtomicInteger();
    final AtomicInteger finished = new AtomicInteger();
    final AtomicLong traversed = new AtomicLong();
    private final long start = System.nanoTime();
    static final class Counts {
        long decoded,eligible,unmapped,secondary,supplementary,duplicates,vendorFailed;
    }
    private static int length(ByteBuffer b,int unit) {
        int n=b.getInt();
        if(n<0 || n>b.remaining()/unit) throw new IllegalArgumentException("Invalid BAI length");
        return n;
    }
    private static SamReader reader(File f) {
        return SamReaderFactory.makeDefault().setUseAsyncIo(false)
            .validationStringency(ValidationStringency.SILENT).open(f);
    }
    ParallelBam(String path,int lanes) {
        bam=new File(path);
        try (SamReader r=reader(bam)) {
            if(!r.hasIndex() || r.getFileHeader().getSortOrder()!=SAMFileHeader.SortOrder.coordinate)
                throw new IllegalArgumentException("Parallel BQSR requires a sorted, indexed BAM");
            BAMFileSpan span=(BAMFileSpan)r.indexing().getFilePointerSpanningReads();
            long first=span.getFirstOffset(), size=bam.length();
            if(first<0 || first>>>16>=size || size>=(1L<<47))throw new IllegalArgumentException("Invalid BAM file span");
            Path idx=Paths.get(path+".bai");
            if(Files.size(idx)>512L*1024*1024)throw new IllegalArgumentException("Oversize BAM index");
            ByteBuffer b=ByteBuffer.wrap(Files.readAllBytes(idx)).order(ByteOrder.LITTLE_ENDIAN);
            if(b.getInt()!=0x01494142 || b.getInt()!=r.getFileHeader().getSequenceDictionary().size())
                throw new IllegalArgumentException("Wrong BAM index");
            long n=0;
            TreeSet<Long> offsets=new TreeSet<>();
            for(int t=0;t<r.getFileHeader().getSequenceDictionary().size();++t) {
                boolean meta=false;
                int bins=length(b,8);
                for(int j=0;j<bins;++j) {
                    int bin=b.getInt(), chunks=length(b,16);
                    if(bin==37450) {
                        if(chunks!=2 || meta)throw new IllegalArgumentException("Corrupt BAI metadata");
                        meta=true;b.getLong();b.getLong();
                        long x=b.getLong(), y=b.getLong();
                        if(x<0 || y<0) throw new IllegalArgumentException("Negative BAI count");
                        n=Math.addExact(n,Math.addExact(x,y));
                    } else b.position(b.position()+16*chunks);
                }
                if(bins>0 && !meta)throw new IllegalArgumentException("Missing BAI counts");
                int windows=length(b,8);
                for(int i=0;i<windows;++i) {
                    long p=b.getLong();
                    if(p==0)continue;
                    if(p<first || p>>>16>=size)throw new IllegalArgumentException("Invalid BAI offset");
                    if(p>first)offsets.add(p);
                }
            }
            if(b.remaining()!=8)throw new IllegalArgumentException("BAI must include the unplaced count");
            long tail=b.getLong();
            if(tail<0)throw new IllegalArgumentException("Invalid unplaced count");
            expected=Math.addExact(n,tail);
            List<Long> cuts=new ArrayList<>();
            cuts.add(first);
            long step=Math.max(1L<<18, Math.min(64L<<20,size/(lanes*24L)));
            for(long p:offsets) {
                if((p>>>16)-(cuts.get(cuts.size()-1)>>>16)>=step)cuts.add(p);
            }
            cuts.add(Long.MAX_VALUE);
            edges=new long[cuts.size()];
            for(int j=0;j<edges.length;++j)edges[j]=cuts.get(j);
        } catch(IOException e) {throw new UncheckedIOException(e);}
    }
    void process(Counts stats,ReadFilter filter, KnownIntervals sites, BaseRecalibrationEngine engine,
                 ReferenceDataSource reference,AtomicReference<Throwable> failure) throws IOException {
        try (SamReader sr=reader(bam)) {
            int k;
            while(failure.get()==null && (k=next.getAndIncrement())<edges.length-1) {
                if(Thread.currentThread().isInterrupted())throw new InterruptedIOException();
                long before=stats.decoded;
                BAMFileSpan span=new BAMFileSpan(new Chunk(edges[k],edges[k+1]));
                try(SAMRecordIterator iter=sr.indexing().iterator(span)) {
                    while(iter.hasNext()) {
                        SAMRecordToGATKReadAdapter read=new SAMRecordToGATKReadAdapter(iter.next());
                        if((++stats.decoded&4095)==0 && (failure.get()!=null || Thread.currentThread().isInterrupted()))
                            throw new InterruptedIOException();
                        if(read.isUnmapped())stats.unmapped++;
                        if(read.isSecondaryAlignment())stats.secondary++;
                        if(read.isSupplementaryAlignment())stats.supplementary++;
                        if(read.isDuplicate())stats.duplicates++;
                        if(read.failsVendorQualityCheck())stats.vendorFailed++;
                        if(filter.test(read)) {
                            SimpleInterval locus=new SimpleInterval(read.getContig(),read.getStart(),read.getEnd());
                            engine.processRead(read,reference,sites.overlapping(locus));
                            stats.eligible++;
                        }
                    }
                }
                long seen=traversed.addAndGet(stats.decoded-before);
                int done=finished.incrementAndGet();
                if(done%32==0 || done==edges.length-1)
                    System.err.println("BQSR BAM progress "+done+"/"+(edges.length-1)+" reads "+seen+"/"+expected+
                                       " seconds "+(System.nanoTime()-start)/1000000000);
            }
        }
    }
    static ReadFilter filter(SAMFileHeader header) {
        return ReadFilter.fromList(BaseRecalibrator.getStandardBQSRReadFilterList(),header);
    }
}
