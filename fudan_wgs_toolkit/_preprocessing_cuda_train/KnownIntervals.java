package org.fnit.wgs.bqsr.parallel;

import htsjdk.samtools.util.Locatable;
import htsjdk.variant.vcf.VCFFileReader;
import htsjdk.variant.variantcontext.VariantContext;
import java.io.*;
import java.nio.*;
import java.nio.channels.*;
import java.nio.file.*;
import java.util.*;
import org.broadinstitute.hellbender.utils.SimpleInterval;

/** Exact HTSJDK intervals, preserving duplicate rows and inclusive endpoints.
 * The CPU decoder is used once per reference resource instead of once per
 * overlapping window per worker. Alleles and genotypes are never cached.
 */
public final class KnownIntervals {
    private static final int SIZE=12;
    private static final class Axis {
        final IntBuffer rows;
        final int count;
        Axis(IntBuffer rows) {this.rows=rows;count=rows.capacity()/3;}
        void collect(String contig,int left,int right,List<Locatable> out) {
            int lo=0,hi=count;
            // Prefix maxima are monotone even for nested, overlapping indels.
            while (lo<hi) {
                int i=(lo+hi)>>>1;
                if (rows.get(3*i+2)<left)lo=i+1;else hi=i;
            }
            for(int i=lo;i<count;++i) {
                int start=rows.get(3*i);
                if(start>right)break;
                int end=rows.get(3*i+1);
                if(end>=left)out.add(new SimpleInterval(contig,start,end));
            }
        }
    }
    private final Map<String,List<Axis>> axes=new HashMap<>();
    public KnownIntervals() {
        try {
            Path dir=Paths.get(System.getProperty("fudan.train.intervals"));
            for(int k=0;k<3;++k) {
                Path base=dir.resolve("axis"+k);
                try (FileChannel file=FileChannel.open(Paths.get(base+".bin"),StandardOpenOption.READ)) {
                    long offset=0;
                    for(String line:Files.readAllLines(Paths.get(base+".tsv"))) {
                        String[] c=line.split("\t");
                        if(c.length!=2)throw new IOException("Invalid interval index metadata");
                        long bytes=SIZE*Long.parseLong(c[1]);
                        if(bytes<=0 || bytes>Integer.MAX_VALUE || offset+bytes>file.size())
                            throw new IOException("Invalid axis size");
                        IntBuffer rows=file.map(FileChannel.MapMode.READ_ONLY,offset,bytes)
                                           .order(ByteOrder.BIG_ENDIAN).asIntBuffer();
                        axes.computeIfAbsent(c[0],x->new ArrayList<>()).add(new Axis(rows));
                        offset+=bytes;
                    }
                    if(offset!=file.size())throw new IOException("Trailing interval entries");
                }
            }
        } catch(IOException e){throw new UncheckedIOException(e);}
    }
    public List<Locatable> overlapping(SimpleInterval q) {
        List<Axis> all=axes.get(q.getContig());
        if(all==null)return Collections.emptyList();
        ArrayList<Locatable> out=new ArrayList<>(8);
        for(Axis a:all)a.collect(q.getContig(),q.getStart(),q.getEnd(),out);
        return out;
    }
    public static void main(String[] args) throws IOException {
        if(args.length!=2)throw new IllegalArgumentException("VCF and output prefix required");
        String current=null;
        int previous=0,maxEnd=0;
        long count=0,total=0;
        Set<String> closed=new HashSet<>();
        try (VCFFileReader input=new VCFFileReader(new File(args[0]),false);
             DataOutputStream out=new DataOutputStream(new BufferedOutputStream(
                  Files.newOutputStream(Paths.get(args[1]+".bin"),StandardOpenOption.CREATE_NEW),1<<20));
             BufferedWriter metadata=Files.newBufferedWriter(Paths.get(args[1]+".tsv"),StandardOpenOption.CREATE_NEW)) {
            for(VariantContext v:input) {
                if(!v.getContig().equals(current)){
                    if(current!=null)metadata.write(current+"\t"+count+"\n");
                    current=v.getContig();
                    if(!closed.add(current))throw new IOException("Contigs are not grouped");
                    count=0;previous=0;maxEnd=0;
                }
                int start=v.getStart(),end=v.getEnd();
                if(start<1 || start<previous || end<start || (count+1)*SIZE>Integer.MAX_VALUE)
                    throw new IOException("Unordered or invalid VCF interval axis");
                previous=start;maxEnd=Math.max(maxEnd,end);
                out.writeInt(start);out.writeInt(end);out.writeInt(maxEnd);++count;++total;
            }
            if(current!=null)metadata.write(current+"\t"+count+"\n");
        }
        System.out.println("HTSJDK intervals written: "+total);
    }
}
