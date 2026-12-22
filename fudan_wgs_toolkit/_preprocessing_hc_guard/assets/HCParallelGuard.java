import com.google.gson.*;
import htsjdk.samtools.*;
import htsjdk.samtools.util.BlockCompressedInputStream;
import java.io.*;
import java.nio.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.*;
import org.broadinstitute.hellbender.engine.filters.ReadFilter;
import org.broadinstitute.hellbender.tools.walkers.haplotypecaller.HaplotypeCallerEngine;
import org.broadinstitute.hellbender.transformers.ReadTransformer;
import org.broadinstitute.hellbender.utils.read.SAMRecordToGATKReadAdapter;

/**
 * The BAI provides physical record boundaries, not genomic queries. Read all
 * half-open spans in parallel, including the final unplaced tail. Combine the
 * first and last mapped-start groups of each span in physical order before
 * applying any thresholds. A separate streaming digest covers the entire BAM.
 */
public final class HCParallelGuard {
    private static final long MAX_INDEX = 512L << 20;
    private static void need(boolean ok, String msg) {
        HCMappedStartGuard.need(ok, msg);
    }

    private static SamReader open(Path bam) {
        return SamReaderFactory.makeDefault().setUseAsyncIo(false)
            .validationStringency(ValidationStringency.STRICT)
            .enable(SamReaderFactory.Option.VALIDATE_CRC_CHECKSUMS).open(bam.toFile());
    }

    private static int length(ByteBuffer bytes, int stride) {
        int n=bytes.getInt();
        need(n>=0 && n<=bytes.remaining()/stride,"Bad BAI dimensions");
        return n;
    }

    private static final class Layout {
        final long[] cuts;
        final long expected;
        final long[] mapped;
        Layout(Path bai, long first, long size, int nref, int lanes) throws IOException {
            need(size<(1L<<47) && first>=0 && (first>>>16)<size,"Unsupported BAM size");
            need(Files.size(bai)<=MAX_INDEX,"Oversize BAI");
            ByteBuffer b=ByteBuffer.wrap(Files.readAllBytes(bai)).order(ByteOrder.LITTLE_ENDIAN);
            need(b.getInt()==0x01494142 && b.getInt()==nref,"BAI dictionary count mismatch");
            long total=0;
            mapped=new long[nref];
            TreeSet<Long> offsets=new TreeSet<>();
            for(int i=0;i<nref;++i) {
                int bins=length(b,8);
                boolean hasCounts=false;
                for(int j=0;j<bins;++j) {
                    int bin=b.getInt(), chunks=length(b,16);
                    if(bin==37450) {
                        need(!hasCounts && chunks==2,"Bad BAI metadata");
                        hasCounts=true;
                        b.getLong(); b.getLong();
                        mapped[i]=b.getLong();
                        long unmapped=b.getLong();
                        need(mapped[i]>=0 && unmapped>=0,"Negative BAI count");
                        total=Math.addExact(total,Math.addExact(mapped[i],unmapped));
                    } else b.position(b.position()+16*chunks);
                }
                need(bins==0 || hasCounts,"Missing BAI metadata");
                int windows=length(b,8);
                for(int j=0;j<windows;++j) {
                    long p=b.getLong();
                    if(p==0)continue;
                    need(p>=first && (p>>>16)<size,"Invalid BAI record offset");
                    if(p>first)offsets.add(p);
                }
            }
            need(b.remaining()==8,"BAI unplaced count required");
            long tail=b.getLong();
            need(tail>=0,"Negative unplaced count");
            expected=Math.addExact(total,tail);
            List<Long> boundaries=new ArrayList<>();
            boundaries.add(first);
            long step=Math.max(1024L,Math.min(64L<<20,size/(24L*lanes)));
            long prior=first>>>16;
            for(long p:offsets) {
                if((p>>>16)-prior>=step) {
                    boundaries.add(p);
                    prior=p>>>16;
                }
            }
            boundaries.add(Long.MAX_VALUE);
            cuts=new long[boundaries.size()];
            for(int i=0;i<cuts.length;++i)cuts[i]=boundaries.get(i);
        }
    }

    // Populated only in an explicit replay run. Capture *completed* starts,
    // including groups assembled across arbitrary physical BAM boundaries.
    private static List<int[]> overflow;
    private static synchronized void remember(int ref,int pos,long passing) {
        need(overflow.size()<(1<<22) && passing<Integer.MAX_VALUE,"Replay plan exceeds bounds");
        overflow.add(new int[]{ref,pos,(int)passing});
    }
    private static final class Start {
        int ref,pos;
        long all,nonDup,passed;
        Start(int ref,int pos){reset(ref,pos);}
        void reset(int r,int p){ref=r;pos=p;all=nonDup=passed=0;}
        boolean matches(int r,int p){return ref==r && pos==p;}
        void finish(HCMappedStartGuard.Counts counts) {
            counts.group(all,nonDup,passed);
            if(overflow!=null && passed>50)remember(ref,pos,passed);
        }
    }

    private static final class Block {
        Block() {}
        final Map<Integer,HCMappedStartGuard.Counts> counts=new HashMap<>();
        SAMRecord first,last;
        Start head,tail;
        long records,unmapped;
        void append(SAMRecord record,ReadTransformer pre,ReadFilter filter,
                    SAMRecordCoordinateComparator order,List<Integer> lengths) {
            ++records;
            if(last==null)first=record;
            else need(order.fileOrderCompare(last,record)<=0,"BAM coordinate order decreases");
            last=record;
            int ref=record.getReferenceIndex(), pos=record.getAlignmentStart();
            boolean unmappedFlag=record.getReadUnmappedFlag(), dup=record.getDuplicateReadFlag();
            boolean ok=filter.test(pre.apply(new SAMRecordToGATKReadAdapter(record)));
            need(record.getReferenceIndex()==ref && record.getAlignmentStart()==pos &&
                 record.getReadUnmappedFlag()==unmappedFlag && record.getDuplicateReadFlag()==dup,
                 "Unexpected HC read transform");
            if(unmappedFlag) {
                need(!ok,"Unmapped read passed HC filters");
                ++unmapped;
                return;
            }
            need(ref>=0 && ref<lengths.size() && pos>=1 && pos<=lengths.get(ref),
                 "Read outside the reference dictionary");
            HCMappedStartGuard.Counts c=counts.computeIfAbsent(ref,x->new HCMappedStartGuard.Counts());
            if(tail==null)head=tail=new Start(ref,pos);
            else if(!tail.matches(ref,pos)) {
                if(tail==head)tail=new Start(ref,pos);
                else {
                    tail.finish(counts.get(tail.ref));
                    tail.reset(ref,pos);
                }
            }
            ++tail.all;
            ++c.mapped;
            if(!dup){++tail.nonDup;++c.nonDuplicate;}
            if(ok){++tail.passed;++c.filterPassing;}
        }
    }

    private static void add(HCMappedStartGuard.Counts dst,HCMappedStartGuard.Counts src) {
        dst.mapped+=src.mapped;
        dst.nonDuplicate+=src.nonDuplicate;
        dst.filterPassing+=src.filterPassing;
        dst.maximumMapped=Math.max(dst.maximumMapped,src.maximumMapped);
        dst.maximumNonDuplicate=Math.max(dst.maximumNonDuplicate,src.maximumNonDuplicate);
        dst.maximumFilterPassing=Math.max(dst.maximumFilterPassing,src.maximumFilterPassing);
        dst.rawRiskStarts+=src.rawRiskStarts;
        dst.nonDuplicateRiskStarts+=src.nonDuplicateRiskStarts;
        dst.filterPassingRiskStarts+=src.filterPassingRiskStarts;
    }

    private final Path bam;
    private final List<Integer> lengths=new ArrayList<>();
    private final List<String> names=new ArrayList<>();
    private final Layout layout;
    private final Block[] blocks;
    private final AtomicInteger next=new AtomicInteger(),finished=new AtomicInteger();
    private final AtomicLong decoded=new AtomicLong();
    private final HCMappedStartGuard.Counts[] counts;
    private long records,unmapped,joined;
    private final long began=System.nanoTime();

    HCParallelGuard(Path bam,Path bai,Path fai,int lanes) throws IOException {
        this.bam=bam;
        try(SamReader sr=open(bam)) {
            need(sr.type()==SamReader.Type.BAM_TYPE && sr.hasIndex(),"Indexed BAM required");
            SAMFileHeader header=sr.getFileHeader();
            need(header.getSortOrder()==SAMFileHeader.SortOrder.coordinate,"Unsorted BAM");
            List<SAMSequenceRecord> dict=header.getSequenceDictionary().getSequences();
            List<String> lines=Files.readAllLines(fai,StandardCharsets.UTF_8);
            need(!dict.isEmpty() && lines.size()==dict.size(),"FAI size differs");
            Set<String> unique=new HashSet<>();
            for(int i=0;i<dict.size();++i) {
                String[] row=lines.get(i).split("\t");
                need(row.length==5 && unique.add(row[0]) && !row[0].isEmpty(),"Invalid FAI row");
                int n=Integer.parseInt(row[1]);
                need(n>0 && dict.get(i).getSequenceName().equals(row[0]) &&
                     dict.get(i).getSequenceLength()==n,"Ordered BAM/FAI dictionary differs");
                names.add(row[0]);lengths.add(n);
            }
            BAMFileSpan span=(BAMFileSpan)sr.indexing().getFilePointerSpanningReads();
            layout=new Layout(bai,span.getFirstOffset(),Files.size(bam),dict.size(),lanes);
        }
        blocks=new Block[layout.cuts.length-1];
        counts=new HCMappedStartGuard.Counts[names.size()];
        for(int i=0;i<counts.length;++i)counts[i]=new HCMappedStartGuard.Counts();
    }

    private void worker() throws Exception {
        try(SamReader sr=open(bam)) {
            ReadFilter filter=ReadFilter.fromList(HaplotypeCallerEngine.makeStandardHCReadFilters(),
                                                sr.getFileHeader());
            ReadTransformer pre=HaplotypeCallerEngine.makeStandardHCReadTransformer();
            SAMRecordCoordinateComparator order=new SAMRecordCoordinateComparator();
            int index;
            while((index=next.getAndIncrement())<blocks.length) {
                if(Thread.currentThread().isInterrupted())throw new InterruptedIOException();
                Block block=new Block();
                Chunk span=new Chunk(layout.cuts[index],layout.cuts[index+1]);
                try(SAMRecordIterator iter=sr.indexing().iterator(new BAMFileSpan(span))) {
                    while(iter.hasNext()) {
                        if((block.records&4095)==0 && Thread.currentThread().isInterrupted())
                            throw new InterruptedIOException();
                        block.append(iter.next(),pre,filter,order,lengths);
                    }
                }
                blocks[index]=block;
                long n=decoded.addAndGet(block.records);
                int done=finished.incrementAndGet();
                if(done%32==0 || done==blocks.length)
                    System.err.println("HC guard spans "+done+"/"+blocks.length+" records "+
                                       n+"/"+layout.expected+" seconds "+(System.nanoTime()-began)/1000000000L);
            }
        }
    }

    private Start combine(Start current,Start following) {
        if(current==null)return following;
        if(current.matches(following.ref,following.pos)) {
            current.all+=following.all;
            current.nonDup+=following.nonDup;
            current.passed+=following.passed;
            ++joined;
            return current;
        }
        current.finish(counts[current.ref]);
        return following;
    }

    private void reduce() {
        SAMRecordCoordinateComparator order=new SAMRecordCoordinateComparator();
        SAMRecord previous=null;
        Start current=null;
        for(Block b:blocks) {
            need(b!=null,"Missing physical BAM span");
            if(b.first!=null) {
                if(previous!=null)need(order.fileOrderCompare(previous,b.first)<=0,
                                       "BAM order decreases at a span boundary");
                previous=b.last;
            }
            for(Map.Entry<Integer,HCMappedStartGuard.Counts> e:b.counts.entrySet())
                add(counts[e.getKey()],e.getValue());
            if(b.head!=null) {
                current=combine(current,b.head);
                if(b.tail!=b.head)current=combine(current,b.tail);
            }
            records+=b.records;
            unmapped+=b.unmapped;
        }
        if(current!=null)current.finish(counts[current.ref]);
        need(records==layout.expected && records==decoded.get(),"BAI and decoded read counts differ");
        for(int i=0;i<counts.length;++i)need(counts[i].mapped==layout.mapped[i],
                                            "BAI and per-contig mapped counts differ");
    }

    // The calling Python environment already binds its interpreter. Its
    // hashlib uses native SHA-256 even on JDK 8 builds lacking SHA intrinsics.
    private static final class ResultHash {
        final long bytes;
        final String hex;
        ResultHash(long n,String s){bytes=n;hex=s;}
    }
    private ResultHash hash() throws Exception {
        String python=System.getProperty("fudan.guard.python");
        if(python!=null) {
            String code="import hashlib,sys\nh=hashlib.sha256()\nn=0\n"+
                        "for b in iter(lambda:sys.stdin.buffer.read(4194304),b''):\n"+
                        " h.update(b)\n n+=len(b)\nprint(n,h.hexdigest())\n";
            Process helper=new ProcessBuilder(python,"-I","-B","-S","-c",code)
                .redirectInput(bam.toFile()).redirectError(ProcessBuilder.Redirect.INHERIT).start();
            try(java.io.BufferedReader reader=new java.io.BufferedReader(
                    new java.io.InputStreamReader(helper.getInputStream(),"US-ASCII"))) {
                String line=reader.readLine();
                need(line!=null && line.matches("[0-9]+ [0-9a-f]{64}") &&
                     reader.readLine()==null && helper.waitFor()==0,"Compressed digest process failed");
                String[] fields=line.split(" ");
                return new ResultHash(Long.parseLong(fields[0]),fields[1]);
            } finally { if(helper.isAlive())helper.destroyForcibly(); }
        }
        try(InputStream input=Files.newInputStream(bam)) {
            HCMappedStartGuard.CountedSHA sha=new HCMappedStartGuard.CountedSHA(input);
            byte[] data=new byte[4<<20];
            while(sha.read(data,0,data.length)>=0)
                if(Thread.currentThread().isInterrupted())throw new InterruptedIOException();
            return new ResultHash(sha.bytes,HCMappedStartGuard.hex(sha.digest.digest()));
        }
    }

    private void scan(int lanes,JsonObject result) throws Exception {
        int readers=Math.min(lanes,blocks.length);
        ExecutorService pool=Executors.newFixedThreadPool(Math.min(readers+1,lanes));
        CompletionService<Object> completion=new ExecutorCompletionService<>(pool);
        try {
            completion.submit(()->hash());
            for(int i=0;i<readers;++i)completion.submit(()->{worker();return null;});
            ResultHash digest=null;
            for(int i=0;i<=readers;++i) {
                Object value=completion.take().get();
                if(value!=null)digest=(ResultHash)value;
            }
            reduce();
            need(digest!=null && digest.bytes==Files.size(bam),"Incomplete compressed BAM digest");
            result.addProperty("full_bam_compressed_bytes_hashed",digest.bytes);
            result.addProperty("full_compressed_bam_sha256",digest.hex);
        } finally {
            pool.shutdownNow();
            need(pool.awaitTermination(60,TimeUnit.SECONDS),"HC guard executor did not drain");
        }
        result.addProperty("raw_records",records);
        result.addProperty("mapped_records_including_duplicates",records-unmapped);
        result.addProperty("unmapped_records",unmapped);
        result.addProperty("bai_expected_records",layout.expected);
        result.addProperty("physical_spans",blocks.length);
        result.addProperty("joined_start_boundaries",joined);
        result.addProperty("parallel_guard_workers",lanes);
        result.addProperty("guard_reader_tasks",readers);
        result.addProperty("scan_seconds",(System.nanoTime()-began)*1e-9);
        JsonArray rows=new JsonArray();
        for(int i=0;i<counts.length;++i)rows.add(counts[i].json(names.get(i),lengths.get(i)));
        result.add("per_contig",rows);
    }

    private void writeStarts(Path file,JsonObject result)throws Exception {
        overflow.sort(Comparator.<int[]>comparingInt(x->x[0]).thenComparingInt(x->x[1]));
        long[] checked=new long[counts.length];
        long calls=0;
        int ref=-1,pos=0;
        try(DataOutputStream out=new DataOutputStream(new BufferedOutputStream(
                Files.newOutputStream(file,StandardOpenOption.CREATE_NEW)))) {
            out.writeBytes("FHC50v1\n");
            for(int[] row:overflow) {
                need(row[0]>ref || (row[0]==ref && row[1]>pos),"Duplicate sampler start");
                ref=row[0];pos=row[1];
                ++checked[ref];
                calls=Math.addExact(calls,row[2]-50L);
                for(int value:row)out.writeInt(value);
            }
        }
        for(int i=0;i<counts.length;++i)
            need(checked[i]==counts[i].filterPassingRiskStarts,"Sampler start count differs");
        result.addProperty("replay_starts",overflow.size());
        result.addProperty("replay_draws",calls);
        result.addProperty("replay_sha256",HCMappedStartGuard.sha(file));
    }

    public static void main(String[] argv)throws Exception {
        long start=System.nanoTime();
        need(argv.length==7 || argv.length==8,"Expected guard arguments and optional sampler plan");
        if(argv.length==8)overflow=new ArrayList<>();
        int lanes=Integer.parseInt(argv[6]);
        need(lanes>=2 && lanes<=48,"Invalid HC guard worker count");
        Path bam=Paths.get(argv[0]).toRealPath(),fai=Paths.get(argv[1]).toRealPath();
        Path jar=Paths.get(argv[2]).toRealPath(),args=Paths.get(argv[4]).toRealPath();
        Path out=Paths.get(argv[5]),bai=Paths.get(argv[0]+".bai").toRealPath();
        need(!Files.exists(out) && Files.size(fai)<8L<<20 && Files.size(args)<256L<<10,
             "Unexpected guard output or input dimensions");
        Path[] inputs={bam,bai,fai,jar,args};
        List<JsonObject> identity=new ArrayList<>();
        for(Path path:inputs)identity.add(HCMappedStartGuard.identity(path));
        JsonArray command=new JsonParser().parse(new String(Files.readAllBytes(args),
                                                         StandardCharsets.UTF_8)).getAsJsonArray();
        JsonObject result=new JsonObject();
        result.add("mapped_nonduplicate_bound_proof",
                   HCMappedStartGuard.proveDefaultUpperBound(jar,argv[3],command,bam,fai));
        need(BlockCompressedInputStream.checkTermination(bam.toFile())==
             BlockCompressedInputStream.FileTermination.HAS_TERMINATOR_BLOCK,"BAM EOF terminator missing");
        HCParallelGuard guard=new HCParallelGuard(bam,bai,fai,lanes);
        guard.scan(lanes,result);
        if(overflow!=null)guard.writeStarts(Paths.get(argv[7]),result);
        result.addProperty("fai_sha256",HCMappedStartGuard.sha(fai));
        result.addProperty("bai_sha256",HCMappedStartGuard.sha(bai));
        result.addProperty("command_sha256",HCMappedStartGuard.sha(args));
        for(int i=0;i<inputs.length;++i)
            need(identity.get(i).equals(HCMappedStartGuard.identity(inputs[i])),"Guard input changed");
        result.add("bam_identity",identity.get(0));
        result.addProperty("status","complete_original_HTSJDK_guard_not_parallel_scientific_equivalence");
        result.addProperty("actual_exit",0);
        result.addProperty("all_HTSJDK_visible_records_scanned_once",true);
        result.addProperty("HTSJDK_BGZF_CRC_validation_enabled",true);
        result.addProperty("BGZF_final_terminator_checked",true);
        result.addProperty("does_not_prove_all_RNG_calls_absent",true);
        result.addProperty("exact_filter_chain_scope","original GATK default HC filters + IUPAC pretransform; fixed command only, posttransform identity; count only, no analysis");
        result.addProperty("whole_seconds",(System.nanoTime()-start)*1e-9);
        Files.write(out,(new GsonBuilder().setPrettyPrinting().create().toJson(result)+"\n")
                    .getBytes(StandardCharsets.UTF_8),StandardOpenOption.CREATE_NEW);
    }
}
