package org.fudan.wgs.hc.guard;

import com.google.gson.*;
import java.io.*;
import java.lang.management.ManagementFactory;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.security.MessageDigest;
import java.util.*;
import org.broadinstitute.hellbender.Main;
import org.broadinstitute.hellbender.utils.Utils;
import org.broadinstitute.hellbender.utils.downsampling.ReservoirDownsampler;

/**
 * Whole-contig GVCF only. Reproduce Java's original sequence of bounded
 * nextInt calls, including rejection sampling, before entering the original
 * Main. No seed substitution. The controller independently computes the
 * expected draws and requires the exact observed digest after JVM exit.
 */
public final class Replay {
    static void check(boolean ok,String message) {
        if(!ok)throw new IllegalArgumentException(message);
    }

    static String hex(byte[] bytes) {
        StringBuilder sb=new StringBuilder();
        for(byte b:bytes)sb.append(String.format("%02x",b&255));
        return sb.toString();
    }

    static String fingerprint(Random rng) throws Exception {
        ByteArrayOutputStream bytes=new ByteArrayOutputStream();
        try(ObjectOutputStream out=new ObjectOutputStream(bytes)){out.writeObject(rng);}
        return hex(Watch.sha().digest(bytes.toByteArray()));
    }

    static String text(JsonObject value,String name) {
        return value.get(name).getAsString();
    }

    static Path origin(Class<?> type) throws Exception {
        return Paths.get(type.getProtectionDomain().getCodeSource().getLocation().toURI()).toRealPath();
    }

    static byte[] checkedFile(JsonObject binding,int max) throws Exception {
        Path p=Paths.get(text(binding,"path"));
        check(Files.size(p)<=max,"Oversize input to ordered HC replay");
        byte[] b=Files.readAllBytes(p);
        check(hex(Watch.sha().digest(b)).equals(text(binding,"sha256")),"Changed replay file");
        return b;
    }

    static void verifyCommand(JsonObject plan,JsonObject task,String[] argv,int lo,int hi) throws Exception {
        Path gatk=Paths.get(text(plan,"gatk")).toRealPath();
        Path adapter=Paths.get(text(plan,"adapter")).toRealPath();
        check(origin(Utils.class).equals(gatk) && origin(Main.class).equals(gatk) &&
              origin(ReservoirDownsampler.class).equals(gatk) && origin(Replay.class).equals(adapter) &&
              origin(ReplayAgent.class).equals(adapter) && origin(Watch.class).equals(adapter),
              "Incorrect original or observer class origin");
        Gson gson=new Gson();
        // JDK 8 also appends the premain JAR to the application class path.
        String declared=text(task,"classpath"),runtime=System.getProperty("java.class.path");
        check(gson.toJsonTree(argv).equals(task.get("argv")) &&
              gson.toJsonTree(ManagementFactory.getRuntimeMXBean().getInputArguments()).equals(task.get("jvm")) &&
              (runtime.equals(declared) || runtime.equals(declared+File.pathSeparator+text(plan,"adapter"))),
              "Unexpected HC, JVM or classpath arguments");
        JsonObject interval=task.getAsJsonObject("interval");
        check(argv[0].equals("HaplotypeCaller") && argv[argv.length-2].equals("-L") &&
              argv[argv.length-1].equals(text(interval,"path")),"Unexpected interval list");
        String rows=new String(checkedFile(interval,64<<20),StandardCharsets.UTF_8);
        int ref=lo;
        JsonArray dict=plan.getAsJsonArray("dictionary");
        for(String line:rows.split("\n")) {
            if(line.startsWith("@"))continue;
            JsonArray entry=dict.get(ref).getAsJsonArray();
            String full=entry.get(0).getAsString()+"\t1\t"+entry.get(1).getAsInt()+"\t+\twhole_contig_"+ref;
            check(line.equals(full),"Expected consecutive complete contigs");
            ++ref;
        }
        check(ref==hi+1,"Incomplete worker interval list");
    }

    public static void main(String[] args) throws Exception {
        check(Watch.loaded,"Replay requires the bound RNG observer");
        JsonObject spec=new JsonObject();
        spec.addProperty("path",args[0]);
        spec.addProperty("sha256",args[1]);
        byte[] raw=checkedFile(spec,64<<20);
        JsonObject plan=new JsonParser().parse(new String(raw,StandardCharsets.UTF_8)).getAsJsonObject();
        int index=Integer.parseInt(args[2]);
        JsonObject task=plan.getAsJsonArray("workers").get(index).getAsJsonObject();
        Path out=Paths.get(text(task,"output"));
        int lo=task.get("lo").getAsInt(),hi=task.get("hi").getAsInt();
        JsonArray dict=plan.getAsJsonArray("dictionary");
        check(lo>=0 && lo<=hi && hi<dict.size() && !Files.exists(out),"Worker bounds or output");
        String[] argv=Arrays.copyOfRange(args,3,args.length);
        verifyCommand(plan,task,argv,lo,hi);
        for(int i=0;i<dict.size();i++) {
            String name=dict.get(i).getAsJsonArray().get(0).getAsString();
            check(Watch.ordinals.put(name,i)==null,"Duplicate dictionary entry");
        }
        Random actual=Utils.getRandomGenerator(),oracle=new Random(47382911L);
        Watch.expectedRandomObject=actual;
        String initial=fingerprint(actual);
        check(initial.equals(fingerprint(oracle)),"Unexpected initial GATK RNG state");
        long prefix=0,calls=0;
        MessageDigest target=Watch.sha();
        String begin=null;
        byte[] binary=checkedFile(plan.getAsJsonObject("starts"),64<<20);
        try(DataInputStream input=new DataInputStream(new ByteArrayInputStream(binary))) {
            check(input.readLong()==0x464843353076310aL,"Invalid HC start list");
            int prevRef=-1,prevPos=0;
            while(input.available()>0) {
                int ref=input.readInt(),pos=input.readInt(),n=input.readInt();
                check(ref>=0 && ref<dict.size() && pos>0 && n>50 && n<Integer.MAX_VALUE &&
                      (ref>prevRef || (ref==prevRef && pos>prevPos)),"Invalid HC start");
                prevRef=ref;prevPos=pos;
                if(ref>hi)break;
                if(ref<lo) {
                    for(int i=51;i<=n;i++) {
                        check(actual.nextInt(i)==oracle.nextInt(i),"RNG prefix differs");
                        ++prefix;
                    }
                } else {
                    if(begin==null)begin=fingerprint(oracle);
                    for(int i=51;i<=n;i++) {
                        Watch.note(target,ref,pos,i,oracle.nextInt(i));
                        ++calls;
                    }
                }
            }
        }
        if(begin==null)begin=fingerprint(oracle);
        String end=fingerprint(oracle),expectedTrace=hex(target.digest());
        check(begin.equals(fingerprint(actual)) && prefix==task.get("prefix").getAsLong() &&
              calls==task.get("calls").getAsLong() && expectedTrace.equals(text(task,"trace")),
              "Ordered RNG schedule does not match original java.util.Random");
        JsonObject proof=new JsonObject();
        proof.addProperty("plan",args[1]);
        proof.addProperty("worker",index);
        proof.addProperty("lo",lo);proof.addProperty("hi",hi);
        proof.addProperty("prefix",prefix);
        proof.addProperty("initial",initial);
        proof.addProperty("begin",begin);
        proof.addProperty("expected_end",end);
        final long count=calls;
        // Original Main may exit the VM directly. Missing/failed evidence is
        // a hard error in the parent even if the child reports status zero.
        Runtime.getRuntime().addShutdownHook(new Thread(()->{
            try {
                String observedEnd=fingerprint(actual);
                String trace=hex(Watch.observed.digest());
                long getters=Watch.queries.get()-1; // exclude this launcher's one access
                proof.addProperty("end",observedEnd);
                proof.addProperty("trace",trace);
                proof.addProperty("calls",Watch.observedCount);
                proof.addProperty("getters",getters);
                proof.addProperty("resets",Watch.resets.get());
                proof.addProperty("draw_sites",Watch.drawsInstrumented);
                proof.addProperty("get_sites",Watch.gettersInstrumented);
                proof.addProperty("reset_sites",Watch.resetsInstrumented);
                boolean ok=!Watch.failed && Watch.gettersInstrumented==1 && Watch.resetsInstrumented==1 &&
                    Watch.drawsInstrumented==1 && getters==count && Watch.resets.get()==0 &&
                    Watch.observedCount==count && trace.equals(expectedTrace) && observedEnd.equals(end);
                proof.addProperty("verified",ok);
                Files.write(out,(new Gson().toJson(proof)+"\n").getBytes(StandardCharsets.UTF_8),
                            StandardOpenOption.CREATE_NEW);
            } catch(Throwable failure){failure.printStackTrace();}
        }));
        Main.main(argv);
    }
}
