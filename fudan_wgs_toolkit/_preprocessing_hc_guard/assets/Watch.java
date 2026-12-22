package org.fudan.wgs.hc.guard;

import java.util.*;
import java.security.*;
import java.util.concurrent.atomic.AtomicLong;
import org.broadinstitute.hellbender.utils.read.GATKRead;

/** Hash actual (reference, start, bound, draw) words without retaining any reads. */
public final class Watch {
    static volatile boolean loaded,failed;
    static volatile int drawsInstrumented,gettersInstrumented,resetsInstrumented;
    static final AtomicLong queries=new AtomicLong(),resets=new AtomicLong();
    static final Map<String,Integer> ordinals=new HashMap<>();
    static final MessageDigest observed=sha();
    static Random expectedRandomObject;
    static long observedCount;
    static MessageDigest sha(){
        try {return MessageDigest.getInstance("SHA-256");}
        catch(Exception e){throw new RuntimeException(e);}
    }
    public static void query(){queries.incrementAndGet();}
    public static void reset(){resets.incrementAndGet();}
    static void word(MessageDigest h,int n){
        h.update((byte)(n>>>24));h.update((byte)(n>>>16));h.update((byte)(n>>>8));h.update((byte)n);
    }
    static void note(MessageDigest h,int ref,int pos,int bound,int value){
        word(h,ref);word(h,pos);word(h,bound);word(h,value);
    }
    public static synchronized int draw(Random rng,int bound,GATKRead read) {
        int value=rng.nextInt(bound);
        if(rng!=expectedRandomObject)failed=true;
        Integer ref=ordinals.get(read.getAssignedContig());
        if(ref==null)failed=true;
        note(observed,ref==null?-1:ref,read.getAssignedStart(),bound,value);
        observedCount++;
        return value;
    }
}
