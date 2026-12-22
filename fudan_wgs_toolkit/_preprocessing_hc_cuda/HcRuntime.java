package org.fudan.wgs.hc;

import java.util.concurrent.atomic.AtomicLongArray;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.nio.charset.StandardCharsets;
import java.io.IOException;
import java.util.Locale;

public final class HcRuntime {
    private static final AtomicLongArray cpu=new AtomicLongArray(4);
    private static final java.util.concurrent.atomic.AtomicLong usedPaths=new java.util.concurrent.atomic.AtomicLong();
    public static void acceptPaths(int n) { usedPaths.getAndAdd(n); }
    private static final int flags=Integer.getInteger("fudan.hc.flags",0);
    private static native long[] snapshot();
    private static native String deviceName();
    static {
        if (flags<0 || flags>15) throw new IllegalArgumentException("Invalid HC flags");
        if (flags!=0) {
            System.load(System.getProperty("fudan.hc.library"));
            final String report=System.getProperty("fudan.hc.report");
            if (report==null || Files.exists(Paths.get(report))) throw new IllegalStateException("HC report must be a new file");
            Runtime.getRuntime().addShutdownHook(new Thread(() -> write(report)));
        }
    }
    private HcRuntime() {}
    public static boolean enabled(int i) { return (flags & (1<<i))!=0; }
    public static void fallback(int i,long units) {
        if(units<0) throw new IllegalArgumentException("Invalid fallback count");
        if(enabled(i)) cpu.getAndAdd(i,units);
    }
    private static void write(String report) {
        final long[] s=snapshot();
        final StringBuilder json=new StringBuilder("{\"schema\":1,\"mask\":").append(flags)
            .append(",\"gpu_uuid\":\"").append(deviceName()).append("\",\"stages\":[");
        for(int i=0;i<4;++i) {
            if (i>0) json.append(',');
            json.append(String.format(Locale.ROOT,
                "{\"gpu_units\":%d,\"kernel_launches\":%d,\"peak_device_bytes\":%d,\"cpu_units\":%d}",
                s[i*3],s[i*3+1],s[i*3+2],cpu.get(i)));
        }
        try {
            Files.write(Paths.get(report),json.append("],\"used_paths\":").append(usedPaths.get()).append("}\n").toString().getBytes(StandardCharsets.US_ASCII),
                        StandardOpenOption.CREATE_NEW, StandardOpenOption.WRITE);
        } catch (IOException e) { throw new IllegalStateException("Cannot write HC report",e); }
    }
}
