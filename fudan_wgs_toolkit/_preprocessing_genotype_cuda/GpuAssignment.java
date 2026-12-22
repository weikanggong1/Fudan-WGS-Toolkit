package org.fudan.wgs.genotype;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.jar.JarFile;

import htsjdk.variant.variantcontext.Allele;
import htsjdk.variant.variantcontext.Genotype;
import htsjdk.variant.variantcontext.GenotypeBuilder;
import htsjdk.variant.variantcontext.GenotypesContext;
import htsjdk.variant.variantcontext.VariantContext;
import org.broadinstitute.hellbender.Main;
import org.broadinstitute.hellbender.tools.walkers.genotyper.AlleleSubsettingUtils;
import org.broadinstitute.hellbender.tools.walkers.genotyper.GenotypeAssignmentMethod;
import org.broadinstitute.hellbender.utils.genotyper.GenotypePriorCalculator;
import org.objectweb.asm.ClassReader;
import org.objectweb.asm.ClassVisitor;
import org.objectweb.asm.ClassWriter;
import org.objectweb.asm.MethodVisitor;
import org.objectweb.asm.Opcodes;

/**
 * A version-bound local adapter for one sample and the default diploid prior.
 * No GATK classes are bundled. Only the final allele assignment call site is
 * redirected in a job-private classpath, never in the installed jar.
 */
public final class GpuAssignment {
    private static final String GT = "org/broadinstitute/hellbender/tools/walkers/genotyper/";
    private static final String ENGINE = GT + "GenotypingEngine.class";
    private static final String VC = "Lhtsjdk/variant/variantcontext/VariantContext;";
    private static final String HASH = "569b89af0f67fb1c97fd10bde2ef4d19bcb5c1929742ad52fb6671e4a2be718d";
    private static final Map<String, Integer> ranks = new HashMap<>();
    private static BufferedReader calls;
    private static int rank, pos, dose, quality;
    private static String ref, alt;
    private static long snps, indels, substitutions;
    private static long assigned, fallback, seen;
    private static boolean ready;

    private static void prepare(Path jar, Path dir) throws Exception {
        byte[] original;
        try (JarFile j = new JarFile(jar.toFile());
             java.io.InputStream is = j.getInputStream(j.getJarEntry(ENGINE))) {
            java.io.ByteArrayOutputStream data = new java.io.ByteArrayOutputStream();
            byte[] buf = new byte[8192];
            int n;
            while ((n = is.read(buf)) > 0) data.write(buf, 0, n);
            original = data.toByteArray();
        }
        StringBuilder sha = new StringBuilder();
        for (byte b : MessageDigest.getInstance("SHA-256").digest(original)) {
            sha.append(String.format("%02x", b & 255));
        }
        if (!HASH.contentEquals(sha)) throw new IllegalArgumentException("GATK 4.2 engine fingerprint mismatch");
        final int[] sites = {0};
        ClassReader reader = new ClassReader(original);
        ClassWriter writer = new ClassWriter(reader, ClassWriter.COMPUTE_MAXS);
        reader.accept(new ClassVisitor(Opcodes.ASM5, writer) {
            @Override public MethodVisitor visitMethod(int flags, String name, String desc, String sig, String[] ex) {
                MethodVisitor mv = super.visitMethod(flags, name, desc, sig, ex);
                if (!name.equals("calculateGenotypes") || !desc.startsWith("(" + VC)) return mv;
                return new MethodVisitor(Opcodes.ASM5, mv) {
                    @Override public void visitMethodInsn(int op, String owner, String name, String desc, boolean itf) {
                        if (op == Opcodes.INVOKESTATIC && owner.equals(GT + "AlleleSubsettingUtils")
                                && name.equals("subsetAlleles") && ++sites[0] == 2) {
                            // Local slot 1 holds the input VariantContext in the bound engine.
                            super.visitVarInsn(Opcodes.ALOAD, 1);
                            super.visitMethodInsn(op, "org/fudan/wgs/genotype/GpuAssignment",
                                    "assign", desc.replace(")", VC + ")"), false);
                        } else super.visitMethodInsn(op, owner, name, desc, itf);
                    }
                };
            }
        }, 0);
        if (sites[0] != 2) throw new IllegalStateException("Unexpected call sites");
        Path target = dir.resolve(ENGINE);
        Files.createDirectories(target.getParent());
        Files.write(target, writer.toByteArray());
    }

    private static boolean next() {
        try {
            String line = calls.readLine();
            if (line == null) return false;
            String[] fields = line.split("\t");
            if (fields.length != 6 || fields[2].isEmpty() || fields[3].isEmpty())
                throw new IllegalStateException("Invalid CUDA call shape");
            int r = Integer.parseInt(fields[0]), p = Integer.parseInt(fields[1]);
            if (r < rank || r == rank && p <= pos) throw new IllegalStateException("Unsorted CUDA calls");
            rank = r; pos = p;
            ref = fields[2]; alt = fields[3];
            dose = Integer.parseInt(fields[4]);
            quality = Integer.parseInt(fields[5]);
            if (dose<0 || dose>2 || quality<1 || quality>99) throw new IllegalStateException("Invalid CUDA call");
            seen++;
            return true;
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static GenotypesContext direct(GenotypesContext original, int ploidy,
            List<Allele> in, List<Allele> out, GenotypeAssignmentMethod method, VariantContext vc) {
        if (!ready || method != GenotypeAssignmentMethod.USE_PLS_TO_ASSIGN || ploidy!=2
                || original.size()!=1 || in.size()!=2 || out.size()!=2
                || !in.equals(out) || !vc.getAlleles().equals(in)) return null;
        Integer id = ranks.get(vc.getContig());
        if (id==null) throw new IllegalStateException("Unknown post-merge contig");
        final int r = id, p = vc.getStart();
        while (ready && (rank<r || rank==r && pos<p)) ready=next();
        if (!ready || r!=rank || p!=pos || !ref.equals(in.get(0).getBaseString())
                || !alt.equals(in.get(1).getBaseString())) return null;
        Genotype g = original.get(0);
        if (g.getPloidy()!=2 || !g.hasPL() || g.hasExtendedAttribute("SAC") || g.hasExtendedAttribute("PP")
                || (g.hasAD() && g.getAD().length!=2)) return null;
        // Retain exact uncapped GQ internally and check the CUDA prediction against
        // the engine's *post-merge* likelihoods before bypassing any CPU assignment.
        int[] pl = g.getPL();
        if (pl.length!=3 || pl[dose]!=0) return null;
        int raw = Math.min(pl[(dose+1)%3], pl[(dose+2)%3]);
        if (raw<=0 || Math.min(99,raw)!=quality) return null;
        Genotype result = new GenotypeBuilder(g)
                .alleles(Arrays.asList(out.get(dose==2 ? 1:0), out.get(dose==0 ? 0:1)))
                .GQ(quality==99 ? raw : quality).make();
        return GenotypesContext.create(result);
    }

    public static GenotypesContext assign(GenotypesContext original, int ploidy,
            List<Allele> in, List<Allele> out, GenotypePriorCalculator prior,
            GenotypeAssignmentMethod method, int depth, VariantContext vc) {
        GenotypesContext result = direct(original, ploidy, in, out, method, vc);
        if (result != null) {
            assigned++;
            if (ref.length()!=alt.length()) indels++;
            else if (ref.length()==1) snps++;
            else substitutions++;
            return result;
        }
        fallback++;
        return AlleleSubsettingUtils.subsetAlleles(original, ploidy, in, out, prior, method, depth);
    }

    public static void main(String[] args) throws Exception {
        if (args.length==3 && args[0].equals("--prepare")) {
            prepare(Paths.get(args[1]), Paths.get(args[2]));
            return;
        }
        if (args.length!=4) throw new IllegalArgumentException("Expected directory, FASTA, GVCF and output");
        Path dir = Paths.get(args[0]);
        for (String s : Files.readAllLines(dir.resolve("plan"), StandardCharsets.UTF_8))
            ranks.put(s.split("\t")[0], ranks.size());
        try (BufferedReader reader = Files.newBufferedReader(dir.resolve("0.calls"), StandardCharsets.US_ASCII)) {
            calls = reader;
            ready = next();
            new Main().instanceMain(new String[]{"GenotypeGVCFs", "-R", args[1], "-V", args[2], "-O", args[3]});
            while (ready) ready=next();
        }
        String stats = "{\"assigned\":" + assigned + ",\"fallback\":" + fallback + ",\"gpu_calls\":" + seen
                + ",\"snps\":" + snps + ",\"indels\":" + indels + ",\"mnps\":" + substitutions + "}\n";
        Files.write(dir.resolve("assigned.json"), stats.getBytes(StandardCharsets.US_ASCII));
    }
}
