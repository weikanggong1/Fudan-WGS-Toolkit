package org.fudan.wgs.hc.guard;

import java.security.ProtectionDomain;
import java.lang.instrument.*;
import org.objectweb.asm.*;

/** Observe only the pinned RNG accessor, reset and reservoir nextInt call sites. */
public final class ReplayAgent implements ClassFileTransformer {
    static final String BASE="org/broadinstitute/hellbender/utils/";
    static final String READ=BASE+"read/GATKRead";
    static final String WATCH="org/fudan/wgs/hc/guard/Watch";
    public static void premain(String args, Instrumentation instrument) {
        if(Watch.loaded)throw new IllegalStateException("Duplicate replay agent");
        Watch.loaded=true;
        instrument.addTransformer(new ReplayAgent(),false);
    }
    public byte[] transform(ClassLoader loader,String name,Class<?> type,ProtectionDomain domain,byte[] bytes){
        boolean reservoir=(BASE+"downsampling/ReservoirDownsampler").equals(name);
        boolean utils=(BASE+"Utils").equals(name);
        if(!(reservoir || utils))return null;
        try {
            ClassReader in=new ClassReader(bytes);
            ClassWriter out=new ClassWriter(in,ClassWriter.COMPUTE_MAXS);
            in.accept(new ClassVisitor(Opcodes.ASM5,out) {
                public MethodVisitor visitMethod(int flags,String m,String desc,String sig,String[] thrown) {
                    MethodVisitor next=super.visitMethod(flags,m,desc,sig,thrown);
                    final boolean query=utils && m.equals("getRandomGenerator") && desc.equals("()Ljava/util/Random;");
                    final boolean reset=utils && m.equals("resetRandomGenerator");
                    final boolean draw=reservoir && m.equals("submit") && desc.equals("(L"+READ+";)V");
                    if(!(query||reset||draw))return next;
                    return new MethodVisitor(Opcodes.ASM5,next) {
                        public void visitCode(){
                            super.visitCode();
                            if(query || reset) {
                                super.visitMethodInsn(Opcodes.INVOKESTATIC,WATCH,query?"query":"reset","()V",false);
                                if(query)Watch.gettersInstrumented++; else Watch.resetsInstrumented++;
                            }
                        }
                        public void visitMethodInsn(int op,String owner,String method,String descriptor,boolean itf){
                            if(draw && op==Opcodes.INVOKEVIRTUAL && owner.equals("java/util/Random") &&
                                   method.equals("nextInt") && descriptor.equals("(I)I")) {
                                super.visitVarInsn(Opcodes.ALOAD,1);
                                super.visitMethodInsn(Opcodes.INVOKESTATIC,WATCH,"draw",
                                          "(Ljava/util/Random;IL"+READ+";)I",false);
                                Watch.drawsInstrumented++;
                            } else super.visitMethodInsn(op,owner,method,descriptor,itf);
                        }
                    };
                }
            },0);
            return out.toByteArray();
        } catch(Throwable e) {
            Watch.failed=true;
            e.printStackTrace();
            return null;
        }
    }
}
