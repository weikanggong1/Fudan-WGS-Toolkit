package org.fnit.wgs;

import com.intel.gkl.pairhmm.IntelPairHmmOMP;
import org.broadinstitute.gatk.nativebindings.pairhmm.PairHMMNativeBinding;

/** Verify provider origin before accepting the build. Does not process reads. */
public final class PairHmmProviderCheck {
    public static void main(String[] arguments) throws Exception {
        if (!PairHMMNativeBinding.class.isAssignableFrom(IntelPairHmmOMP.class)) throw new IllegalStateException("Binding type mismatch");
        new IntelPairHmmOMP();
        boolean actualAdapter;
        try { IntelPairHmmOMP.class.getSuperclass().getDeclaredMethod("createNative", int.class, int.class); actualAdapter = true; }
        catch (NoSuchMethodException missing) { actualAdapter = false; }
        if (Boolean.parseBoolean(System.getProperty("fnit.pairhmm.expectAdapter", "false")) != actualAdapter) throw new IllegalStateException("Unexpected classpath provider origin");
        System.out.println("{\"status\":\"classpath_contract_passed\",\"scientific_validation\":false,\"provider_class\":\"" + IntelPairHmmOMP.class.getName() + "\"}");
    }
}
