"""Batch independent diploid likelihoods within one GATK 4.2 assembly region."""

_ENGINE = ("org/broadinstitute/hellbender/tools/walkers/haplotypecaller/"
           "HaplotypeCallerGenotypingEngine.java")
SOURCES = {_ENGINE: "962ed5f7ac3cc39a95cc871d5b256f84b38e96bfc1ed6764e167e0f6ed6b02ef"}


def _unique(text, marker):
    if text.count(marker) != 1:
        raise ValueError("Unexpected GATK genotyping control flow: " + marker[:55])
    return text.index(marker)


def patch(sources):
    """Retain the original caller, PL conversion, call order and annotations.

    Only independent sample likelihood generation is deferred. A barrier flushes
    all earlier events before either an unsupported event or physical phasing.
    """
    text = sources[_ENGINE]
    original_import = "import com.google.common.annotations.VisibleForTesting;"
    text = text.replace(original_import,
                        "import org.broadinstitute.hellbender.relocated.com.google.common.annotations.VisibleForTesting;")
    at_loop = _unique(text, "        for( final int loc : startPosKeySet ) {")
    at_gl = _unique(text, "            final GenotypesContext genotypes = calculateGLsForThisEvent(")
    at_call = _unique(text, "            final GenotypePriorCalculator gpc = resolveGenotypePriorCalculator(")
    at_end = _unique(text, "        }\n\n        final List<VariantContext> phasedCalls =")
    if not at_loop < at_gl < at_call < at_end or "FudanDiploidBatch" in text:
        raise ValueError("Unexpected GATK event loop or duplicate genotyping patch")
    original_gl = text[at_gl:at_call].strip()
    finish = text[at_call:at_end]
    if (not original_gl.endswith(");") or original_gl.count(";") != 1
            or "continue;" in finish or "break;" in finish or "return " in finish):
        raise ValueError("Unexpected GATK event completion logic")
    preamble = """
        final boolean fudanGL = org.fudan.wgs.hc.HcRuntime.enabled(3);
        final org.fudan.wgs.hc.FudanDiploidBatch fudanBatch =
            fudanGL && getClass() == HaplotypeCallerGenotypingEngine.class
            && genotypingModel.getClass() == IndependentSampleGenotypesModel.class
            && ploidy == 2 && readLikelihoods.numberOfSamples() == 1
            && !configuration.isSampleContaminationPresent() && !withBamOut
            && !HaplotypeCallerGenotypingDebugger.isEnabled() && !hcArgs.assemblerArgs.debugAssembly
            && !startPosKeySet.isEmpty()
            ? new org.fudan.wgs.hc.FudanDiploidBatch() : null;
"""
    # The callback captures immutable event snapshots. Keeping the upstream
    # completion block intact preserves deletion handling, genotyping priors,
    # annotation order and the haplotypes used for physical phasing.
    queue = """
            if (fudanBatch != null && mergedVC.getNAlleles() == readAlleleLikelihoods.numberOfAlleles()
                    && fudanBatch.accepts(readAlleleLikelihoods.sampleMatrix(0))) {
                final VariantContext stagedVC = mergedVC;
                final int stagedSize = mergedAllelesListSizeBeforePossibleTrimming;
                final AlleleLikelihoods<GATKRead, Allele> stagedReads = readAlleleLikelihoods;
                fudanBatch.submit(stagedReads.sampleMatrix(0),
                    new java.util.function.Consumer<htsjdk.variant.variantcontext.GenotypeLikelihoods>() {
                    @Override public void accept(final htsjdk.variant.variantcontext.GenotypeLikelihoods gl) {
                        final VariantContext mergedVC = stagedVC;
                        final int mergedAllelesListSizeBeforePossibleTrimming = stagedSize;
                        AlleleLikelihoods<GATKRead, Allele> readAlleleLikelihoods = stagedReads;
                        final GenotypesContext genotypes;
                        if (gl == null) {
                            """ + original_gl.replace("final GenotypesContext ", "", 1) + """
                        } else {
                            genotypes = GenotypesContext.create(1);
                            genotypes.add(new GenotypeBuilder(samples.getSample(0)).alleles(noCallAlleles)
                                .PL(gl.getAsPLs()).make());
                        }
""" + finish + """
                    }
                });
                continue;
            }
            if (fudanBatch != null) fudanBatch.flush();
            if (fudanGL) org.fudan.wgs.hc.FudanDiploidBatch.fallback(
                readAlleleLikelihoods.evidenceCount(), mergedVC.getNAlleles(), ploidy);
"""
    sources[_ENGINE] = (text[:at_loop] + preamble + text[at_loop:at_gl] + queue
                        + text[at_gl:at_end] + "        }\n"
                        + "        if (fudanBatch != null) fudanBatch.flush();\n"
                        + text[at_end + len("        }\n"):])
