"""Pipeline a pinned single-sample HC traversal without splitting its regions."""
from . import pileup

CALLER = pileup.ROOT + 'HaplotypeCaller.java'
SOURCES = {CALLER: 'a7911c6ba7e348bf9d78f153c4de2a087ab93ddd3ea843fdfcbffe9d67815a0b'}


def _replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Unexpected ordered HC handoff in the pinned source")
    return source.replace(old, new)


def patch(sources):
    # The traversal thread calls exactly the finalizer that the pinned engine
    # uses for both active and inactive regions.  It clips, copies and resolves
    # overlapping reads before handoff. The walker owns the original reads and
    # may visit them again in the padded flanks of subsequent regions.
    header = ('    public List<VariantContext> callRegion(final AssemblyRegion region, '
              'final FeatureContext features, final ReferenceContext referenceContext) {')
    engine = _replace(sources[pileup.ENGINE], header, header + """
        return fudanCall(region, features, referenceContext, -1);
    }

    int fudanPrepare(final AssemblyRegion region) {
        if (hcArgs.sampleNameToUse != null || hcArgs.justDetermineActiveRegions ||
                !emitReferenceConfidence() || samplesList.numberOfSamples() != 1 ||
                hcArgs.alleles != null || hcArgs.standardArgs.genotypeArgs.supportVariants != null ||
                region.isFinalized()) {
            throw new IllegalStateException("Unexpected HC region or sample scope");
        }
        final int originalSize = region.size();
        AssemblyBasedCallerUtils.finalizeRegion(region, hcArgs.assemblerArgs.errorCorrectReads,
                hcArgs.dontUseSoftClippedBases, minTailQuality, readsHeader, samplesList,
                !hcArgs.doNotCorrectOverlappingBaseQualities, hcArgs.softClipLowQualityEnds);
        return originalSize;
    }

    List<VariantContext> fudanCall(final AssemblyRegion region, final FeatureContext features,
                                  final ReferenceContext referenceContext, final int originalSize) {
""")
    # The upstream empty-region branch looks at size *before* any clipping.
    # Its downstream calls to finalizeRegion are no-ops for a finalized region.
    engine = _replace(
        engine, 'givenAlleles.isEmpty() && region.size() == 0',
        'givenAlleles.isEmpty() && (originalSize < 0 ? region.size() : originalSize) == 0')

    # One owner for assembly + PairHMM, one for realignment + genotyping.
    # The continuation owns the region and likelihoods. It must not read
    # the producer's ReferenceContext after the next assembly has begun.
    start = engine.index('        if ( hcArgs.justDetermineActiveRegions )', engine.index('    List<VariantContext> fudanCall'))
    cut = engine.index('        // Realign reads to their best haplotype.', start)
    end = engine.index('\n    }\n\n    private boolean containsCalls', cut)
    first = engine[start:cut]
    if first.count('return NO_CALLS;') != 2 or first.count('return referenceModelForNoVariation(') != 5:
        raise ValueError("Unexpected early returns in the pinned HC engine")
    first = first.replace('return NO_CALLS;', 'return () -> NO_CALLS;').replace(
        'return referenceModelForNoVariation(', 'return () -> referenceModelForNoVariation(')
    first = _replace(first, 'logger, referenceReader, assemblyEngine, aligner,',
                     'logger, assemblyReader, assemblyEngine, aligner,')
    tail = engine[cut:end]
    if 'referenceContext' in tail or 'likelihoodCalculationEngine' in tail:
        raise ValueError("Unexpected state crossing the ordered call boundary")
    engine = engine[:start] + """
        return fudanAssemble(region, features, referenceContext, originalSize, referenceReader).get();
    }

    java.util.function.Supplier<List<VariantContext>> fudanAssemble(
            final AssemblyRegion region, final FeatureContext features,
            final ReferenceContext referenceContext, final int originalSize,
            final ReferenceSequenceFile assemblyReader) {
""" + first + """
        return () -> {
""" + tail + """
        };
""" + engine[end:]
    ref = ('    private List<VariantContext> referenceModelForNoVariation(final AssemblyRegion region, '
           'final boolean needsToBeFinalized, final List<VariantContext> VCpriors) {')
    sources[pileup.ENGINE] = _replace(engine, ref, ref + """
        return fudanReference(region, needsToBeFinalized, VCpriors, referenceReader);
    }

    void fudanWarmReference() {
        if (hcArgs.standardArgs.genotypeArgs.samplePloidy != 2)
            throw new IllegalStateException("Expected diploid reference confidence");
        referenceConfidenceModel.getIndelPLs(2, 0);
    }

    List<VariantContext> fudanReference(final AssemblyRegion region, final boolean needsToBeFinalized,
            final List<VariantContext> VCpriors, final ReferenceSequenceFile referenceReader) {
""")

    caller = _replace(sources[CALLER], '    private HaplotypeCallerEngine hcEngine;',
                      '    private HaplotypeCallerEngine hcEngine;\n    private FudanOrderedCalls fudanPipeline;')
    header = '        hcEngine.writeHeader(vcfWriter, sequenceDictionary, getDefaultToolVCFHeaderLines());'
    caller = _replace(caller, header, header + """
        final String receipt = System.getProperty("fudan.hc.pipeline.audit");
        if (receipt != null) {
            if (hcArgs.emitReferenceConfidence != ReferenceConfidenceMode.GVCF || hcArgs.dragenMode) {
                throw new IllegalStateException("Expected single-sample GVCF calling");
            }
            fudanPipeline = new FudanOrderedCalls(hcEngine, vcfWriter, referenceArguments.getReferencePath(),
                                                  java.nio.file.Paths.get(receipt),
                                                  () -> getReferenceReader(referenceArguments));
        }
""")
    call = '        hcEngine.callRegion(region, featureContext, referenceContext).forEach(vcfWriter::add);'
    caller = _replace(caller, call, """
        if (fudanPipeline != null) {
            fudanPipeline.submit(region, referenceContext, featureContext);
            return;
        }
""" + call)
    close = '    public void closeTool() {'
    sources[CALLER] = _replace(caller, close, """    public Object onTraversalSuccess() {
        if (fudanPipeline != null) fudanPipeline.finish(true);
        return super.onTraversalSuccess();
    }

    @Override
""" + close + """
        if (fudanPipeline != null) fudanPipeline.finish(false);
""")
