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
    sources[pileup.ENGINE] = _replace(
        engine, 'givenAlleles.isEmpty() && region.size() == 0',
        'givenAlleles.isEmpty() && (originalSize < 0 ? region.size() : originalSize) == 0')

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
                                                  java.nio.file.Paths.get(receipt));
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
