"""Preserve pinned GATK PL rounding and cache repeated single-sample terms."""
ROOT='org/broadinstitute/hellbender/tools/walkers/haplotypecaller/'
MODEL=ROOT+'ReferenceConfidenceModel.java'
ENGINE=ROOT+'HaplotypeCallerEngine.java'
SOURCES={MODEL:'fe31eb4b83784888862734b33660450fd4413dc6c63318d2b83b989be6cf9a8f',
         ENGINE:'e89f1acb82a573879f4a7ebfc9bb4655eb1d8d4044bd15cbb3f62ef7af87194b'}

def _one(text,needle,add):
    if text.count(needle)!=1:raise ValueError('Unexpected GATK activity likelihood interface')
    return text.replace(needle,needle+add)

def patch(sources):
    m=_one(sources[MODEL],'public class ReferenceConfidenceModel {', """
    private final boolean fudanDiploid = org.fudan.wgs.hc.HcRuntime.enabled(0);
    private static final class FudanTerms {
        // Precompute only the two possible contributions per Phred quality.
        // The caller still adds them in exactly the original pileup order.
        static final double[] values=make();
        private static double[] make() {
            final double[] v=new double[94*6];
            final double logTwo=MathUtils.log10(2);
            for (int q=1;q<=93;q++) {
                double m=QualityUtils.qualToProbLog10((byte)q);
                double e=QualityUtils.qualToErrorProbLog10((byte)q)+MathUtils.LOG10_ONE_THIRD;
                for(int alt=0;alt<=1;alt++) {
                    int off=6*q+3*alt;
                    double ref=alt==0?m:e, nonref=alt==0?e:m;
                    v[off]=ref+logTwo;
                    v[off+1]=MathUtils.approximateLog10SumLog10(ref+MathUtils.log10(1),nonref+MathUtils.log10(1));
                    v[off+2]=nonref+logTwo;
                }
            }
            return v;
        }
    }
""")
    m=_one(m,'            readCount++;', """
            // Interior bases cannot border a deletion, insertion or soft clip.
            // Keep GATK's checks and clip statistics on both CIGAR boundaries.
            if (fudanDiploid && likelihoodCount==3 && qual>0 && qual<=93 &&
                    p.getClass()==PileupElement.class && !p.atStartOfCurrentCigar() &&
                    !p.atEndOfCurrentCigar() && !p.isDeletion()) {
                fudanAdd(result,qual,p.getBase()!=refBase);
                continue;
            }
""")
    a=m.index('        final double referenceLikelihood;',m.index('private void applyPileupElementRefVsNonRefLikelihoodAndCount('))
    b=m.index('        if (isAlt && hqSoftClips',a)
    sources[MODEL]=m[:a]+"""        if (fudanDiploid && likelihoodCount==3 && qual>0 && qual<=93) {
            fudanAdd(result,qual,isAlt);
        } else {
""" + m[a:b]+"""        }
""" +m[b:]
    e=_one(sources[ENGINE],'public final class HaplotypeCallerEngine implements AssemblyRegionEvaluator {', """
    private final boolean fudanProfile = org.fudan.wgs.hc.HcRuntime.enabled(0);
    private final long[] fudanKey = fudanProfile ? new long[8192] : null;
    private final double[] fudanPosterior = fudanProfile ? new double[8192] : null;

    // Posterior depends on this engine's fixed priors and the complete PL
    // triple. Hash collisions only evict entries, they never alias a value.
    // Reproduce the pinned HTSJDK maxPL and GLsToPLs rounding. Avoid
    // temporary arrays on hits. Other ploidy still uses the stock converter.
    private static int fudanPL(final double v, final double max) {
        return (int)Math.round(Math.min(-10.0*(v-max), (double)Integer.MAX_VALUE));
    }
    private double fudanActive(final double[] gl) {
        if (gl.length!=3)
            return activeRegionEvaluationGenotyperEngine.calculateSingleSampleRefVsAnyActiveStateProfileValue(
                GenotypeLikelihoods.fromPLs(GenotypeLikelihoods.fromLog10Likelihoods(gl).getAsPLs()).getAsVector());
        final double max=Math.max(Math.max(gl[0],gl[1]),gl[2]);
        final int p0=fudanPL(gl[0],max), p1=fudanPL(gl[1],max), p2=fudanPL(gl[2],max);
        if ((p0|p1|p2)>>>20 != 0)
            return activeRegionEvaluationGenotyperEngine.calculateSingleSampleRefVsAnyActiveStateProfileValue(
                GenotypeLikelihoods.fromPLs(new int[]{p0,p1,p2}).getAsVector());
        final long key=1L+p0+((long)p1<<20)+((long)p2<<40);
        final int bucket=(p0*7919+p1*5051+p2)&8191;
        if (fudanKey[bucket]!=key) {
            fudanPosterior[bucket]=activeRegionEvaluationGenotyperEngine.calculateSingleSampleRefVsAnyActiveStateProfileValue(
                GenotypeLikelihoods.fromPLs(new int[]{p0,p1,p2}).getAsVector());
            fudanKey[bucket]=key;
        }
        return fudanPosterior[bucket];
    }
""")
    marker='        final int ploidy = activeRegionEvaluationGenotyperEngine.getConfiguration().genotypeArgs.samplePloidy;'
    # Use the same split and the same GATK probability function. Avoid the
    # temporary GenotypeBuilder and context in the diploid, one-sample case.
    sources[ENGINE]=_one(e,marker, """
        if (fudanProfile && ploidy==2 && samplesList.numberOfSamples()==1) {
            // AlignmentContext returns the identical context under a
            // singleton key when a non-null sample name was supplied.
            final String sampleName=samplesList.getSample(0);
            AlignmentContext one=context;
            if (sampleName==null || context.getClass()!=AlignmentContext.class) {
                final Map<String,AlignmentContext> only=context.splitContextBySampleName(sampleName,readsHeader);
                one=only.size()==1 ? only.values().iterator().next() : null;
            }
            if (one!=null) {
                final MathUtils.RunningAverage clips=new MathUtils.RunningAverage();
                final double[] gl=((RefVsAnyResult)referenceConfidenceModel.calcGenotypeLikelihoodsOfRefVsAny(
                    ploidy,one.getBasePileup(),ref.getBase(),hcArgs.minBaseQualityScore,clips,false)).genotypeLikelihoods;
                final double prob=fudanActive(gl);
                return new ActivityProfileState(ref.getInterval(),prob,
                    clips.mean()>AVERAGE_HQ_SOFTCLIPS_HQ_BASES_THRESHOLD ? ActivityProfileState.Type.HIGH_QUALITY_SOFT_CLIPS :
                    ActivityProfileState.Type.NONE,clips.mean());
            }
        }
""")

    sources[MODEL]=_read_major(sources[MODEL])

# GATK 4.2 uses a sorted, single-sample, NO_DOWNSAMPLING LIBS stream
# for reference confidence. Accumulate across each read in that order.
# Only realigned diploid blocks without priors are eligible.
_READ_MAJOR = """
    private static void fudanAdd(final RefVsAnyResult s, final int q, final boolean alt) {
        final int o=6*q+(alt?3:0);
        final double[] v=FudanTerms.values, g=s.genotypeLikelihoods;
        if(alt) ++s.nonRefDepth; else ++s.refDepth;
        g[0]+=v[o]; g[1]+=v[o+1]; g[2]+=v[o+2];
    }

    private void fudanRegularRead(final GATKRead r, final int first, final int last,
            final byte[] ref, final int base, final RefVsAnyResult[] sums, final int[] counts,
            final int elementIndex) {
        final byte[] q=r.getBaseQualitiesNoCopy(), b=r.getBasesNoCopy();
        final int start=r.getStart(), lo=Math.max(first,start), hi=Math.min(last,r.getEnd());
        BitSet informative=null;
        // ReadUtils.isBaseInsideAdaptor rejects an interval at one end or
        // rejects nothing. Do not recompute the boundary for every base.
        if (lo>hi) return;
        final boolean clip=ReadUtils.isBaseInsideAdaptor(r,lo) || ReadUtils.isBaseInsideAdaptor(r,hi);
        for (int pos=lo;pos<=hi;pos++) {
            if (clip && ReadUtils.isBaseInsideAdaptor(r,pos)) continue;
            final int i=pos-first, j=pos-start;
            if (counts[i]<0) continue;
            final byte qual=q[j];
            if (qual>BASE_QUAL_THRESHOLD) {
                if (qual<=93) fudanAdd(sums[i],qual,b[j]!=ref[base+i]);
                else {
                    final PileupElement p=new PileupElement(r,j,r.getCigarElement(elementIndex),elementIndex,j);
                    applyPileupElementRefVsNonRefLikelihoodAndCount(ref[base+i],3,MathUtils.log10(2),sums[i],p,qual,null,true);
                }
            }
            if (counts[i]>MAX_N_INDEL_INFORMATIVE_READS) continue;
            if (informative==null) {
                readHasNoPlausibleIdealsOfSize(r,j,ref,base+i,indelInformativeDepthIndelSize,true);
                informative=(BitSet)r.getTransientAttribute(INDEL_INFORMATIVE_BASES_CACHE_ATTRIBUTE_NAME);
            }
            if (informative.get(j)) ++counts[i];
        }
    }

    private void fudanComplexRead(final GATKRead r, final int first, final int last,
            final byte[] ref, final int base, final RefVsAnyResult[] sums, final int[] counts) {
        // GATK itself advances complex CIGARs, applies the adaptor test,
        // and computes all modified offsets. LIBS includes D, excludes N.
        final org.broadinstitute.hellbender.utils.locusiterator.AlignmentStateMachine state=
            new org.broadinstitute.hellbender.utils.locusiterator.AlignmentStateMachine(r);
        for (CigarOperator op=state.stepForwardOnGenome();op!=null;op=state.stepForwardOnGenome()) {
            final int pos=state.getGenomePosition();
            if (pos>last) break;
            if (pos<first || op==CigarOperator.N || ReadUtils.isBaseInsideAdaptor(r,pos)) continue;
            final int i=pos-first;
            if (counts[i]<0) continue;
            final PileupElement p=state.makePileupElement();
            final byte qual=p.isDeletion()?REF_MODEL_DELETION_QUAL:p.getQual();
            if (p.isDeletion() || qual>BASE_QUAL_THRESHOLD)
                applyPileupElementRefVsNonRefLikelihoodAndCount(ref[base+i],3,MathUtils.log10(2),sums[i],p,qual,null,true);
            if(counts[i]<=MAX_N_INDEL_INFORMATIVE_READS && !p.isBeforeDeletionStart() && !p.isBeforeInsertion()
                    && !p.isDeletion() && readHasNoPlausibleIdealsOfSize(r,getCigarModifiedOffset(p),
                            ref,base+i,indelInformativeDepthIndelSize,true)) ++counts[i];
        }
    }

    private RefVsAnyResult[] fudanReference(final List<GATKRead> evidence, final SAMFileHeader header,
            final SimpleInterval span, final String sample, final byte[] ref, final int base, final int[] counts) {
        final int n=span.size(), first=span.getStart(), last=span.getEnd();
        if (sample==null || !sample.equals(samples.getSample(0)) || last==Integer.MAX_VALUE) return null;
        final List<GATKRead> reads=new ArrayList<>(evidence);
        reads.sort(new ReadCoordinateComparator(header));
        // Refuse a nonstandard input before changing the per-read cache.
        for (GATKRead r:reads) {
            if (r.getClass()!=SAMRecordToGATKReadAdapter.class || r.isUnmapped()
                  || !span.getContig().equals(r.getContig()) || r.getStart()<1 || r.getLength()<1
                  || r.getBaseQualityCount()!=r.getLength() || r.numCigarElements()<1
                  || !sample.equals(ReadUtils.getSampleName(r,header))) return null;
        }
        final RefVsAnyResult[] sums=new RefVsAnyResult[n];
        for (int i=0;i<n;i++) sums[i]=new RefVsAnyResult(3);
        for (GATKRead r:reads) {
            int l=0,h=r.numCigarElements()-1;
            if (l<h && r.getCigarElement(l).getOperator()==CigarOperator.H) ++l;
            if (l<h && r.getCigarElement(h).getOperator()==CigarOperator.H) --h;
            final CigarElement e=r.getCigarElement(l);
            if (l==h && e.getOperator()==CigarOperator.M && e.getLength()==r.getLength() &&
                    r.getEnd()-r.getStart()+1==e.getLength())
                fudanRegularRead(r,first,last,ref,base,sums,counts,l);
            else fudanComplexRead(r,first,last,ref,base,sums,counts);
        }
        final double log2=MathUtils.log10(2);
        for (int i=0;i<n;i++) {
            final RefVsAnyResult s=sums[i];
            final double d=s.getDP()*log2;
            for(int j=0;j<3;j++) s.genotypeLikelihoods[j]-=d;
            counts[i]=Math.min(MAX_N_INDEL_INFORMATIVE_READS,counts[i]);
        }
        return sums;
    }
"""

def _read_major(m):
    m=_one(m,'public class ReferenceConfidenceModel {',_READ_MAJOR)
    m=_one(m,'        final SimpleInterval refSpan = activeRegion.getSpan();', """
        if (fudanDiploid && ploidy==2 && samples.numberOfSamples()==1 &&
                getClass()==ReferenceConfidenceModel.class && USE_CACHED_READ_INDEL_INFORMATIVENESS_VALUES &&
                !applyPriors && VCpriors.isEmpty() && refSpan.size()<=65536) {
            final byte[] sequence=refHaplotype.getBases();
            final int skip=refSpan.getStart()-activeRegion.getPaddedSpan().getStart();
            final List<GATKRead> evidence=readLikelihoods.sampleEvidence(0);
            final String sample=readLikelihoods.getSample(0);
            final int[] counts=new int[refSpan.size()];
            // Skip exactly the starts emitted by GATK, including when calls
            // overlap. Never seed the read's indel cache at a skipped locus.
            final VariantContext[] calls=variantCalls.isEmpty()?null:new VariantContext[counts.length];
            if (calls!=null) for(int i=0;i<counts.length;i++) {
                final int pos=refSpan.getStart()+i;
                final SimpleInterval locus=new SimpleInterval(refSpan.getContig(),pos,pos);
                final VariantContext vc=GATKVariantContextUtils.getOverlappingVariantContext(locus,variantCalls);
                if (vc!=null && vc.getStart()==pos) {
                    calls[i]=vc;
                    counts[i]=-1;
                }
            }
            final RefVsAnyResult[] sites=fudanReference(evidence,activeRegion.getHeader(),refSpan,sample,sequence,skip,counts);
            if (sites!=null) {
                final List<VariantContext> out=new ArrayList<>(sites.length);
                for(int i=0;i<sites.length;i++) {
                    if (calls!=null && calls[i]!=null) {
                        out.add(calls[i]);
                        continue;
                    }
                    final int pos=refSpan.getStart()+i;
                    final SimpleInterval locus=new SimpleInterval(refSpan.getContig(),pos,pos);
                    out.add(fudanMake(ploidy,sequence,sample,skip+i,locus,false,VCpriors,sites[i],counts[i]));
                }
                for(GATKRead r:evidence) r.clearTransientAttribute(INDEL_INFORMATIVE_BASES_CACHE_ATTRIBUTE_NAME);
                return out;
            }
        }
""")
    start=m.index('        final Allele refAllele = Allele.create(refBase, true);',m.index('public VariantContext makeReferenceConfidenceVariantContext'))
    marker='doIndelRefConfCalc(ploidy, ref, pileup, refOffset, homRefCalc);'
    body=m[start:m.index('    public void doIndelRefConfCalc(',start)]
    if body.count(marker)!=1: raise ValueError('Unexpected reference confidence finalization')
    # Extract GATK's existing genotype and site construction. Keep the
    # ordinary path intact, including dispatch for subclasses and priors.
    helper="""
    private VariantContext fudanMake(final int ploidy, final byte[] ref,
            final String sampleName, final int refOffset, final Locatable curPos,
            final boolean applyPriors, final List<VariantContext> VCpriors,
            final RefVsAnyResult homRefCalc, final int n) {
        final byte refBase=ref[refOffset];
"""+body.replace(marker,'fudanIndel(ploidy,homRefCalc,n);')
    m=_one(m,'public class ReferenceConfidenceModel {',helper)
    a=m.index('        final GenotypeLikelihoods snpGLs =',m.index('    public void doIndelRefConfCalc('))
    b=m.index('    public void addGenotypeData(',a)
    marker='        final int nIndelInformativeReads = calcNReadsWithNoPlausibleIndelsReads(pileup, refOffset, ref, indelInformativeDepthIndelSize);'
    body=m[a:b]
    if body.count(marker)!=1: raise ValueError('Unexpected indel confidence calculation')
    return _one(m,'public class ReferenceConfidenceModel {', """
    private void fudanIndel(final int ploidy, final RefVsAnyResult homRefCalc, final int nIndelInformativeReads) {
"""+body.replace(marker,''))
