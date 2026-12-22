"""Offline GATK 4.2 parity test. Set FUDAN_GATK_JAR to the pinned jar and
FUDAN_GATK_SOURCE to its src/main/java directory, with a JDK on PATH.
"""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from fudan_wgs_toolkit._preprocessing_hc_cuda import build


FIXTURE = """
package org.broadinstitute.hellbender.tools.walkers.haplotypecaller;
import java.util.*;
import htsjdk.samtools.*;
import htsjdk.variant.variantcontext.*;
import org.broadinstitute.hellbender.engine.AssemblyRegion;
import org.broadinstitute.hellbender.tools.walkers.genotyper.HomogeneousPloidyModel;
import org.broadinstitute.hellbender.utils.*;
import org.broadinstitute.hellbender.utils.genotyper.*;
import org.broadinstitute.hellbender.utils.haplotype.Haplotype;
import org.broadinstitute.hellbender.utils.pileup.ReadPileup;
import org.broadinstitute.hellbender.utils.read.*;

public class CheckConfidence {
    public static void main(String[] args) throws Exception {
        SAMFileHeader header=new SAMFileHeader();
        header.addSequence(new SAMSequenceRecord("contig",256));
        SAMReadGroupRecord group=new SAMReadGroupRecord("rg");
        group.setSample("sample");
        header.addReadGroup(group);
        IndexedSampleList samples=new IndexedSampleList("sample");
        HomogeneousPloidyModel pm=new HomogeneousPloidyModel(samples,2);
        ReferenceConfidenceModel stock=new ReferenceConfidenceModel(samples,header,10,0);
        ReferenceConfidenceModel fast=new ReferenceConfidenceModel(samples,header,10,0);
        java.lang.reflect.Field flag=ReferenceConfidenceModel.class.getDeclaredField("fudanDiploid");
        flag.setAccessible(true);
        flag.setBoolean(fast,true);
        if (!flag.getBoolean(fast) || flag.getBoolean(stock)) throw new AssertionError();
        Random random=new Random(124);
        String[] cigars={"80M","2S78M","30M3D50M","10M3I67M","78M2S","20M1D10M1I49M"};
        SimpleInterval span=new SimpleInterval("contig",28,131);
        SimpleInterval pad=new SimpleInterval("contig",1,220);
        for (int trial=0;trial<32;trial++) {
            AssemblyRegion region=new AssemblyRegion(span,pad,true,header);
            byte[] ref=new byte[pad.size()];
            for(int i=0;i<ref.length;i++) ref[i]=(byte)"ACTG".charAt(random.nextInt(4));
            Haplotype hap=new Haplotype(ref,true);
            List<GATKRead> reads=new ArrayList<>();
            for(int j=0;j<trial*4;j++) {
                SAMRecord r=new SAMRecord(header);
                r.setReferenceName("contig");
                r.setReadName("read"+j);
                r.setAlignmentStart(28+random.nextInt(65));
                r.setCigarString(cigars[j%cigars.length]);
                r.setAttribute("RG","rg");
                byte[] bases=Arrays.copyOfRange(ref,r.getAlignmentStart()-1,r.getAlignmentStart()+79);
                bases[j%80]='N';
                byte[] q=new byte[80];
                for (int i=0;i<q.length;i++) q[i]=(byte)random.nextInt(94);
                r.setReadBases(bases);
                r.setBaseQualities(q);
                reads.add(new SAMRecordToGATKReadAdapter(r));
            }
            reads.sort(new ReadCoordinateComparator(header));
            region.addAll(reads);
            AlleleLikelihoods<GATKRead,Haplotype> al=
                AssemblyBasedCallerUtils.createDummyStratifiedReadMap(hap,samples,header,region);
            for (ReadPileup p : AssemblyBasedCallerUtils.getPileupsOverReference(header,span,al,samples)) {
                byte base=ref[p.getLocation().getStart()-1];
                MathUtils.RunningAverage a=new MathUtils.RunningAverage(), b=new MathUtils.RunningAverage();
                RefVsAnyResult x=(RefVsAnyResult)stock.calcGenotypeLikelihoodsOfRefVsAny(2,p,base,(byte)6,a,false);
                RefVsAnyResult y=(RefVsAnyResult)fast.calcGenotypeLikelihoodsOfRefVsAny(2,p,base,(byte)6,b,false);
                if (x.refDepth!=y.refDepth || x.nonRefDepth!=y.nonRefDepth ||
                    !Arrays.equals(x.genotypeLikelihoods,y.genotypeLikelihoods) || Double.compare(a.mean(),b.mean())!=0)
                    throw new AssertionError("activity "+p.getLocation());
            }
            List<VariantContext> calls=new ArrayList<>();
            if (trial%3!=0) for (int pos : new int[]{28,50,52,86,131}) {
                Allele ra=Allele.create(Arrays.copyOfRange(ref,pos-1,pos+2),true);
                calls.add(new VariantContextBuilder("test","contig",pos,pos+2,
                          Arrays.asList(ra,Allele.NON_REF_ALLELE)).make());
            }
            List<VariantContext> a=stock.calculateRefConfidence(hap,Collections.singletonList(hap),
                pad,region,al,pm,calls,false,Collections.emptyList());
            List<VariantContext> b=fast.calculateRefConfidence(hap,Collections.singletonList(hap),
                pad,region,al,pm,calls,false,Collections.emptyList());
            if (a.size()!=span.size() || b.size()!=a.size()) throw new AssertionError("coverage");
            for(int i=0;i<a.size();i++) {
                VariantContext x=a.get(i),y=b.get(i);
                if (x==y) continue;
                if (!x.toString().equals(y.toString()) || x.getGenotype(0).getGQ()!=y.getGenotype(0).getGQ() ||
                    !Arrays.equals(x.getGenotype(0).getAD(),y.getGenotype(0).getAD()) ||
                    !Arrays.equals(x.getGenotype(0).getPL(),y.getGenotype(0).getPL()))
                    throw new AssertionError("confidence "+trial+"/"+i);
            }
        }
    }
}
"""


@unittest.skipUnless(os.getenv('FUDAN_GATK_JAR') and os.getenv('FUDAN_GATK_SOURCE'),
                     'Requires the local GATK 4.2 jar and source tree')
class ReferenceConfidence(unittest.TestCase):
    def test_activity_and_reference_calls(self):
        jar = Path(os.environ['FUDAN_GATK_JAR']).resolve()
        self.assertEqual(build.digest(jar), build.GATK_SHA)
        generated = build._sources_for_build(os.environ['FUDAN_GATK_SOURCE'])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            java = list(build.ROOT.rglob('*.java'))
            for name, code in dict(generated, **{'CheckConfidence.java': FIXTURE}).items():
                path = root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(code, encoding='utf-8')
                java.append(path)
            subprocess.run(['javac', '-proc:none', '-encoding', 'UTF-8', '-cp', jar,
                            '-d', root, *java], check=True)
            main = build.pileup.ROOT.replace('/', '.')+'CheckConfidence'
            subprocess.run(['java', '-cp', os.pathsep.join(map(str, [root, jar])), main], check=True)
