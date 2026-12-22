"""Bounded, single-source/sink sequence DAGs. Leave complex graphs to GATK."""
_PATH='org/broadinstitute/hellbender/tools/walkers/haplotypecaller/graphs/GraphBasedKBestHaplotypeFinder.java'
SOURCES={_PATH:'fc6f3dfc7e7ee3e0acbfe45d573a8da5555596b2c1ceb9a06357091ce842a4a2'}

def patch(sources):
    marker='public List<KBestHaplotype<V, E>> findBestHaplotypes(final int maxNumberOfHaplotypes) {'
    if sources[_PATH].count(marker)!=1:
        raise ValueError('Unexpected GATK path enumeration interface')
    sources[_PATH]=sources[_PATH].replace(marker,marker+"""
        if (org.fudan.wgs.hc.HcRuntime.enabled(2)) {
            final List<KBestHaplotype<V,E>> candidates =
                CudaHaplotypePaths.find(graph, sources, sinks, maxNumberOfHaplotypes);
            if (candidates != null) {
                org.fudan.wgs.hc.HcRuntime.acceptPaths(candidates.size());
                return candidates;
            }
        }
""")
    tail='        return result;'
    if sources[_PATH].count(tail)!=1:
        raise ValueError('Unexpected K-best completion')
    sources[_PATH]=sources[_PATH].replace(tail,
        '        org.fudan.wgs.hc.HcRuntime.fallback(2,result.size());\n'+tail)
