"""Pin and patch only the assembly-graph construction sites in GATK 4.2."""
_PACKAGE = "org/broadinstitute/hellbender/tools/walkers/haplotypecaller/readthreading/"
_GRAPH = _PACKAGE + "ReadThreadingGraph.java"
_PARENT = _PACKAGE + "AbstractReadThreadingGraph.java"
SOURCES = {
    _GRAPH: "431c690b83e037b85aaac306c2e8424537c6cf67b98026977935941628936bb0",
    _PARENT: "f3232b9d16ce87b20dd53c2ae6b87fb0a2543f27632e2715f52e4c752b105ee0",
}


def _once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError("Unexpected GATK read-threading graph layout")
    return text.replace(old, new)


def patch(sources):
    """Consume CUDA repeat labels and transitions during ordinary threading."""
    init = "        nonUniqueKmers = determineNonUniques(kmerSize, getAllPendingSequences());"
    graph = _once(sources[_GRAPH], init, """        final Collection<SequenceForKmers> batch = getAllPendingSequences();
        fudanBatch = FudanGraphBatch.prepare(kmerSize, batch, getClass() == ReadThreadingGraph.class);
        nonUniqueKmers = fudanBatch == null ? determineNonUniques(kmerSize, batch) : fudanBatch.repeats;""")
    built = "    protected boolean alreadyBuilt = false;"
    common = _once(sources[_PARENT], built, built + "\n    protected transient FudanGraphBatch fudanBatch;")
    start = "        final int startPos = findStart(seqForKmers);"
    common = _once(common, start, """        final FudanGraphBatch cache = fudanBatch;
        final int rowBase = cache == null ? 0 : cache.begin(seqForKmers);
""" + start)
    step = "vertex = extendChainByOne(vertex, seqForKmers.sequence, i, seqForKmers.count, seqForKmers.isRef);"
    common = _once(common, "            " + step, """            if (cache == null) {
                """ + step + """
            } else {
                final int edgeKey = cache.edgeKey(rowBase + i - 1);
                final MultiDeBruijnVertex hit = cache.follow(edgeKey, vertex, seqForKmers.count);
                if (hit == null) {
                    final MultiDeBruijnVertex before = vertex;
                    """ + step + """
                    cache.remember(edgeKey, before, vertex, getEdge(before, vertex));
                } else {
                    vertex = hit;
                }
            }""")
    finish = "        if (shouldRemoveReadsAfterGraphConstruction()) {"
    common = _once(common, finish, """        if (fudanBatch != null) {
            fudanBatch.finish();
            fudanBatch = null;
        }
""" + finish)
    sources[_GRAPH] = graph
    sources[_PARENT] = common
