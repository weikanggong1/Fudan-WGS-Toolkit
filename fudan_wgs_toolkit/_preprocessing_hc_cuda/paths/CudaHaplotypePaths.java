package org.broadinstitute.hellbender.tools.walkers.haplotypecaller.graphs;

import java.util.*;

/** Generate complete paths on small sequence DAGs only. Each sink path has
 * a unique rank in DFS order. Subtree sizes let CUDA unrank all paths at
 * once. If the original best-first search could truncate a path or would
 * have to break a tie, let it handle that graph unchanged. */
final class CudaHaplotypePaths {
    private static final int MAX_VERTICES=128, MAX_EDGES=512, MAX_PATHS=128, MAX_BASES=16384;
    private static final int MIN_PATHS=Integer.getInteger("fudan.hc.pathMin",2);
    private static native int generate(int[] layout, double[] penalties, byte[] bases,
            int[] routes, double[] scores, byte[] sequences);
    private static final class Built<V extends BaseVertex,E extends BaseEdge> extends KBestHaplotype<V,E> {
        private final byte[] sequence;
        Built(KBestHaplotype<V,E> start, List<E> route, double score, byte[] bases) {
            super(start,route,score);
            sequence=bases;
        }
        @Override public byte[] getBases() { return sequence.clone(); }
    }

    // Only count paths to the requested sink. A cycle, including an
    // unexpected back edge after graph cleaning, rejects the fast path.
    private static int count(int[] x,int u,int n,int limit) {
        final int i=5+4*u;
        if (x[i+3]!=0) return x[i+3];
        x[i+3]=-1;
        if (u==x[4]) return x[i+3]=1;
        int sum=0;
        for(int e=x[i]; e<x[i+1]; ++e) {
            int k=count(x,x[5+4*n+e],n,limit);
            if (k<0 || k>limit-sum) return -1;
            sum+=k;
        }
        // Reject non-productive branches to avoid different prefix budgets.
        if (sum==0) return -1;
        return x[i+3]=sum;
    }

    static <V extends BaseVertex,E extends BaseEdge> List<KBestHaplotype<V,E>> find(
            BaseGraph<V,E> graph,Set<V> from,Set<V> to,int limit) {
        int n=graph.vertexSet().size(),m=graph.edgeSet().size();
        if (graph.getClass()!=SeqGraph.class || from.size()!=1 || to.size()!=1 ||
                n<2 || n>MAX_VERTICES || m>MAX_EDGES || limit<MIN_PATHS) return null;
        V start=from.iterator().next(),sink=to.iterator().next();
        if (start.equals(sink)) return null;
        List<V> vertices=new ArrayList<>(graph.vertexSet());
        Map<V,Integer> map=new HashMap<>(n*2);
        int size=0;
        for(int i=0;i<n;++i) {
            V v=vertices.get(i);
            if (v.getClass()!=SeqVertex.class || v.length()>MAX_BASES-size) return null;
            size+=v.length(); map.put(v,i);
        }
        if (size==0 || !map.containsKey(start) || !map.containsKey(sink)) return null;
        final int[] x=new int[5+4*n+m];
        x[0]=n; x[1]=m; x[2]=size; x[3]=map.get(start); x[4]=map.get(sink);
        List<E> edges=new ArrayList<>(m);
        int[] multiplicities=new int[n];
        int pos=0;
        for(int u=0;u<n;u++) {
            final V v=vertices.get(u);
            int off=5+4*u;
            x[off]=edges.size();
            long total=0;
            for(E e: graph.outgoingEdgesOf(v)) {
                if(e.getMultiplicity()<=0) return null;
                total+=e.getMultiplicity();
                x[5+4*n+edges.size()]=map.get(graph.getEdgeTarget(e));
                edges.add(e);
            }
            if(total>Integer.MAX_VALUE) return null;
            multiplicities[u]=(int)total;
            x[off+1]=edges.size();
            x[off+2]=pos;
            pos+=v.length();
        }
        if(edges.size()!=m) return null;
        int paths=count(x,x[3],n,Math.min(limit,MAX_PATHS));
        if(paths<Math.max(MIN_PATHS,2)) return null;
        byte[] bases=new byte[size];
        double[] penalty=new double[m];
        for(int u=0;u<n;u++){
            V v=vertices.get(u);
            System.arraycopy(v.getSequence(),0,bases,x[5+4*u+2],v.length());
            for(int e=x[5+4*u];e<x[5+4*u+1];e++)
                penalty[e]=KBestHaplotype.computeLogPenaltyScore(edges.get(e).getMultiplicity(),multiplicities[u]);
        }
        int[] routes=new int[paths*(n+2)];
        byte[] sequences=new byte[paths*size];
        double[] scores=new double[paths];
        int used=generate(x,penalty,bases,routes,scores,sequences);
        if(used!=paths) throw new IllegalStateException("Incomplete CUDA path batch");
        List<KBestHaplotype<V,E>> out=new ArrayList<>(paths);
        KBestHaplotype<V,E> root=new KBestHaplotype<>(start,graph);
        for(int j=0;j<paths;++j) {
            int a=j*(n+2),len=routes[a],k=routes[a+1];
            if(k<1 || k>=n || len<0 || len>size || !Double.isFinite(scores[j]))
                throw new IllegalStateException("Invalid CUDA haplotype");
            List<E> path=new ArrayList<>(k);
            int cur=x[3];
            for(int z=0;z<k;z++) {
                int e=routes[a+2+z];
                if(e<x[5+4*cur] || e>=x[5+4*cur+1]) throw new IllegalStateException("Broken graph route");
                path.add(edges.get(e)); cur=x[5+4*n+e];
            }
            if(cur!=x[4]) throw new IllegalStateException("Incorrect sink");
            out.add(new Built<>(root,path,scores[j],Arrays.copyOfRange(sequences,j*size,j*size+len)));
        }
        out.sort((a,b)->Double.compare(b.score(),a.score()));
        for(int j=1;j<paths;j++) if(out.get(j).score()==out.get(j-1).score())return null;
        return out;
    }
}
