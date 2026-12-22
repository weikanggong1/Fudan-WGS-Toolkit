"""Bound GATK 4.2.0.0 hooks for lazy, ordered activity-profile convolution.

Only the full BandPassActivityProfile class uses these hooks. The caller
validates original GATK source hashes before applying the adapters.
"""
BASE = "org/broadinstitute/hellbender/utils/activityprofile/"
SOURCES = {
    BASE+"ActivityProfile.java": "d6bae288ef8bbdbc1212bbb909e91eaeaf3f3718242758c205adfd68d4d5288a",
    BASE+"BandPassActivityProfile.java": "572cf74f811fc72dde21cefb3d83569c1608a23b9ffd4d5833efd6f8590dbfc4",
}


def patch(sources):
    path = BASE+"ActivityProfile.java"
    text = sources[path]
    # Neither the location cursor nor the logical size is deferred. The
    # original readiness condition always sees the original state counts.
    edits = (
        ("public class ActivityProfile {", """
    private final org.fudan.wgs.hc.ActivityBand fudanBand =
        getClass() == BandPassActivityProfile.class && org.fudan.wgs.hc.HcRuntime.enabled(0)
            ? new org.fudan.wgs.hc.ActivityBand() : null;
""", False),
        ("    protected List<ActivityProfileState> getStateList() {",
         "\n        if (fudanBand != null) fudanBand.flush(stateList, activeProbThreshold);", False),
        ("        final Collection<ActivityProfileState> processedStates = processState(state);", """
        if (fudanBand != null && ((BandPassActivityProfile)this).getFilteredSize() <= 50) {
            final BandPassActivityProfile band = (BandPassActivityProfile)this;
            fudanBand.add(state, stateList, regionStartLoc, contigLength,
                          band.getKernel(), getMaxProbPropagationDistance(), activeProbThreshold);
            return;
        }
""", True),
        ("        // If we are flushing the activity profile we need to trim off the excess states",
         """        if (fudanBand != null) {
            if (!forceConversion && stateList.size() < maxRegionSize + getMaxProbPropagationDistance()) {
                return null;
            }
            fudanBand.flush(stateList, activeProbThreshold);
        }

""", True),
    )
    for anchor, code, before in edits:
        if text.count(anchor) != 1:
            raise RuntimeError("Activity-profile hook does not match the pinned source")
        text = text.replace(anchor, code+anchor if before else anchor+code)
    # A signed run length describes both the first active state and its
    # exclusive end. Zero means that the stock CPU scan must run.
    substitutions = (
        ("final boolean isActiveRegion = first.isActiveProb() > activeProbThreshold;",
         """final int cudabound = fudanBand == null ? 0 : fudanBand.firstRun(stateList.size());
        final boolean isActiveRegion = cudabound == 0 ? first.isActiveProb() > activeProbThreshold : cudabound > 0;"""),
        ("findEndOfRegion(isActiveRegion, minRegionSize, maxRegionSize, forceConversion);",
         "findEndOfRegion(isActiveRegion, minRegionSize, maxRegionSize, forceConversion, cudabound);"),
        ("        sub.clear();",
         "        sub.clear();\n        if (fudanBand != null) fudanBand.pop(offsetOfNextRegionEnd+1);"),
        ("private int findEndOfRegion(final boolean isActiveRegion, final int minRegionSize, final int maxRegionSize, final boolean forceConversion) {",
         "private int findEndOfRegion(final boolean isActiveRegion, final int minRegionSize, final int maxRegionSize, final boolean forceConversion, final int cudabound) {"),
        ("int endOfActiveRegion = findFirstActivityBoundary(isActiveRegion, maxRegionSize);",
         """int endOfActiveRegion = cudabound == 0 ? findFirstActivityBoundary(isActiveRegion, maxRegionSize)
                : Math.min(Math.abs(cudabound), maxRegionSize);"""),
    )
    for old, new in substitutions:
        if text.count(old) != 1:
            raise RuntimeError("Activity-boundary hook does not match the pinned source")
        text = text.replace(old, new)
    sources[path] = text
