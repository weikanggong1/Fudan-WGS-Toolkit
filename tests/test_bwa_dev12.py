"""Differential CPU checks for the CUDA BWA host-side shortcuts.

Set FUDAN_BWA_ARCHIVE to the local pinned 0.7.17 tarball. The test needs
GCC and the zlib headers, but no CUDA toolkit, GPU or reference genome.
"""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from fudan_wgs_toolkit._preprocessing_cuda_align.bulk import _filter_chains, _QUEUE
from fudan_wgs_toolkit.build_preprocessing_bwa import SOURCE_SHA256, _manifest
from fudan_wgs_toolkit.build_preprocessing_fastp import _extract


_CHECK = r"""
static void chains(int n, int groups) {
    mem_opt_t opt = {0};
    opt.min_seed_len = 1 + rand()%22;
    opt.min_chain_weight = rand()%25;
    opt.max_chain_gap = 10 + rand()%220;
    opt.mask_level = (rand()%11) / 10.0f;
    opt.drop_ratio = (rand()%13) / 10.0f;
    opt.max_chain_extend = 1 + rand()%(n+1);
    mem_chain_t *a = calloc(n,sizeof(*a)), *b = calloc(n,sizeof(*b));
    for (int i=0; i<n; ++i) {
        int key = rand()%groups, q = key*37%150, length = 40 + key*17%110;
        int split = rand()%2, trim = rand()%20;
        a[i].n = 1 + split;
        a[i].rid = i;
        a[i].is_alt = rand()%4 == 0;
        a[i].seeds = calloc(a[i].n,sizeof(mem_seed_t));
        a[i].seeds[0] = (mem_seed_t){i*512,q,split?20:length};
        if (split)
            a[i].seeds[1] = (mem_seed_t){i*512+20+trim,q+20+trim,length-20-trim};
        b[i] = a[i];
        b[i].seeds = malloc(a[i].n*sizeof(mem_seed_t));
        memcpy(b[i].seeds,a[i].seeds,a[i].n*sizeof(mem_seed_t));
    }
    int m = mem_chain_flt(&opt,n,a);
    assert(m == candidate(&opt,n,b));
    for (int i=0; i<m; ++i) {
        assert(a[i].rid == b[i].rid && a[i].w == b[i].w);
        assert(a[i].kept == b[i].kept && a[i].first == b[i].first);
        free(a[i].seeds);
        free(b[i].seeds);
    }
    free(a);
    free(b);
}
int main(void) {
    srand(123);
    for (int i=0; i<3000; ++i) chains(1+rand()%280,1+rand()%24);
    chains(15,1);
    chains(16,1);
    chains(4096,1);
    chains(4097,1);
    fw_coverage_t idx = {0};
    mem_alnreg_t a[512] = {0};
    mem_alnreg_v v = {0,512,a};
    int misses = 0;
    for (int i=0; i<512; ++i) {
        a[i].rb = ((int64_t)1<<32) + rand()%10000000;
        a[i].re = a[i].rb + 1 + rand()%900;
        ++v.n;
        for (int j=0; j<=i; ++j) {
            mem_seed_t seed = {a[j].rb,0,1};
            assert(fw_possible_hit(&idx,&v,&seed));
            seed.rbeg = a[j].re-1;
            assert(fw_possible_hit(&idx,&v,&seed));
        }
        mem_seed_t outside = {i*256,0,1};
        misses += !fw_possible_hit(&idx,&v,&outside);
    }
    assert(misses > 0);
    return 0;
}
"""


class BwaHostChecks(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("FUDAN_BWA_ARCHIVE") and shutil.which("gcc"),
                         "requires local BWA archive and GCC")
    def test_chain_order_and_containment(self):
        archive = Path(os.environ["FUDAN_BWA_ARCHIVE"])
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), SOURCE_SHA256)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            _extract(archive, source, _manifest())
            patched = _filter_chains((source / "bwamem.c").read_text())
            begin = patched.index("int mem_chain_flt(")
            end = patched.index("\n}", patched.index("return k;", begin)) + 2
            candidate = patched[begin:end].replace("mem_chain_flt(", "candidate(", 1)
            (source / "check.c").write_text(
                '#include "bwamem.c"\n' + candidate + "\n" + _QUEUE + "\n" + _CHECK
            )
            subprocess.run(["gcc", "-O2", "-ffunction-sections", "-fdata-sections",
                            "check.c", "-Wl,--gc-sections", "-lm", "-o", "check"],
                           cwd=source, check=True)
            subprocess.run([source / "check"], check=True)
