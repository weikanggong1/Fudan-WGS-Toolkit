"""Regression checks for the boundary between CUDA depth bins and Picard."""
import tempfile
import unittest
from pathlib import Path

from fudan_wgs_toolkit._preprocessing_qc_cuda.wgs import finalize


class TestDepthCounts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # 10 uncovered loci, 10 at usable depth one, raw depth two.
        self.valid = [0] * 636
        self.valid[0] = self.valid[1] = self.valid[251] = self.valid[253] = 10
        self.valid[502 + 30] = 20
        self.valid[629 + 5] = 10

    def check_counts(self, counts, error=ValueError):
        source = self.root / 'raw.wgs.counts'
        source.write_text(' '.join(map(str, counts)), encoding='ascii')
        dest = self.root / 'out.txt'
        with self.assertRaises(error) as raised:
            finalize(self.root / 'raw', dest, self.root)
        self.assertFalse(dest.exists())
        return str(raised.exception)

    def test_bad_counters_rejected_before_estimation(self):
        for case in (self.valid[:-1], self.valid + [1], self.valid[:-1] + [-1],
                     self.valid[:-1] + [1 << 63]):
            self.assertIn('Invalid WGS', self.check_counts(case))

    def test_quality_depth_conservation(self):
        for idx in (0, 251, 532):
            bad = self.valid.copy()
            bad[idx] += 1
            self.assertIn('Inconsistent', self.check_counts(bad))

    def test_high_quality_tail_cannot_exceed_raw(self):
        bad = self.valid.copy()
        bad[1] = 9
        bad[3] = 1
        self.assertIn('Inconsistent', self.check_counts(bad))

    def test_valid_counts_require_pinned_estimator(self):
        self.assertIn('GATK 4.2.0.0', self.check_counts(self.valid, RuntimeError))
