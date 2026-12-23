"""Verify HC worker placement on the current Linux CPU set."""
import os
import unittest

from fudan_wgs_toolkit import _preprocessing_hc_multi as m


class Placement(unittest.TestCase):
    def check(self, cpus, count, cfg):
        masks = cfg['cpu_sets']
        self.assertEqual(count, len(masks))
        self.assertEqual(sorted(cpus), sorted(v for mask in masks for v in mask))
        self.assertTrue(all(1 <= a <= len(mask) for a, mask in zip(cfg['active_processors'], masks)))

    @unittest.skipUnless(hasattr(os, "sched_getaffinity"), "Linux CPU sets required")
    def test_local_cpuset(self):
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) < 2:
            self.skipTest("Multiple CPUs required")
        for n in sorted({2, min(16, len(cpus)), min(48, len(cpus))}):
            cfg = m.plan(cpus, 320, 18 << 30, n, sw=True, hc_mask=15, replay=True)
            self.check(cpus, n, cfg)


if __name__ == "__main__":
    unittest.main()
