"""Public checks of audit accounting for the bulk launch and fallback paths."""
from pathlib import Path
import json
import tempfile
import unittest

from fudan_wgs_toolkit.build_preprocessing_native import Native


class BulkAlignment(unittest.TestCase):
    def setUp(self):
        n = Native.__new__(Native)
        n.uuid = 'GPU-placeholder'
        n.minimum = 0
        n.budget = 9000
        n.mode = 'seed_bulk'
        n.bulk = n.extend = n.seed = True
        n.retry = False
        self.native = n
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'extension.jsonl'

    def row(self, **updates):
        # A precomputed but skipped result never counts as a consumed score.
        stats = dict(gpu_uuid=self.native.uuid, min_batch=0, input_tasks=10,
                     seed_reads=19, seed_fallback_reads=1, seed_intervals=20,
                     seed_suffixes=25, seed_kernel_launches=2, seed_retry_reads=0,
                     seed_recovered_reads=0, seed_length_fallback=0,
                     seed_interval_fallback=1, seed_hit_fallback=0,
                     seed_seconds=0.1, seed_device_bytes=1024,
                     cpu_extensions=2, cpu_native_extensions=0,
                     cpu_tail_extensions=0, cpu_unsupported_extensions=0,
                     cpu_dependent_extensions=2, bulk_candidates=22, gpu_extensions=21,
                     device_workspace_bytes=2048, kernel_launches=1)
        return dict(stats, **updates)

    def read(self, *rows):
        self.path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        return self.native.mapping_stats(self.path)

    def test_count_consumed_extensions_only(self):
        stats = self.read(self.row(), self.row(gpu_extensions=0),
                          self.row(gpu_extensions=0, kernel_launches=0, bulk_candidates=0))
        self.assertEqual(stats['bulk_candidates'], 44)
        self.assertEqual(stats['gpu_extensions'], 21)
        self.assertEqual(stats['cpu_extensions'], 6)
        self.assertEqual(stats['cpu_dependent_extensions'], 6)
        self.assertEqual(stats['input_tasks'], 30)
        self.assertEqual(stats['alignment_mode'], 'seed_bulk')

    def test_reject_invalid_evidence(self):
        for bad in [dict(bulk_candidates=20), dict(cpu_dependent_extensions=1),
                    dict(gpu_uuid='wrong'), dict(cpu_native_extensions=1),
                    dict(kernel_launches=0), dict(cpu_dependent_extensions=-1),
                    dict(device_workspace_bytes=9001), dict(seed_reads=20)]:
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                self.read(self.row(**bad))

    def test_keep_cpu_seed_mode_separate(self):
        self.native.mode = 'seed'
        self.native.extend = self.native.bulk = False
        row = self.row(gpu_extensions=0, cpu_native_extensions=2,
                       cpu_dependent_extensions=0, kernel_launches=0, bulk_candidates=0)
        self.assertEqual(self.read(row)['cpu_extensions'], 2)
        with self.assertRaises(RuntimeError):
            self.read(dict(row, bulk_candidates=1))
