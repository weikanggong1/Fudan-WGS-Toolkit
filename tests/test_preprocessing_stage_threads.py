"""CPU affinity, OpenMP isolation and BWA fan-out budgets."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from fudan_wgs_toolkit import single_preprocessing as stages
from fudan_wgs_toolkit import _preprocessing_multi_bwa as bwa


class Threads(unittest.TestCase):
    @unittest.skipUnless(hasattr(os, 'sched_getaffinity'), 'Linux CPU sets required')
    def test_only_cpu_haplotypecaller_uses_admitted_openmp_threads(self):
        cpus = sorted(os.sched_getaffinity(0))[:32]
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                stages, '_limits', return_value={'admission_available_bytes': 16 << 30}):
            config = dict(cpu_affinity=cpus, host_memory_limit_gib=8,
                          host_memory_reserve_gib=1, pairhmm_backend='cpu')
            runner = stages._Runner(Path(tmp), Path(sys.prefix), config, False)
            runner.env.update(OMP_THREAD_LIMIT='1', OMP_DYNAMIC='TRUE')
            before = runner.env.copy()
            probe = [sys.executable, '-c',
                     "import os; print(os.getenv('OMP_NUM_THREADS'), "
                     "os.getenv('OMP_THREAD_LIMIT'), os.getenv('OMP_DYNAMIC'), "
                     "len(os.sched_getaffinity(0)))"]
            hc = runner.stage('HaplotypeCaller', [probe], [])
            self.assertEqual(hc['pairhmm_thread_budget'], len(cpus))
            self.assertEqual(runner.env, before)
            runner.stage('other', [probe], [])
            def read(name):
                return (Path(tmp)/'stages'/name/'0.log').read_text().strip().splitlines()[-1]
            n = len(cpus)
            self.assertEqual(read('HaplotypeCaller'), f'{n} {n} FALSE {n}')
            self.assertEqual(read('other'), f'1 1 TRUE {n}')

    def test_shards_share_one_device_and_phase_specific_cpu_budget(self):
        for jobs in (2, 3):
            for cpus in range(jobs*16, 257):
                spec = bwa.plan(jobs, cpus, 96, 18 << 30)
                self.assertLessEqual((spec['align']+4)*jobs, cpus)
                self.assertLessEqual((spec['sort']+1)*jobs + spec['merge']+1, cpus)
                self.assertLessEqual(spec['sort_mib']*spec['sort']*jobs, 96*1024)
                self.assertLessEqual(spec['gpu_bytes']*jobs, 18 << 30)
        for args in [(3,47,96,18), (3,96,4,18), (3,96,96,14), (1,96,96,18)]:
            with self.assertRaises(ValueError):
                bwa.plan(*args[:3], args[-1] << 30)
