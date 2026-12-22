"""Check masks and worker arguments. Fixtures use CPU numbers only."""
import itertools
import math
import os
from pathlib import Path
from unittest.mock import patch
import tempfile
import unittest

from fudan_wgs_toolkit import _preprocessing_hc_multi as installed

m = installed


class Fixture:
    def __init__(self, package, node, siblings):
        self.package, self.node, self.siblings = package, node, siblings

    def __truediv__(self, name):
        if name == 'topology':
            return self
        table = {'physical_package_id': str(self.package), 'thread_siblings_list': self.siblings}
        return type('Field', (), {'read_text': lambda obj: table[name]})()

    def glob(self, pattern):
        return [] if self.node is None else [Path('node'+str(self.node))]


class CpuRoot(dict):
    def __truediv__(self, name):
        return self[name]


def server(smt=2, n=96):
    return CpuRoot({
        'cpu'+str(i): Fixture((i % n)//48, (i % n)//24,
                          ','.join(str(i%n + k*n) for k in range(smt)))
        for i in range(n*smt)
    })


class Placement(unittest.TestCase):
    def check(self, cpus, count, cfg):
        masks = cfg['cpu_sets']
        self.assertEqual(count, len(masks))
        self.assertEqual(sorted(cpus), sorted(v for mask in masks for v in mask))
        self.assertTrue(all(1 <= a <= len(mask) for a, mask in zip(cfg['active_processors'], masks)))

    def test_partial_sibling_allocation(self):
        cpus = list(range(64))+list(range(96,128))
        root = server()
        cfg = m._hc_cpu_sets(cpus, 16, cpu_root=root)
        self.check(cpus,16,cfg)
        self.assertEqual(cfg, m._hc_cpu_sets(reversed(cpus),16,cpu_root=root))
        self.assertEqual(cfg['placement'],'socket_numa_smt')
        self.assertEqual(cfg['active_processors'],[4]*16)
        self.assertEqual(sorted(map(len,cfg['cpu_sets'])), [4]*8+[8]*8)
        for mask in cfg['cpu_sets']:
            self.assertEqual(len({(i%96)//24 for i in mask}),1)
            self.assertEqual(len({i%96 for i in mask}),4)
        for count in range(2,49):
            cfg=m._hc_cpu_sets(cpus,count,cpu_root=root)
            self.check(cpus,count,cfg)
            cores=[set(x%96 for x in mask) for mask in cfg['cpu_sets']]
            self.assertEqual(sum(map(len,cores)),64)
            self.assertLessEqual(max(map(len,cores))-min(map(len,cores)),1)

    def test_more_workers_than_cores_and_sparse_sets(self):
        root=server(smt=3,n=12)
        for mask in ([0,12,24,5,29,6,10,22], list(range(36)), [1,2,6,22], [3,15]):
            for n in range(2,len(mask)+1):
                cfg=m._hc_cpu_sets(mask,n,cpu_root=root)
                self.check(mask,n,cfg)
                distinct=len({x%12 for x in mask})
                self.assertEqual(cfg['placement'],'shared_smt' if n>distinct else 'socket_numa_smt')
                self.assertEqual(sum(cfg['active_processors']),max(n,distinct))

    def test_inaccessible_or_invalid_topology(self):
        cpus=[0,2,4,6,8]
        expected=[[0,6],[2,8],[4]]
        root=server()
        for x in ('','1-2','0--10','3-2','0,0'):
            root['cpu0'].siblings=x
            self.assertEqual(m._hc_cpu_sets(cpus,3,cpu_root=root)['cpu_sets'],expected)
        self.assertEqual(m._hc_cpu_sets(cpus,3,cpu_root=Path(__file__)/'absent')['cpu_sets'],expected)
        root['cpu0'].siblings='0-1,5-6'
        self.assertEqual(m._hc_cpu_sets(cpus,3,cpu_root=root)['placement'],'socket_numa_smt')

    def test_jvm_admission_and_cpu_bounds(self):
        cpus=list(range(64))+list(range(96,128))
        cfg=m._hc_cpu_sets(cpus,16,cpu_root=server())
        with patch.object(m,'_hc_cpu_sets',return_value=cfg):
            plan=m.plan(cpus,320,18<<30,16,sw=True,hc_mask=15,replay=True)
        self.assertEqual(plan['cpu_sets'],cfg['cpu_sets'])
        self.assertEqual(plan['prospective_total_gib'],161)
        self.assertLessEqual(16*(plan['pair_bytes']+plan['extension_bytes']),18<<30)
        self.assertEqual(plan['OMP_NUM_THREADS'],'1')
        serial=['/bin/java','-XX:ActiveProcessorCount=96','-XX:ParallelGCThreads=1',
                '-Djava.io.tmpdir=fake','-Xms8G','-Xmx8G','-Dfnit.pairhmm.audit=a',
                '-Dfudan.sw.stats=b','-Dfudan.hc.report=c','-cp','stub',
                'org.broadinstitute.hellbender.Main','HaplotypeCaller','-O','out',
                '--native-pair-hmm-threads','96']
        with tempfile.TemporaryDirectory() as temp:
            dirs=[Path(temp)/str(i) for i in range(16)]
            for d in dirs:d.mkdir()
            commands,_=m._worker_commands(serial,dirs,[{'path':str(d)}for d in dirs],plan,'GPU-stub')
            for i,command in enumerate(commands):
                self.assertIn('-XX:ActiveProcessorCount=4',command)
                self.assertIn('-XX:ParallelGCThreads=1',command)
                self.assertEqual(command[command.index('--native-pair-hmm-threads')+1],'1')
                self.assertEqual(command[-2:],['-L',str(dirs[i])])
                self.assertEqual(command[4],'/bin/java')
        self.assertIn('-XX:ActiveProcessorCount=96',serial)

    def test_local_cpuset(self):
        if not hasattr(os,'sched_getaffinity'):self.skipTest('Linux only')
        cpus=sorted(os.sched_getaffinity(0))
        if len(cpus)<2:self.skipTest('Multiple CPUs required')
        for n in (2,min(16,len(cpus)),min(48,len(cpus))):
            cfg=m.plan(cpus,320,18<<30,n,sw=True,hc_mask=15,replay=True)
            self.check(cpus,n,cfg)


if __name__=='__main__': unittest.main()
