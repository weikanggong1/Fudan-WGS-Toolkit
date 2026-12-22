"""Post-HC resource admission, command wiring and evidence integrity."""
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from fudan_wgs_toolkit import _preprocessing_post as post
from fudan_wgs_toolkit.single_preprocessing import single_subj_preprocessing


class PostProcessing(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ref = self.root/'ref.fa'
        Path(str(self.ref)+'.fai').write_text('ref\t100\t0\t0\t0\n')
        self.cpus = [1, 4, 12, 14, 15, 16, 20, 21, 26]
        self.budget = post.plan(self.cpus, 17, 9, self.ref)
        self.qc = dict(gpu_uuid='device', backend='cuda_bam_metrics', bam_records=18, cuda_batches=2)
        self.gt = dict(gpu_uuid='device', backend='cuda_ref_blocks_gatk_candidates',
                       cuda_screen=dict(biallelic_dosages=[0, 1, 1], other_kept=2, ref_unique=3,
                                        ref_tied=1, input_rows=8),
                       assignment=dict(gpu_calls=2, assigned=1, fallback=2),
                       gatk_input_rows=4, emitted_rows=3, biallelic_gt_compared=2,
                       biallelic_gt_diff=0, biallelic_gq_compared=2, biallelic_gq_diff=0)

    def test_affinity_and_memory_partition(self):
        a,b = map(set, self.budget['cpu_sets'])
        self.assertFalse(a & b)
        self.assertEqual(sorted(a | b), self.cpus)
        self.assertEqual(self.budget['cuda_qc_bytes']+self.budget['cuda_genotype_bytes'], 9<<30)
        for cpus, host, gpu in [(self.cpus[:7],17,9),(self.cpus+[1],17,9),
                                (self.cpus,16,9),(self.cpus,17,8)]:
            with self.assertRaises(ValueError):
                post.plan(cpus,host,gpu,self.ref)
        Path(str(self.ref)+'.fai').write_text('ref\t2147483648\t0\t0\t0\n')
        with self.assertRaises(ValueError):
            post.plan(self.cpus,17,9,self.ref)

    def test_invalid_evidence(self):
        for change in (dict(gpu_uuid='other'), dict(gatk_input_rows=2),
                       dict(assignment=None),dict(emitted_rows=5),
                       dict(biallelic_gt_compared=3),dict(biallelic_gq_diff=3)):
            with self.assertRaises(ValueError):
                post.validate(self.qc, dict(self.gt,**change),'device')

    def test_runner_bindings(self):
        runner = Mock(root=self.root)
        for key, value in [('qc',self.qc), ('genotype',self.gt)]:
            (self.root/(key+'.private.json')).write_text(json.dumps(value))
        result = post.run_post(runner,self.root,self.root,self.ref,self.root/'in.bam',
                               self.root/'in.g.vcf.gz',self.root/'out.vcf.gz',
                               self.root/'wgs.txt',self.root/'qc','device',self.budget)
        self.assertEqual(result,dict(qc=self.qc,genotype=self.gt))
        name,commands,files,budget = runner.stage.call_args.args
        self.assertEqual(name,'cuda_qc_genotype')
        self.assertEqual(budget,self.budget)
        self.assertEqual(len(set(files)),9)
        self.assertIn('--assign',commands[1])
        for cpu_set,cmd in zip(budget['cpu_sets'],commands):
            self.assertEqual(cmd[cmd.index('--gpu-uuid')+1],'device')
            self.assertEqual(int(cmd[cmd.index('--threads')+1]),len(cpu_set))

    def test_scope_guards_before_opening_input(self):
        self.assertEqual(inspect.signature(single_subj_preprocessing).parameters['post_backend'].default,'original')
        for kw in (dict(intervals=['ref:1-5']),dict(qc_mode='separate')):
            with self.assertRaisesRegex(ValueError,'full-reference'):
                single_subj_preprocessing('r1','r2','ref',['x','y','z'],self.root,
                                          sample_id='test',post_backend='cuda',**kw)
