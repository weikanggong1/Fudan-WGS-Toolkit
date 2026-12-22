"""Regression coverage for the single-sample CUDA GVCF screen."""
import gzip
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from fudan_wgs_toolkit import _preprocessing_genotype_cuda as gt


class GenotypeScreen(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.folder = Path(d.name)
        self.ref = self.folder/'ref.fa'
        self.fai = self.folder/'ref.fa.fai'
        self.fai.write_bytes(b'B\t100\t1\t50\t51\nA\t200\t2\t50\t51\n')
        self.ranks = gt._plan(self.ref, self.folder/'plan')
        self.calls = self.folder/'screen.calls'
        self.out = self.folder/'out.vcf.gz'
        self.header = b'#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tfixture\n'
        self.rows = [
            b'B\t10\t.\tG\tC\t.\t.\t.\tGT:GQ\t1|0:32\n',
            b'B\t50\t.\tC\tA\t.\t.\t.\tGT\t0/1\n',
            b'A\t10\t.\tG\tC\t.\t.\t.\tGT:AD:GQ\t1/1:0,5:20\n']
        self.calls.write_bytes(b'0\t2\tA\tG\t0\t99\n0\t10\tG\tC\t1\t32\n'
                               b'0\t50\tC\tT\t1\t20\n1\t10\tG\tC\t2\t20\n'
                               b'1\t11\tT\tA\t1\t2\n')

    def read(self, rows, count=5):
        self.out.write_bytes(gzip.compress(self.header+b''.join(rows)))
        return gt._check_calls(self.calls, self.out, self.ranks, count)

    def test_dosage_phasing_order_and_alleles(self):
        self.assertEqual(self.read(self.rows),
                         dict(emitted_rows=3, biallelic_gt_compared=2, biallelic_gt_diff=0,
                              biallelic_gq_compared=2, biallelic_gq_diff=0, biallelic_not_matched_to_emission=3))
        self.rows[0] = self.rows[0].replace(b'1|0:32', b'1/1:22')
        result = self.read(self.rows)
        self.assertEqual((result['biallelic_gt_diff'], result['biallelic_gq_diff']), (1, 1))

    def test_missing_dropped_or_duplicate(self):
        self.assertEqual(self.read([])['biallelic_gt_compared'], 0)
        with self.assertRaises(ValueError):
            self.read(self.rows, count=6)
        with self.assertRaises(ValueError):
            self.read(self.rows[::-1])
        with self.assertRaises(ValueError):
            self.read(self.rows + self.rows[-1:])

    def test_reference_plan(self):
        self.assertEqual(self.ranks, {b'B': 0, b'A': 1})
        for data in (b'', b'B\t1\nB\t2\n', b'B\t0\n', b'B\t-10\n', b'B\t2147483648\n'):
            self.fai.write_bytes(data)
            with self.assertRaises(ValueError):
                gt._plan(self.ref, self.folder/'plan')

    def test_shell_free_argv(self):
        cmd = gt.genotype_argv(prefix=self.folder, reference=self.ref,
                               gvcf='one sample.g.vcf.gz', output=self.out,
                               tmpdir=self.folder, gpu_uuid='GPU-test', report='audit.json',
                               threads=4, nvcc='cuda/bin/nvcc', assign=True)
        self.assertEqual(cmd[cmd.index('--gvcf')+1], 'one sample.g.vcf.gz')
        self.assertEqual(cmd[cmd.index('--workers')+1], '1')
        self.assertEqual(cmd[cmd.index('--threads')+1], '4')
        self.assertIn('--assign', cmd)

    @unittest.skipUnless(os.environ.get('WGS_GENOTYPE_TEST_GPU') and
                         os.environ.get('WGS_GENOTYPE_TEST_PREFIX'), 'opt-in CUDA/GATK 4.2 test')
    def test_real_cuda_assignment_and_original_fallback(self):
        prefix = Path(os.environ['WGS_GENOTYPE_TEST_PREFIX']).resolve()
        gpu = os.environ['WGS_GENOTYPE_TEST_GPU']
        env = dict(os.environ, PATH=f'{prefix}/bin:/usr/bin:/bin')
        self.ref.write_bytes(b'>B\n' + b'A'*100 + b'\n>A\n' + b'A'*100 + b'\n')
        self.fai.write_bytes(b'B\t100\t3\t100\t101\nA\t100\t107\t100\t101\n')
        self.ref.with_suffix('.dict').write_bytes(
            b'@HD\tVN:1.6\tSO:unsorted\n@SQ\tSN:B\tLN:100\n@SQ\tSN:A\tLN:100\n')
        vcf = self.folder/'input.g.vcf'
        with vcf.open('wb') as f:
            f.write(b'##fileformat=VCFv4.2\n##ALT=<ID=NON_REF,Description="Non-reference allele">\n')
            for chrom in (b'B', b'A'):
                f.write(b'##contig=<ID=' + chrom + b',length=100>\n')
            for typ, name, number in [('INFO','END','1'), ('INFO','DP','1'),
                                      ('FORMAT','GT','1'), ('FORMAT','DP','1'),
                                      ('FORMAT','AD','R'), ('FORMAT','MIN_DP','1'),
                                      ('FORMAT','GQ','1'), ('FORMAT','PL','G')]:
                kind = 'String' if name == 'GT' else 'Integer'
                f.write((f'##{typ}=<ID={name},Number={number},Type={kind},Description="fixture">\n').encode())
            f.write(self.header)
            for chrom in (b'B', b'A'):
                for row in [
                    '1\t.\tA\t<NON_REF>\t.\t.\tEND=9\tGT:DP:GQ:MIN_DP:PL\t0/0:10:22:9:0,22,280',
                    '10\t.\tA\tC,<NON_REF>\t120\t.\tDP=20\tGT:AD:DP:GQ:PL\t0/1:10,10,0:20:99:120,0,180,240,240,300',
                    '20\t.\tA\tG,<NON_REF>\t100\t.\tDP=20\tGT:AD:DP:GQ:PL\t1/1:0,20,0:20:60:220,60,0,240,240,300',
                    '30\t.\tA\tT,<NON_REF>\t100\t.\tDP=20\tGT:AD:DP:GQ:PL\t0/1:4,16,0:20:0:150,0,0,240,240,300',
                    '40\t.\tA\tAG,<NON_REF>\t90\t.\tDP=20\tGT:AD:DP:GQ:PL\t0/1:10,10,0:20:80:100,0,80,200,200,220',
                    '45\t.\tAA\tA,<NON_REF>\t90\t.\tDP=20\tGT:AD:DP:GQ:PL\t0/1:10,10,0:20:80:100,0,80,200,200,220',
                    '50\t.\tA\tG,T,<NON_REF>\t100\t.\tDP=20\tGT:AD:DP:GQ:PL\t1/2:0,10,10,0:20:99:150,110,120,110,0,120,250,250,250,400',
                    '51\t.\tA\t<NON_REF>\t.\t.\tEND=100\tGT:DP:GQ:MIN_DP:PL\t0/0:0:0:0:0,0,0',
                ]:
                    f.write(chrom + b'\t' + row.encode() + b'\n')
        original = self.folder/'baseline.vcf.gz'
        subprocess.run([prefix/'bin/gatk', 'GenotypeGVCFs', '-R', self.ref, '-V', vcf, '-O', original],
                       check=True, env=env)
        gvcf = self.folder/'input.g.vcf.gz'
        with gvcf.open('wb') as stream:
            subprocess.run([prefix/'bin/bgzip', '-c', vcf], check=True, stdout=stream, env=env)
        report = self.folder/'report.json'
        cmd = gt.genotype_argv(prefix=prefix, reference=self.ref, gvcf=gvcf, output=self.out,
                               tmpdir=self.folder, gpu_uuid=gpu, report=report, assign=True,
                               nvcc=os.environ.get('WGS_GENOTYPE_TEST_NVCC'), threads=2)
        subprocess.run(cmd, check=True, env=env)
        data = json.loads(report.read_text())
        self.assertEqual(data['cuda_screen']['input_rows'], 16)
        self.assertEqual(data['cuda_screen']['ref_tied'], 2)
        self.assertEqual(data['assignment']['assigned'], 8)
        self.assertEqual(data['assignment']['snps'], 4)
        self.assertEqual(data['assignment']['indels'], 4)
        self.assertGreaterEqual(data['assignment']['fallback'], 4)
        self.assertEqual((data['biallelic_gt_diff'], data['biallelic_gq_diff']), (0,0))
        def body(p):
            return [row for row in gzip.decompress(p.read_bytes()).splitlines() if not row.startswith(b'#')]
        self.assertEqual(body(original), body(self.out))


if __name__ == '__main__':
    unittest.main()
