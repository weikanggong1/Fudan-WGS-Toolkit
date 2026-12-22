"""Direct, ordered HC merge compared with the retained line-by-line reader."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib

from fudan_wgs_toolkit import _preprocessing_hc_stream as stream
from fudan_wgs_toolkit import _preprocessing_hc_parallel as hc
from fudan_wgs_toolkit import _preprocessing_hc_merge as native
from fudan_wgs_toolkit import _preprocessing_io as io
from fudan_wgs_toolkit import single_preprocessing as pipeline


def line(name, pos, info='.', alt='G,<NON_REF>'):
    return f'{name}\t{pos}\t.\tA\t{alt}\t.\t.\t{info}\tGT:DP\t0/1:31\n'.encode()


def header(out, interval, padding=0):
    command=f'HaplotypeCaller --output {out} --intervals {interval}'
    return ('##fileformat=VCFv4.2\n'
            f'##padding={"x"*padding}\n'
            f'##GATKCommandLine=<ID=HaplotypeCaller,CommandLine="{command}",'
            'Version="4.2.0.0",Date="January 1, 2000 12:00:00 AM UTC">\n'
            '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tfixture\n').encode()


def write(out,data,size=63001):
    out.write_bytes(b''.join(part for i in range(0,len(data),size)
                             for part in stream._encode(data[i:i+size]))+stream.EOF_BLOCK)


class StreamingMerge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scanner = staticmethod(lambda *_, result=native.build_scan(sys.prefix, None): result)

    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d=Path(tmp.name).resolve()
        self.groups=[['A','B'],['C','D']]
        self.axis=[('A',90000),('B',123),('C',32),('D',21)]
        self.files=[self.d/'s1.g.vcf.gz',self.d/'s2.g.vcf.gz']
        self.intervals=['shard1.interval_list','shard2.interval_list']
        self.output=self.d/'final.g.vcf.gz'
        self.headers=[header(p,g) for p,g in zip(self.files,self.intervals)]
        for name,path,h in zip(('A','D'),self.files,self.headers):
            write(path,h+line(name,1))

    def run_merge(self, output=None, *, workers=4, bindings=None):
        with patch.object(native,'build_scan',self.scanner):
            return stream.merge(self.files,self.groups,self.axis,output or self.output,
                                output_bindings=bindings or list(map(io.bound,self.files)),
                                interval_arguments=self.intervals,cuda_overlay=False,
                                prefix=sys.prefix,threads=workers)

    def test_plain_parity_and_preserved_body_blocks(self):
        body=b''.join(line('A',i) for i in range(1,80000))+line('B',99)
        other=line('C',1)+line('D',3)
        for p,h,b in zip(self.files,self.headers,[body,other]):
            write(p,h+b,size=26171)
        original=self.d/'plain'
        old=hc.merge_shards(self.files,self.groups,self.axis,original,interval_arguments=self.intervals)
        raw=original.read_bytes()
        for n in [1,2,3,4,6,16]:
            with self.subTest(n=n):
                out=self.d/f'new{n}.g.vcf.gz'
                r=self.run_merge(out,workers=n)
                self.assertEqual(gzip.decompress(out.read_bytes()),raw)
                self.assertEqual(hashlib.sha256(raw[:r['header_bytes']]).hexdigest(),r['header_sha256'])
                self.assertEqual(r['decoded_bytes'],len(raw))
                self.assertEqual(raw[r['header_bytes']:],body+other)
                self.assertTrue(r['ordered_scan']['copied_body_blocks']>5)
                self.assertEqual(tuple(r['observed_contigs']),old['observed_contigs'])
                for key in ('records','shards','decoded_sha256','all_gzip_sources_read_to_EOF_CRC'):
                    self.assertEqual(r[key],old[key])

    def test_header_aligned_end_empty_shards_and_fallback(self):
        for p,i in zip(self.files,self.intervals):
            h=header(p,i,90000)
            write(p,h,size=len(h))
        self.assertEqual(self.run_merge()['records'],0)
        first=header(self.files[0],self.intervals[0],90000)
        body=line('B','+17')
        write(self.files[0],first+body,size=97)
        r=self.run_merge(self.d/'rare.gz')
        self.assertEqual(r['ordered_scan']['scalar_batches'],1)
        self.assertEqual(r['shards'][0]['body_ordered_sha256'],hashlib.sha256(body).hexdigest())

    def test_fail_closed(self):
        path=self.files[0]
        original=path.read_bytes()
        crc=bytearray(original)
        crc[-36]^=1
        bad=stream.EOF_BLOCK
        for j,data in enumerate([original[:-28],original[:-1],bytes(crc),original+bad,
                                 original+b'junk',bad+original,gzip.compress(self.headers[0])]):
            path.write_bytes(data)
            with self.subTest(j=j), self.assertRaises((hc.BindingError,gzip.BadGzipFile,zlib.error,EOFError)):
                self.run_merge(self.d/f'invalid{j}.gz')
        for j,body in enumerate([line('A',1)[:-1],line('C',1),line('B',124),
                                 line('A',2)+line('A',1),line('A',1,'END=5','<NON_REF>')+line('A',5),
                                 line('A',1,'X'*(4<<20)),b'A\t1\n']):
            write(path,self.headers[0]+body,size=1071)
            with self.subTest(j=j), self.assertRaises(hc.BindingError):
                self.run_merge(self.d/f'badrow{j}.gz')

    def test_cross_batch_borders(self):
        path=self.files[0]
        valid=line('A',1,'NOTE='+'X'*(2<<20))
        write(path,self.headers[0]+valid+line('A',2),size=20003)
        self.assertEqual(self.run_merge()['records'],3)
        b=list(map(io.bound,self.files));b[0]['sha256']='0'*64
        with self.assertRaises(hc.BindingError):
            self.run_merge(self.d/'wrong-hash.gz',bindings=b)
        # First line of the next group overlaps the preceding reference block.
        current=self.headers[0]+line('A',1,'END=2','<NON_REF>')
        path.write_bytes(b''.join(next(stream._encode(current[i:i+1])) for i in range(31))+
                         b''.join(stream._encode(current[31:]))+b''.join(stream._encode(line('A',2)))+
                         stream.EOF_BLOCK)
        with self.assertRaises(hc.BindingError):
            self.run_merge(self.d/'overlap.gz')

    @unittest.skipUnless(hasattr(os,'sched_getaffinity'), 'Requires Linux affinity')
    def test_runner_resume_and_tabix(self):
        cpus=sorted(os.sched_getaffinity(0))[:4]
        cfg=dict(cpu_affinity=cpus,host_memory_limit_gib=3,host_memory_reserve_gib=0)
        # Keep stage provenance and its normal output checks, even on resume.
        api=hc.Api37.checked(pipeline,io)
        bindings=list(map(io.bound,self.files))
        def submit(resume):
            runner=pipeline._Runner(self.d,Path(sys.prefix),cfg,resume)
            with patch.object(pipeline,'_limits',return_value={'admission_available_bytes':8<<30}):
                return stream.stage(runner,api,self.files,self.groups,self.axis,self.output,
                                    output_bindings=bindings,interval_arguments=self.intervals,
                                    cuda_overlay=False,threads=len(cpus))
        result=submit(False)
        self.assertTrue(result['verified'])
        self.assertEqual(result,submit(True))
        if shutil.which('tabix'):
            bed=self.d/'query.bed'
            bed.write_text("A\t0\t90000\nD\t0\t21\n")
            subprocess.run(['tabix','-p','vcf',self.output],check=True)
            decoded=subprocess.check_output(['tabix','-h','-R',bed,self.output])
            self.assertEqual(hashlib.sha256(decoded).hexdigest(),result['decoded_sha256'])
        proof=Path(result['stream_proof']['path'])
        proof.write_text(json.dumps({}))
        with self.assertRaises(ValueError):
            submit(True)


if __name__=='__main__':
    unittest.main()
