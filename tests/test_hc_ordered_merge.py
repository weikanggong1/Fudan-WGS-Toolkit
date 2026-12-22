"""Small parity and failure fixtures for the whole-contig GVCF batch merger."""
from __future__ import annotations

import gzip
import hashlib
from pathlib import Path
import tempfile
import unittest
import zlib
from unittest.mock import patch

from fudan_wgs_toolkit import _preprocessing_hc_merge as native
from fudan_wgs_toolkit import _preprocessing_hc_parallel as hc


def row(name, pos, info='.', alt='G,<NON_REF>', ref='A'):
    return f'{name}\t{pos}\t.\t{ref}\t{alt}\t.\t.\t{info}\tGT:DP\t0/1:31\n'.encode()


def write(p, names, data):
    command = 'HaplotypeCaller --output ' + str(p) + ''.join(' --intervals ' + n for n in names)
    header = ('##fileformat=VCFv4.2\n'
              f'##GATKCommandLine=<ID=HaplotypeCaller,CommandLine="{command}",'
              'Version="4.2.0.0",Date="January 1, 2000 12:00:00 AM UTC">\n'
              '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tfixture\n').encode()
    # Multiple gzip members, with boundaries unrelated to the lines.
    p.write_bytes(gzip.compress(header + data[:13]) + gzip.compress(data[13:]))


class Merge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scan = staticmethod(lambda *args, result=native.build_scan('/usr', None): result)
        cls.dictionary = (('A', 50000), ('B', 100), ('C', 30), ('D', 20))
        cls.groups = [('A', 'B'), ('C', 'D')]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.shards = [self.d / 'one.gz', self.d / 'two.gz']
        write(self.shards[1], self.groups[1], row('D', 1))

    def merge(self, body, name='native', *, batch_size=46):
        write(self.shards[0], self.groups[0], body)
        args = self.shards, self.groups, self.dictionary, self.d / name
        if name == 'scalar':
            return hc.merge_shards(*args)
        copy = native.copy_ordered
        with patch.object(native, 'build_scan', self.scan), patch.object(
                native, 'copy_ordered', lambda *a: copy(*a, batch_size=batch_size)):
            return hc.merge_shards(*args, ordered_prefix='/usr')

    def parity(self, body, batch_size=46):
        a = self.merge(body, 'scalar')
        b = self.merge(body, batch_size=batch_size)
        self.assertEqual((self.d/'scalar').read_bytes(), (self.d/'native').read_bytes())
        self.assertEqual(a['shards'][0]['body_ordered_sha256'], hashlib.sha256(body).hexdigest())
        for key in a.keys() - {'wall_seconds'}:
            self.assertEqual(a[key], b[key])
        return b['ordered_scan']['scalar_batches']

    def test_unobserved_and_spanning_batches(self):
        body = (row('A', 1, 'X;END=40;Z', '<NON_REF>') + row('A', 41) +
                row('A', 41) + row('A', 100, 'END=180', '<NON_REF>') +
                row('B', 1, 'END=16', '<NON_REF>') + row('B', 17, ref='CG'))
        self.assertEqual(self.parity(body), 0)

    def test_rare_integer_spelling(self):
        self.assertGreater(self.parity(row('A', 1) + row('A', '+2') + row('B', 2)), 0)

    def test_empty_shard(self):
        self.assertEqual(self.parity(b''), 0)

    def test_invalid_body_rejected(self):
        block = row('A', 5, 'END=10', '<NON_REF>')
        cases = [row('A', 5) + row('A', 4), row('A', 'x'), row('B', 100, ref='AC'),
                 row('A', 1, 'END=0'), row('A', 1, 'END=1;END=2'), row('A', 1, 'END=x'),
                 row('D', 2), row('B', 2) + row('A', 2), block + row('A', 10),
                 row('A', 1)[:-1], row('A', 1) + b'#', b'A\t1\n', row('A', 1)[:-1] + b'\t\n',
                 row('A', 1, 'x' * (4 << 20))]
        for i, body in enumerate(cases):
            with self.subTest(i=i), self.assertRaises(hc.BindingError):
                self.merge(body, f'invalid{i}', batch_size=2)

    def test_parallel_bgzf_crc_extent_and_order(self):
        def encode(data):
            g = gzip.compress(data)
            return (g[:3] + b'\x04' + g[4:10] + b'\x06\x00BC\x02\x00' +
                    (len(g)+7).to_bytes(2, 'little') + g[10:])

        f = self.d/'readback.gz'
        plain = [bytes([i])*65536 for i in range(131)] + [b'']
        members = [encode(v) for v in plain]
        f.write_bytes(b''.join(members))
        self.assertEqual(b''.join(native.decoded_bgzf(f, 2)), b''.join(plain))
        for bad in (members[-1][:-1], encode(b'A'*65537),
                    members[0][:-8]+b'\0'*8,
                    members[0][:16]+b'\x01\x00'+members[0][18:]):
            f.write_bytes(b''.join(members[:40])+bad)
            with self.assertRaises((EOFError, gzip.BadGzipFile, zlib.error)):
                list(native.decoded_bgzf(f, 2))

    def test_crc_and_partition_guard(self):
        raw = bytearray(self.shards[1].read_bytes())
        raw[-8] ^= 1
        self.shards[1].write_bytes(raw)
        with self.assertRaises(gzip.BadGzipFile):
            self.merge(row('A', 2))
        with self.assertRaises(hc.BindingError):
            hc.merge_shards(self.shards, [('A', 'C'), ('B', 'D')], self.dictionary,
                            self.d/'no', ordered_prefix='/usr')


if __name__ == '__main__':
    unittest.main()
