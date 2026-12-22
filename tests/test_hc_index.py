"""Fail closed on changed HC indices, BED ranges, query order and partial output."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import shutil
import tempfile
import unittest

from fudan_wgs_toolkit import _preprocessing_hc_index as idx
from fudan_wgs_toolkit import _preprocessing_hc_parallel as hc
from fudan_wgs_toolkit import _preprocessing_hc_stream as stream
from fudan_wgs_toolkit import _preprocessing_io as io


def digest(data):
    return sha256(data).hexdigest()


def part(data):
    return dict(bytes=len(data), records=data.count(b'\n'),
                sha256=digest(data), exit=0 if data else None)


class Index(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.groups = [['A', 'B'], ['C'], ['D', 'E']]
        self.dictionary = [('A', 100), ('B', 101), ('C', 102), ('D', 103), ('E', 104)]
        self.observed = ['A', 'B', 'E']
        self.header = (b'##fileformat=VCFv4.2\n'
                       b'#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tfixture\n')
        self.configure([b'A\t1\t.\tG\tA\t.\t.\t.\tGT\t0/1\n'
                        b'B\t101\t.\tG\tA\t.\t.\t.\tGT\t1/1\n',
                        b'', b'E\t104\t.\tG\tC\t.\t.\t.\tGT\t0/1\n'])

    def configure(self, bodies):
        self.decoded = self.header + b''.join(bodies)
        self.expected = dict(
            header_sha256=digest(self.header), header_bytes=len(self.header),
            decoded_bytes=len(self.decoded), decoded_sha256=digest(self.decoded),
            records=sum(x.count(b'\n') for x in bodies),
            shards=[dict(records=x.count(b'\n'), body_ordered_sha256=digest(x)) for x in bodies])
        self.queries = dict(header=part(self.header), groups=[part(b) for b in bodies])
        self.index = dict(index_exit=0, decoded=dict(bytes=len(self.decoded),
                                                    sha256=digest(self.decoded)))

    def ranges(self):
        return idx._ranges(self.root, self.dictionary, self.observed, self.groups)

    def test_ordered_whole_contigs_and_unobserved_group(self):
        beds = self.ranges()
        self.assertEqual(self.ranges(), beds)
        self.assertEqual(len(beds), 3)
        self.assertIsNone(beds[1])
        for rec, data in [(beds[0], b'A\t0\t100\nB\t0\t101\n'), (beds[2], b'E\t0\t104\n')]:
            self.assertEqual(io.bound(rec['path']), rec)
            self.assertEqual(Path(rec['path']).read_bytes(), data)
        Path(beds[0]['path']).write_bytes(b'A\t0\t99\n')
        with self.assertRaises(hc.BindingError):
            self.ranges()

    def test_reject_range_order_duplicates_and_gaps(self):
        for obs, groups in [
            (['A', 'A'], self.groups), (['E', 'A'], self.groups), (['Z'], self.groups),
            (self.observed, self.groups[::-1]), (self.observed, self.groups[1:]),
            (self.observed, self.groups + [['E']]),
        ]:
            with self.subTest(observed=obs, groups=groups), self.assertRaises(hc.BindingError):
                idx._ranges(self.root, self.dictionary, obs, groups)

    def test_index_exit_and_full_stream_digest(self):
        idx._check_index(self.index, self.expected)
        for field, value in [('sha256', digest(self.decoded[:-1])),
                             ('bytes', len(self.decoded)-1), ('index_exit', 1)]:
            bad = deepcopy(self.index)
            (bad if field == 'index_exit' else bad['decoded'])[field] = value
            with self.subTest(field=field), self.assertRaises(hc.BindingError):
                idx._check_index(bad, self.expected)

    def test_query_omission_order_hash_and_exit(self):
        idx._check_readback(self.queries, self.expected)
        cases = [('header', 'bytes', len(self.header)-1), ('header', 'exit', 1),
                 ('header', 'sha256', digest(b'other')), (1, 'exit', 0), (2, 'exit', None),
                 (0, 'records', 1), (2, 'sha256', digest(b'changed')), (1, 'bytes', 1)]
        for which, key, value in cases:
            bad = deepcopy(self.queries)
            (bad['header'] if which == 'header' else bad['groups'][which])[key] = value
            with self.subTest(which=which, key=key), self.assertRaises(hc.BindingError):
                idx._check_readback(bad, self.expected)
        for chunks in [self.queries['groups'][:2], self.queries['groups'][::-1]]:
            with self.assertRaises(hc.BindingError):
                idx._check_readback(dict(self.queries, groups=chunks), self.expected)
        for key in ('decoded_bytes', 'records'):
            with self.assertRaises(hc.BindingError):
                idx._check_readback(self.queries, dict(self.expected, **{key:1}))

    def test_empty_reference_coverage(self):
        self.configure([b'', b'', b''])
        self.observed = []
        self.assertEqual(self.ranges(), [None, None, None])
        idx._check_index(self.index, self.expected)
        idx._check_readback(self.queries, self.expected)

    @unittest.skipUnless(shutil.which('tabix'), 'tabix not installed')
    def test_htslib_and_tabix_real_round_trip(self):
        tabix = Path(shutil.which('tabix')).resolve()
        library = tabix.parent.parent / 'lib/libhts.so'
        if not library.is_file():
            self.skipTest('tabix and libhts.so must share a prefix')
        beds = self.ranges()
        for threads in (2, 8):
            path = self.root/f'calls{threads}.g.vcf.gz'
            path.write_bytes(b''.join(stream._encode(self.decoded)) + stream.EOF_BLOCK)
            built = idx.build_checked(path, library, threads)
            idx._check_index(built, self.expected)
            self.assertEqual(self.index, built)
            with self.assertRaises(hc.BindingError):
                idx.build_checked(path, library, threads)
            queries = idx.readback(path, tabix, beds, threads)
            idx._check_readback(queries, self.expected)
            self.assertEqual(queries, self.queries)
        Path(beds[2]['path']).write_bytes(b'E\t0\t1\n')
        with self.assertRaises(hc.BindingError):
            idx.readback(path, tabix, beds, 2)


if __name__ == '__main__':
    unittest.main()
