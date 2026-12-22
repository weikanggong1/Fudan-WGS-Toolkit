"""Regression cases for the CUDA alignment/insert-size count summaries."""
from collections import Counter
import math
from pathlib import Path
import tempfile
import unittest

from fudan_wgs_toolkit._preprocessing_qc_cuda import multi


def example():
    # Alignment counters in the on-disk order used by multi11::write_stats.
    c = [10, 10, 0, 10, 1000, 9, 900, 875, 11, 9, 2, 10, 0, 5, 1, 10, 0, 0, 0, 0, 0]
    h = [Counter({100: 10}), Counter({100: 10}), Counter({0: 1, 1: 9}), Counter({17: 8})]
    return ([c, c, [0]*21], [h, h, [Counter() for _ in h]],
            [Counter({270: 9}), Counter({370: 1}), Counter()])


class MultipleMetrics(unittest.TestCase):
    def test_sparse_tail_and_widths(self):
        counts = {100: 1, 101: 2, 102: 2, 240_000_000: 1}
        row, bins = multi._insert_summary(counts, "FR")
        values = dict(zip(multi._INSERT, row))
        self.assertEqual(values["MEDIAN_INSERT_SIZE"], 101.5)
        self.assertEqual(values["MODE_INSERT_SIZE"], 101)
        self.assertEqual(values["MAX_INSERT_SIZE"], 240_000_000)
        self.assertEqual(values["MEDIAN_ABSOLUTE_DEVIATION"], .5)
        self.assertEqual(values["WIDTH_OF_10_PERCENT"], 1)
        self.assertEqual(values["WIDTH_OF_50_PERCENT"], 3)
        self.assertEqual(values["WIDTH_OF_99_PERCENT"], 2*(240_000_000-101)+1)
        self.assertAlmostEqual(values["MEAN_INSERT_SIZE"], 101.2)
        self.assertAlmostEqual(values["STANDARD_DEVIATION"], math.sqrt(.7))
        self.assertEqual(bins, {100: 1, 101: 2, 102: 2})

    def test_bad_cycles_and_histogram_union(self):
        (rows, hist), (sizes, distribution) = multi._tables(*example())
        pair = dict(zip(multi._ALIGNMENT, rows[2]))
        self.assertEqual(pair["BAD_CYCLES"], 2)
        self.assertEqual(pair["PF_HQ_MEDIAN_MISMATCHES"], 1)
        self.assertEqual(pair["PCT_CHIMERAS"], 0.1)
        self.assertEqual(hist["PAIRED_ALIGNED_LENGTH_COUNT"], {100: 20})
        self.assertNotIn("UNPAIRED_TOTAL_LENGTH_COUNT", hist)
        self.assertEqual([s[8] for s in sizes], ["FR", "RF"])
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "qc"
            multi._write(dest, "InsertSizeMetrics", multi._INSERT, "insert_size", sizes, distribution)
            body = dest.read_text(encoding="ascii")
            self.assertIn("270\t9\t0\n370\t0\t1\n", body)
            self.assertIn("\t?\t1\tRF", body)  # singleton sample standard deviation

    def test_category_cutoff_is_picard_float(self):
        counts, hist, inserts = example()
        inserts[0][270] = 19
        _, (sizes, _) = multi._tables(counts, hist, inserts)
        # MINIMUM_PCT defaults to a widened 0.05f, slightly above 1/20.
        self.assertEqual([s[8] for s in sizes], ["FR"])

    def test_reject_partial_or_inconsistent_counts(self):
        counts, hist, _ = example()
        lines = []
        for group, (values, tables) in enumerate(zip(counts, hist)):
            lines.append(f"C {group} " + " ".join(map(str, values)))
            for key in sorted(set().union(*tables)):
                lines.append(f"H {group} {key} " + " ".join(str(h[key]) for h in tables))
        good = "\n".join(lines + ["I 0 300 10", "END", ""])
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "counts"
            src.write_text(good, encoding="ascii")
            self.assertEqual(multi._parse(src)[2][0], {300: 10})
            for broken in (good[:-4], good + "extra\n", good.replace("100 10 10", "100 9 10"),
                           good.replace("I 0 300 10\n", "")):
                src.write_text(broken, encoding="ascii")
                with self.assertRaises(ValueError):
                    multi._parse(src)


if __name__ == "__main__":
    unittest.main()
