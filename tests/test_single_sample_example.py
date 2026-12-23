"""Keep the two published full-reference recipes bound to the installed API."""
import inspect
import json
from pathlib import Path
import runpy
import unittest

from fudan_wgs_toolkit import single_subj_preprocessing


class PublishedRecipes(unittest.TestCase):
    def setUp(self):
        demo = Path(__file__).resolve().parents[1] / "examples/single_sample.py"
        self.configure = runpy.run_path(str(demo))["configuration"]

    def config(self, mode):
        opts = self.configure(
            mode=mode, sample_id="demo", prefix=Path("/opt/env"), data=Path("/data/wgs"),
            output=Path("/work/results") / mode, build=Path("/work/build"),
            cpus=list(range(96 if mode == "gpu" else 32)),
            gpu_uuid="GPU-00000000-0000-0000-0000-000000000000" if mode == "gpu" else None,
        )
        bound = inspect.signature(single_subj_preprocessing).bind(**json.loads(json.dumps(opts)))
        bound.apply_defaults()
        return bound.arguments

    def test_paired_inputs_and_original_caller(self):
        cpu, gpu = self.config("cpu"), self.config("gpu")
        for name in ("sample_id", "read1", "read2", "reference_fasta", "known_sites",
                     "reference_validation_assets", "intervals"):
            self.assertEqual(cpu[name], gpu[name])
        self.assertNotEqual(cpu["output_dir"], gpu["output_dir"])
        self.assertEqual(cpu["cpu_threads"], 32)
        self.assertIsNone(cpu["gpu_uuid"])
        self.assertEqual(cpu["bqsr_mode"], "original")
        self.assertEqual(cpu["haplotypecaller_workers"], 1)
        self.assertEqual(cpu["post_backend"], "original")
        self.assertIsNone(cpu["intervals"])

    def test_accelerated_configuration(self):
        gpu = self.config("gpu")
        self.assertEqual(gpu["cpu_threads"], 96)
        self.assertEqual(gpu["alignment_shards"], 2)
        self.assertEqual(gpu["alignment_mode"], "seed_bulk")
        self.assertEqual(gpu["bqsr_input"], "bam")
        self.assertEqual(gpu["bqsr_bam_readers"], 32)
        self.assertEqual(gpu["haplotypecaller_workers"], 20)
        self.assertEqual(gpu["hc_cuda_mask"], 15)
        for key in ("fastq_backend", "pairhmm_backend", "post_backend", "plink_backend"):
            self.assertEqual(gpu[key], "cuda")
        for key in ("seed_retry", "hc_pipeline", "hc_replay", "stream_recalibration",
                    "parallel_markdup"):
            self.assertIs(gpu[key], True)
