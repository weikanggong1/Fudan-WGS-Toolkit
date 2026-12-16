"""The scheduler tests use plain Python subprocesses, without GPU allocation."""
import sys

import pytest

from fudan_wgs_toolkit.fast_glm.gene_pool import dispatch_chromosomes


def test_assign_once_and_isolate(tmp_path):
    code = "import os,sys; print(os.environ['CUDA_VISIBLE_DEVICES'],sys.argv[-1])"
    active = {}
    devices = set()
    def record(event, device, chrom, rc):
        if event == "started":
            assert device not in active
            active[device] = chrom
            devices.add(device)
        else:
            assert active.pop(device) == chrom and rc == 0
    order = [3, 1, 4, 2, 9]
    done = dispatch_chromosomes([sys.executable, "-c", code], order, [4, 2, 5],
                                tmp_path, on_event=record)
    assert done == dict.fromkeys(order, 0)
    assert not active and devices == {"4", "2", "5"}
    for chrom in order:
        d, c = (tmp_path / f"chr{chrom:02d}.log").read_text().split()
        assert d in devices and c == str(chrom)


@pytest.mark.parametrize("chrom,devices", [
    ([1, 1], [0]), ([23], [0]), ([1], [1, "1"]), ([1], []), ([2], ["1,2"]),
])
def test_reject_invalid_plan(tmp_path, chrom, devices):
    with pytest.raises(ValueError):
        dispatch_chromosomes(["unused"], chrom, devices, tmp_path)


def test_fail_closed(tmp_path):
    with pytest.raises(RuntimeError, match="exit codes"):
        dispatch_chromosomes([sys.executable, "-c", "raise SystemExit(5)"],
                             [2, 7], [0], tmp_path)
    assert not (tmp_path / "chr07.log").exists()
