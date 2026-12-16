"""Failure isolation in the chromosome scheduler, using Python-only workers."""
import subprocess
import sys

import pytest

from fudan_wgs_toolkit.fast_glm.gene_pool import dispatch_chromosomes


def test_continue_drains_queue_once_and_reports_every_failure(tmp_path):
    order = [4, 1, 2, 6, 8]
    code = ("import sys; chrom = int(sys.argv[-1]); "
            "raise SystemExit({4: 9, 2: 7}.get(chrom, 0))")
    started = []
    completed = {}
    active = {}

    def record(event, device, chrom, rc):
        if event == "started":
            assert device not in active
            active[device] = chrom
            started.append(chrom)
        else:
            assert active.pop(device) == chrom
            completed[chrom] = rc

    with pytest.raises(RuntimeError, match="chromosome exit codes") as error:
        dispatch_chromosomes([sys.executable, "-c", code], order, [0, 1], tmp_path,
                             on_event=record, continue_on_error=True)
    assert started == order and not active
    assert completed == {4: 9, 1: 0, 2: 7, 6: 0, 8: 0}
    for text in ("4: 9", "2: 7", "pending []"):
        assert text in str(error.value)


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_supervisor_stop_reaps_workers_and_cancels_pending(tmp_path, monkeypatch, interrupt):
    # The launcher translates SIGTERM into SystemExit. Neither it nor Ctrl-C
    # should be interpreted as a recoverable chromosome failure.
    popen = subprocess.Popen
    workers = []

    def launch(*args, **kwargs):
        workers.append(popen(*args, **kwargs))
        return workers[-1]

    def stop(event, device, chrom, rc):
        if event == "started" and chrom == 2:
            raise interrupt()

    monkeypatch.setattr(subprocess, "Popen", launch)
    with pytest.raises(interrupt):
        dispatch_chromosomes([sys.executable, "-c", "import time; time.sleep(30)"],
                             [1, 2, 3], [0, 1], tmp_path, on_event=stop,
                             continue_on_error=True)
    assert len(workers) == 2
    assert all(worker.returncode is not None for worker in workers)
    assert not (tmp_path / "chr03.log").exists()


def test_error_policy_requires_boolean(tmp_path):
    with pytest.raises(ValueError, match="continue_on_error"):
        dispatch_chromosomes(["unused"], [1], [0], tmp_path, continue_on_error="False")
