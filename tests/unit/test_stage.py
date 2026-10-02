"""run_subprocess: the worker side of addendum 3b for external tools.

A small Python script stands in for Blender, so these run anywhere. The
"ticker" appends to a file every 50ms; once it stops growing, the process is
really gone, which is checked the same way on Windows and Linux.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from uuid import uuid4

import pytest

from assetpipe.queue.tasks import Lease
from assetpipe.worker.stage import Aborted, StageContext, SubprocessFailed, run_subprocess

TICKER = (
    "import time\n"
    "while True:\n"
    "    with open('ticks', 'a') as f:\n"
    "        f.write('.')\n"
    "    time.sleep(0.05)\n"
)


def make_ctx(workdir: Path, should_abort=lambda: False) -> StageContext:
    lease = Lease(
        task_id=uuid4(),
        token=1,
        worker_id="worker-a",
        stage="normalize",
        job_id=uuid4(),
        part_job_id=uuid4(),
        attempt=1,
    )
    return StageContext(
        lease=lease,
        workdir=workdir,
        engine=None,  # type: ignore[arg-type]  # run_subprocess never touches it
        settings=None,  # type: ignore[arg-type]
        should_abort=should_abort,
    )


def abort_after(seconds: float):
    deadline = time.monotonic() + seconds
    return lambda: time.monotonic() >= deadline


def stopped_ticking(ticks: Path) -> bool:
    before = ticks.stat().st_size
    time.sleep(0.3)  # six ticks' worth
    return ticks.stat().st_size == before


def test_successful_tool_writes_its_log(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    run_subprocess([sys.executable, "-c", "print('mesh exported')"], ctx, log_name="export")
    assert "mesh exported" in (tmp_path / "export.log").read_text()


def test_failing_tool_raises_with_the_end_of_its_output(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    script = "import sys; print('non-manifold edge at vertex 12'); sys.exit(3)"
    with pytest.raises(SubprocessFailed) as caught:
        run_subprocess([sys.executable, "-c", script], ctx, log_name="normalize")
    message = str(caught.value)
    assert "exited with code 3" in message
    assert "non-manifold edge at vertex 12" in message


def test_lost_lease_kills_the_tool_and_raises_aborted(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path, should_abort=abort_after(0.5))
    started = time.monotonic()

    # Aborted specifically: a SubprocessFailed here would make the worker
    # record a failure, i.e. write after losing its lease.
    with pytest.raises(Aborted):
        run_subprocess([sys.executable, "-c", TICKER], ctx, log_name="blender", grace=1.0)

    assert time.monotonic() - started < 3.0
    assert stopped_ticking(tmp_path / "ticks")


def test_timeout_kills_the_tool_and_raises_subprocess_failed(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)

    # SubprocessFailed specifically: a timeout is a failure to record, not a lost lease.
    with pytest.raises(SubprocessFailed, match="timed out"):
        run_subprocess(
            [sys.executable, "-c", TICKER], ctx, log_name="blender", timeout=0.5, grace=1.0
        )

    assert stopped_ticking(tmp_path / "ticks")


def test_check_raises_aborted_once_the_lease_is_lost(tmp_path: Path) -> None:
    lost = False
    ctx = make_ctx(tmp_path, should_abort=lambda: lost)
    ctx.check()  # still held: no error
    lost = True
    with pytest.raises(Aborted):
        ctx.check()
