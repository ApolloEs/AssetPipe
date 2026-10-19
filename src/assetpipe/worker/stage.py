"""The contract between the worker and pipeline stage

A stage is a function `(StageContext) -> Outcome`

- It returns its database writes as an Outcome and never performs them itself
    The queue applies the Outcome inside the lease-fenced transaction
- Raising any exception means the attempt failed, the worker records it
- Raising aborted means the lease was lost, the worker writes nothing

File go in ctx.workdir only. It belongs to this attempt alone (task + token)
so a stale worker can never overwrite the files of the worker that replaced it,
and the worker deletes it whenever the attempt does not complete
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from sqlalchemy import Engine

from assetpipe.config import Settings
from assetpipe.queue.tasks import Lease, Outcome



class Aborted(Exception):
    """The lease was lost mid-stage. Nothing from this attempt may be written"""


class SubprocessFailed(Exception):
    """An external tool failed. The message carries the end of its output"""

@dataclass(frozen=True)
class StageContext:
    lease: Lease
    workdir: Path
    engine: Engine # Read only
    settings: Settings
    should_abort: Callable[[], bool]

    def check(self) -> None:
        """Raise Aborted if the lease is lost. Call between long steps"""
        if self.should_abort():
            raise Aborted(f"task {self.lease.task_id} token {self.lease.token}")

    def relative(self, path: Path) -> str:
        """A file under storage, as it is stored in the database.

        Relative, because the web container mounts the same storage at a
        different absolute path.
        """
        return path.relative_to(self.settings.storage_dir).as_posix()

    def absolute(self, stored: str) -> Path:
        """The real file for a path stored by relative()."""
        return self.settings.storage_dir / stored


class Stage(Protocol):
    def __call__(self, ctx: StageContext) -> Outcome: ...

def run_subprocess(
        cmd: Sequence[str | Path],
        ctx: StageContext,
        *,
        log_name: str,
        poll: float = 0.2,
        grace: float = 0.5,
        timeout: float | None = None,
        ok_exit_codes: Sequence[int] = (0,),
) -> int:
    """Run an external tool, killing it as soon as the lease is lost

    Output (stdout and stderr together) goes to <workdir>/<log_name>.log
    Raises aborted if the lease is lost, SubprocessFailed on a non-zero exit or timeout

    ok_exit_codes: codes that are an answer, not a failure (a validator exits 1
    when the file it checked is invalid). Returns the exit code.
    """
    tool = Path(cmd[0]).name
    log_path = ctx.workdir / f"{log_name}.log"
    started = time.monotonic()

    with log_path.open("wb") as log:
        proc = subprocess.Popen(
            [str(part) for part in cmd],
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=ctx.workdir,
        )
        try:
            while True:
                try:
                    proc.wait(timeout=poll)
                    break
                except subprocess.TimeoutExpired:
                    pass

                if ctx.should_abort():
                    _stop(proc, grace)
                    raise Aborted(f"{tool} killed: lease_lost")
                if timeout is not None and time.monotonic() - started > timeout:
                    _stop(proc, grace)
                    raise SubprocessFailed(f"{tool} timed out after {timeout:.0f}s")

        except BaseException:
            # Whatever happened (Ctrl+C included) never leave the tool running
            if proc.poll() is None:
                _stop(proc, grace)
            raise

    if proc.returncode not in ok_exit_codes:
        raise SubprocessFailed(
            f"{tool} exited with code {proc.returncode}:\n{_tail(log_path)}"
        )
    return proc.returncode


def _stop(proc: subprocess.Popen[bytes], grace: float) -> None:
    """Ask the process to exit then force it after `grace` seconds"""
    proc.terminate()
    try:
        proc.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()

def _tail(path: Path, lines: int = 20) -> str:
    """The last lines of a log, for the error message stored on the task"""
    text = path.read_text(encoding="utf-8", errors="replace")
    return "\n".join(text.splitlines()[-lines:])



