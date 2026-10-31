"""What every judging stage shares: the validator, and how a verdict is written.

Validate and optimize both run Khronos glTF-Validator (addendum 7 re-runs it
after gltfpack), both write one validation_results row per clause, and both
quarantine on a failed hard clause. One implementation, so the two can never
record or quarantine differently.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, text

from assetpipe.config import Settings
from assetpipe.contract import CONTRACT_VERSION
from assetpipe.contract.profile import Profile
from assetpipe.contract.report import ClauseResult
from assetpipe.worker.stage import StageContext, run_subprocess

GLTF_VALIDATOR_TIMEOUT_SECONDS = 120.0


class CheckFailed(RuntimeError):
    """The checks could not be run (a missing tool, no report). Not a verdict."""


def gltf_validator_executable(settings: Settings) -> str:
    found = shutil.which(settings.gltf_validator_bin) or (
        settings.gltf_validator_bin if Path(settings.gltf_validator_bin).is_file() else None
    )
    if found is None:
        raise CheckFailed(
            f"glTF-Validator not found at {settings.gltf_validator_bin!r}: "
            "set GLTF_VALIDATOR_BIN in .env"
        )
    return found


def run_gltf_validator(ctx: StageContext, glb: Path) -> dict[str, Any]:
    """Khronos glTF-Validator's JSON report on a copy of `glb` in this workdir.

    The validator writes <file>.report.json beside its input, so it is given
    a copy here rather than another stage's file. Exit code 1 means the file
    has errors: that is an answer for the format clause, not a crash.
    """
    copy = ctx.workdir / f"checked-{glb.name}"
    shutil.copyfile(glb, copy)
    run_subprocess(
        [gltf_validator_executable(ctx.settings), str(copy)],
        ctx,
        log_name="gltf_validator",
        timeout=GLTF_VALIDATOR_TIMEOUT_SECONDS,
        ok_exit_codes=(0, 1),
    )
    report = copy.with_name(copy.name + ".report.json")
    if not report.is_file():
        raise CheckFailed("glTF-Validator exited but wrote no report")
    return json.loads(report.read_text(encoding="utf-8"))


def record_results(
    conn: Connection, ctx: StageContext, profile: Profile, results: tuple[ClauseResult, ...]
) -> None:
    """One validation_results row per clause and level, keyed by this task's id."""
    conn.execute(
        text(
            """
            INSERT INTO validation_results
                (part_job_id, task_id, clause, lod, severity, passed, detail, profile,
                 contract_version)
            VALUES (:part_job_id, :task_id, :clause, :lod, :severity, :passed,
                    CAST(:detail AS jsonb), :profile, :contract_version)
            """
        ),
        [
            {
                "part_job_id": ctx.lease.part_job_id,
                "task_id": ctx.lease.task_id,
                "clause": r.clause,
                "lod": r.lod,
                "severity": r.severity,
                "passed": r.passed,
                # The fingerprint pins which version of the profile's rules
                # judged this: editing the file later does not rewrite history.
                "detail": json.dumps(
                    {"title": r.title, "profile_fingerprint": profile.fingerprint, **r.detail},
                    default=_plain,
                ),
                "profile": profile.name,
                "contract_version": CONTRACT_VERSION,
            }
            for r in results
        ],
    )


def quarantine(conn: Connection, part_id, job_id) -> None:
    conn.execute(
        text("UPDATE part_jobs SET status = 'QUARANTINED' WHERE id = :id AND status = 'PROCESSING'"),
        {"id": part_id},
    )
    # The machine refused the output, so the job failed, once no part can
    # still succeed. In single mode that is now. The part says why.
    conn.execute(
        text(
            """
            UPDATE jobs SET status = 'FAILED'
            WHERE id = :id AND status = 'IN_PROGRESS'
              AND NOT EXISTS (
                  SELECT 1 FROM part_jobs
                  WHERE job_id = :id AND status NOT IN ('FAILED', 'REJECTED', 'QUARANTINED')
              )
            """
        ),
        {"id": job_id},
    )


def _plain(value: Any) -> Any:
    """numpy scalars in clause details become plain JSON numbers."""
    return value.item() if hasattr(value, "item") else str(value)
