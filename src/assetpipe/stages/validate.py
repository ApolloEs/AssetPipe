"""Validate stage: prove the normalized mesh meets its contract, or quarantine it.

Checks run independently of normalize: the mesh is measured with trimesh,
never Blender, and every clause gets its own validation_results row, passed
or not, so failure rates can be reported per clause.

The validator reports and never repairs (spec 3.1). If normalize produced
something non-compliant, that is a normalize bug, and quarantining it keeps
the bug visible instead of hiding it.

Quarantine is a verdict, not an error: the task succeeds, the part becomes
QUARANTINED with its failing clauses on record, and nothing runs after it.
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, text

from assetpipe.config import Settings
from assetpipe.contract import CONTRACT_VERSION, Expectation, check_mesh
from assetpipe.contract.asset import load_asset
from assetpipe.contract.clauses.format import format_clause
from assetpipe.contract.clauses.provenance import Provenance, f1_provenance_complete
from assetpipe.contract.profile import Profile, load_profile
from assetpipe.contract.report import ClauseResult, Verdict
from assetpipe.providers.base import Provider
from assetpipe.queue.tasks import NewTask, Outcome
from assetpipe.worker.stage import Stage, StageContext, run_subprocess

log = logging.getLogger(__name__)

GLTF_VALIDATOR_TIMEOUT_SECONDS = 120.0


class ValidateFailed(RuntimeError):
    """The checks could not be run (a missing tool, no report). Not a verdict."""


def gltf_validator_executable(settings: Settings) -> str:
    found = shutil.which(settings.gltf_validator_bin) or (
        settings.gltf_validator_bin if Path(settings.gltf_validator_bin).is_file() else None
    )
    if found is None:
        raise ValidateFailed(
            f"glTF-Validator not found at {settings.gltf_validator_bin!r}: "
            "set GLTF_VALIDATOR_BIN in .env"
        )
    return found


def run_gltf_validator(ctx: StageContext, glb: Path) -> dict[str, Any]:
    """Khronos glTF-Validator's JSON report on a copy of `glb` in this workdir.

    The validator writes <file>.report.json beside its input, so it is given
    a copy here rather than the previous stage's file. Exit code 1 means the
    file has errors: that is an answer for the format clause, not a crash.
    """
    copy = ctx.workdir / glb.name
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
        raise ValidateFailed("glTF-Validator exited but wrote no report")
    return json.loads(report.read_text(encoding="utf-8"))


def make_validate_stage(providers: Mapping[str, Provider]) -> Stage:
    """Providers are needed only for their declared output licence (F1)."""

    def validate(ctx: StageContext) -> Outcome:
        part_id, job_id = ctx.lease.part_job_id, ctx.lease.job_id
        with ctx.engine.connect() as conn:
            row = conn.execute(
                text(
                    """
                    SELECT p.status, p.normalized_glb_path, p.raw_up_axis,
                           j.declared_size_meters, j.profile, j.confirmed_mode,
                           j.prompt, j.seed, j.provider, j.provider_model_version,
                           EXISTS (SELECT 1 FROM gate_decisions d
                                   WHERE d.job_id = j.id AND d.gate = 'concept'
                                     AND d.decision = 'accept') AS concept_accepted,
                           EXISTS (SELECT 1 FROM gate_decisions d
                                   WHERE d.part_job_id = p.id AND d.gate = 'asset'
                                     AND d.decision = 'accept') AS asset_accepted
                    FROM part_jobs p JOIN jobs j ON j.id = p.job_id
                    WHERE p.id = :id
                    """
                ),
                {"id": part_id},
            ).one()

        if row.status != "PROCESSING" or row.normalized_glb_path is None:
            return Outcome()  # stopped or rejected meanwhile: nothing to judge

        profile = load_profile(row.profile, ctx.settings.profiles_dir)
        glb = ctx.absolute(row.normalized_glb_path)
        asset = load_asset(glb)
        ctx.check()

        expect = Expectation(
            declared_size_meters=row.declared_size_meters,
            raw_up_axis=row.raw_up_axis,
            mode=row.confirmed_mode or "single",
        )
        results = check_mesh(asset, profile, expect)
        ctx.check()  # the mesh checks on a large asset take a few seconds
        results.append(format_clause(run_gltf_validator(ctx, glb)))

        provider = providers.get(row.provider)
        results.append(
            f1_provenance_complete(
                Provenance(
                    prompt=row.prompt,
                    seed=row.seed,
                    provider=row.provider,
                    provider_model_version=row.provider_model_version,
                    output_licence=provider.capabilities().output_licence if provider else None,
                    concept_accepted=row.concept_accepted,
                    asset_accepted=row.asset_accepted,
                )
            )
        )
        verdict = Verdict(tuple(results))
        log.info("part %s: %s", part_id, verdict.summary())

        def apply(conn: Connection) -> None:
            _record_results(conn, ctx, profile, verdict.results)
            if verdict.quarantined:
                _quarantine(conn, part_id, job_id)

        next_tasks = [] if verdict.quarantined else [NewTask("optimize", job_id, part_id)]
        return Outcome(apply=apply, next_tasks=next_tasks)

    return validate


def _record_results(
    conn: Connection, ctx: StageContext, profile: Profile, results: tuple[ClauseResult, ...]
) -> None:
    conn.execute(
        text(
            """
            INSERT INTO validation_results
                (part_job_id, task_id, clause, severity, passed, detail, profile, contract_version)
            VALUES (:part_job_id, :task_id, :clause, :severity, :passed,
                    CAST(:detail AS jsonb), :profile, :contract_version)
            """
        ),
        [
            {
                "part_job_id": ctx.lease.part_job_id,
                "task_id": ctx.lease.task_id,
                "clause": r.clause,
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


def _quarantine(conn: Connection, part_id, job_id) -> None:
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
