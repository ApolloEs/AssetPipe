"""Suggest mode's timeout: when the rented GPU is about to go idle with only gates
waiting, the gpu-manager applies the judge's suggestions nobody has decided on,
so the rental keeps working instead of being released (decision 0012).

A suggestion is due when its job is still at the same round, in suggest mode,
on a GPU provider, and the suggestion would pass the auto rule: confident,
unflagged, within JUDGE_MAX_REGENERATES, with the mode, profile or up direction
known (and the front, when the profile requires one). "Switched on in models.yaml" is not required: you chose suggest for the
job, and the timeout is part of suggest. A doubtful suggestion still waits.

Applying goes through the gates service like any decision, as the judge, with
"timeout:" before its reason. A suggestion that cannot be applied after all is
marked waiting, with the reason, so it is never due again.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from sqlalchemy import Connection, Row, text

from assetpipe.gates.service import (
    CONCEPT_COLUMNS,
    Gates,
    NotFound,
    Refused,
    front_required,
)
from assetpipe.judge.apply import (
    APPLY,
    Situation,
    asset_decision,
    concept_decision,
    concept_situation,
    judge_regenerates,
    rule,
)
from assetpipe.judge.core import Judgement
from assetpipe.judge.stage import concept_round_key
from assetpipe.llm.config import load_models
from assetpipe.parts import PROFILE
from assetpipe.providers import GPU_PROVIDERS

log = logging.getLogger(__name__)


def _suggestions(conn: Connection, providers: Sequence[str]) -> list[Row]:
    """The latest suggested judgement per gate, of suggest-mode jobs on these providers."""
    return conn.execute(
        text(
            """
            SELECT DISTINCT ON (coalesce(g.part_job_id, g.job_id))
                   g.id, g.job_id, g.part_job_id, g.gate, g.version, g.round_key, g.decision, g.chosen,
                   g.instruction, g.front, g.confidence, g.flags, g.reason
            FROM judgements g JOIN jobs j ON j.id = g.job_id
            WHERE g.outcome = 'suggested' AND j.gate_mode = 'suggest' AND j.provider = ANY(:providers)
            ORDER BY coalesce(g.part_job_id, g.job_id), g.created_at DESC
            """
        ),
        {"providers": list(providers)},
    ).all()


def _judgement(row: Row) -> Judgement:
    return Judgement(decision=row.decision, chosen=row.chosen, instruction=row.instruction, front=row.front,
                     confidence=row.confidence, flags=tuple(row.flags or ()), reason=f"timeout: {row.reason}")


def _check(
    conn: Connection, row: Row, max_regenerates: int, profiles_dir, *, lock: bool,
) -> tuple[str, Row | None, str | None]:
    """("apply" | "waiting" | "stale", the locked job or part, why it waits)."""
    role = load_models().roles["concept_judge" if row.gate == "concept" else "asset_judge"]
    common = dict(gate_mode="auto", auto_allowed=True, threshold=role.auto_threshold,
                  regenerates=judge_regenerates(conn, row.job_id, row.part_job_id, row.gate),
                  max_regenerates=max_regenerates)
    lock_sql = " FOR UPDATE" if lock else ""
    if row.gate == "concept":
        job = conn.execute(text(f"SELECT {CONCEPT_COLUMNS} FROM jobs WHERE id = :id{lock_sql}"),
                           {"id": row.job_id}).one()
        if job.status != "CONCEPT_REVIEW" or concept_round_key(job.concept_paths) != row.round_key:
            return "stale", None, None
        verdict = rule(_judgement(row), None, concept_situation(job, **common))
        return ("apply", job, None) if verdict.action == APPLY else ("waiting", job, verdict.reason)
    part = conn.execute(
        text(f"SELECT p.status, p.raw_mesh_path, p.raw_up_axis, {PROFILE} AS profile "
             f"FROM part_jobs p JOIN jobs j ON j.id = p.job_id WHERE p.id = :id{' FOR UPDATE OF p' if lock else ''}"),
        {"id": row.part_job_id},
    ).one()
    if part.status != "ASSET_REVIEW" or part.raw_mesh_path != row.round_key:
        return "stale", None, None
    situation = Situation(gate="asset", up_axis=part.raw_up_axis,
                          front_required=front_required(part.profile, profiles_dir), **common)
    verdict = rule(_judgement(row), None, situation)
    return ("apply", part, None) if verdict.action == APPLY else ("waiting", part, verdict.reason)


def due(conn: Connection, max_regenerates: int, profiles_dir, providers: Sequence[str] = GPU_PROVIDERS) -> int:
    """How many suggestions the timeout would apply now. Read-only."""
    return sum(_check(conn, row, max_regenerates, profiles_dir, lock=False)[0] == "apply"
               for row in _suggestions(conn, providers))


def apply_due(conn: Connection, gates: Gates, max_regenerates: int,
              providers: Sequence[str] = GPU_PROVIDERS) -> int:
    """Apply every due suggestion, in the caller's transaction. Returns how many were applied."""
    applied = 0
    for row in _suggestions(conn, providers):
        action, locked, why = _check(conn, row, max_regenerates, gates.profiles_dir, lock=True)
        decision_id = None
        if action == "apply":
            judgement = _judgement(row)
            try:
                with conn.begin_nested():
                    if row.gate == "concept":
                        _, decision_id = gates.decide_concept(conn, row.job_id, concept_decision(judgement, locked),
                                                              decided_by=f"judge:{row.version}")
                    else:
                        decision_id = gates.decide_asset(conn, row.part_job_id, asset_decision(judgement),
                                                         decided_by=f"judge:{row.version}")
            except (Refused, NotFound) as exc:
                action, why = "waiting", f"the timeout was refused: {exc}"
        outcome = {"apply": "timeout_applied", "waiting": "waiting", "stale": "stale"}[action]
        conn.execute(
            text("UPDATE judgements SET outcome = :outcome, waiting_reason = :why, gate_decision_id = :decision, "
                 "updated_at = now() WHERE id = :id"),
            {"outcome": outcome, "why": why if outcome == "waiting" else None, "decision": decision_id, "id": row.id},
        )
        if outcome == "timeout_applied":
            applied += 1
            log.info("job %s: the GPU was about to go idle; applied the judge's %s at the %s gate",
                     row.job_id, row.decision, row.gate)
    return applied
