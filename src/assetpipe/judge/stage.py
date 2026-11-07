"""Judge stage: a gate's question -> a judgement, applied or shown (decision 0012).

One stage for both gates. A task without a part judges the job's concept round;
a task with a part judges that part's raw mesh. It is enqueued only for jobs
whose gate_mode is not manual:
- concept gate: by whichever of the concept and classify stages finishes
  second, so the judge knows the classifier's suggestion (or that it failed);
- asset gate: by the preview stage, once the four views are stored.

The call runs outside any transaction. Then one transaction locks the job (or
part), checks it still waits at the same round (round_key), records the
judgement and its cost, and, when the rule says so (judge/apply.py), applies
the decision through the gates service as "judge:<version>". A round that moved
on meanwhile (a person decided, a regenerate) records the judgement as stale.

A judge whose model has no key is None: the stage records nothing and the
gate simply waits for a person.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping
from typing import Any
from uuid import UUID

from sqlalchemy import Connection, Row, text

from assetpipe.contract.profile import ProfileError, load_profile
from assetpipe.costs.prices import api_call_cost
from assetpipe.gates.service import (
    CONCEPT_COLUMNS,
    Gates,
    NotFound,
    Refused,
    preselected,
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
from assetpipe.judge.core import (
    AssetCase,
    Candidate,
    ConceptCase,
    Judge,
    JudgeError,
    Judgement,
)
from assetpipe.llm.backends import Usage
from assetpipe.llm.config import load_models
from assetpipe.providers.base import Provider
from assetpipe.queue.tasks import Outcome
from assetpipe.worker.stage import Stage, StageContext

log = logging.getLogger(__name__)

PART_COLUMNS = """
    p.id, p.job_id, p.status, p.raw_mesh_path, p.raw_up_axis, p.source_image_path, p.preview_paths,
    j.prompt, j.declared_size_meters, j.profile, j.gate_mode
"""


def concept_round_key(concept_paths: Any) -> str:
    """What the concept judge was shown: the round's candidates."""
    return hashlib.sha256(json.dumps(concept_paths, sort_keys=True).encode()).hexdigest()[:16]


def _profile_line(name: str | None, profiles_dir) -> str | None:
    if not name:
        return None
    try:
        return f"{name}: {load_profile(name, profiles_dir).description}"
    except ProfileError:
        return None


def concept_case(job: Row, can_edit: bool, profiles_dir) -> ConceptCase:
    views = job.concept_views or {}
    return ConceptCase(
        prompt=job.prompt, size_m=float(job.declared_size_meters), can_edit=can_edit,
        profile=_profile_line(preselected(job.requested_profile, job.suggested_profile), profiles_dir),
        candidates=[Candidate(c["path"], tuple((v["view"], v["path"]) for v in views.get(c["path"]) or []))
                    for c in job.concept_paths or []],
    )


def record_judgement(
    conn: Connection, *, job_id: UUID, part_job_id: UUID | None, task_id: UUID | None, gate: str,
    judge: Judge, round_key: str, judgement: Judgement | None, error: str | None, usage: Usage | None,
    billed: bool, outcome: str, waiting_reason: str | None = None, gate_decision_id: UUID | None = None,
) -> None:
    cost_usd, detail = (api_call_cost(usage.model, usage.input_tokens, usage.output_tokens)
                        if usage else (None, None))
    j = judgement
    conn.execute(
        text(
            """
            INSERT INTO judgements (job_id, part_job_id, task_id, gate, version, model, round_key, status, error,
                                    decision, chosen, instruction, scores, confidence, flags, reason,
                                    outcome, waiting_reason, gate_decision_id,
                                    input_tokens, output_tokens, cost_usd)
            VALUES (:job_id, :part_job_id, :task_id, :gate, :version, :model, :round_key, :status, :error,
                    :decision, :chosen, :instruction, CAST(:scores AS jsonb), :confidence,
                    CAST(:flags AS jsonb), :reason, :outcome, :waiting_reason, :gate_decision_id,
                    :input_tokens, :output_tokens, :cost_usd)
            """
        ),
        {
            "job_id": job_id, "part_job_id": part_job_id, "task_id": task_id, "gate": gate,
            "version": judge.version, "model": judge.model,
            "round_key": round_key, "status": "ok" if j else "failed", "error": None if j else (error or "failed"),
            "decision": j and j.decision, "chosen": j and j.chosen, "instruction": j and j.instruction,
            "scores": json.dumps(j.scores) if j and j.scores else None,
            "confidence": j and j.confidence, "flags": json.dumps(list(j.flags) if j else []),
            "reason": j and j.reason, "outcome": outcome, "waiting_reason": waiting_reason,
            "gate_decision_id": gate_decision_id,
            "input_tokens": usage and usage.input_tokens, "output_tokens": usage and usage.output_tokens,
            "cost_usd": cost_usd,
        },
    )
    # Charged even when unusable, so its cost is recorded either way, as for the classifier
    if billed:
        conn.execute(
            text(
                """
                INSERT INTO cost_events (job_id, part_job_id, task_id, provider, kind, quantity, cost_usd, detail)
                VALUES (:job_id, :part_job_id, :task_id, :provider, 'api_call', 1, :cost_usd,
                        CAST(:detail AS jsonb))
                """
            ),
            {"job_id": job_id, "part_job_id": part_job_id, "task_id": task_id, "provider": judge.billed_as,
             "cost_usd": cost_usd, "detail": json.dumps(detail) if detail else None},
        )


def make_judge_stage(judges: Mapping[str, Judge | None], providers: Mapping[str, Provider]) -> Stage:
    def judge_stage(ctx: StageContext) -> Outcome:
        gates = Gates(providers, ctx.settings.profiles_dir)
        if ctx.lease.part_job_id is None:
            return _concept(ctx, judges.get("concept_judge"), gates)
        return _asset(ctx, judges.get("asset_judge"), gates)

    return judge_stage


def _call(ask) -> tuple[Judgement | None, str | None, Usage | None, bool]:
    """(judgement or None, error or None, usage, billed)"""
    try:
        judgement = ask()
    except JudgeError as exc:
        return None, str(exc), exc.usage, exc.billed
    return judgement, None, judgement.usage, True


def _concept(ctx: StageContext, judge: Judge | None, gates: Gates) -> Outcome:
    job_id = ctx.lease.job_id
    with ctx.engine.connect() as conn:
        job = conn.execute(text(f"SELECT {CONCEPT_COLUMNS} FROM jobs WHERE id = :id"), {"id": job_id}).one()
    if judge is None or job.status != "CONCEPT_REVIEW" or job.gate_mode == "manual":
        return Outcome()
    round_key = concept_round_key(job.concept_paths)
    case = concept_case(job, gates.can_edit(job.provider), ctx.settings.profiles_dir)
    judgement, error, usage, billed = _call(lambda: judge.concept(case))
    ctx.check()
    if error:
        log.warning("job %s: %s could not judge the concepts: %s", job_id, judge.version, error)
    role = load_models().roles["concept_judge"]

    def apply(conn: Connection) -> None:
        try:
            locked = gates.lock_concept_job(conn, job_id)
        except (NotFound, Refused):
            locked = None
        common = dict(job_id=job_id, part_job_id=None, task_id=ctx.lease.task_id, gate="concept", judge=judge,
                      round_key=round_key, judgement=judgement, error=error, usage=usage,
                      billed=billed)
        if locked is None or concept_round_key(locked.concept_paths) != round_key:
            record_judgement(conn, **common, outcome="stale")
            return
        situation = concept_situation(
            locked, gate_mode=locked.gate_mode, auto_allowed=role.auto, threshold=role.auto_threshold,
            regenerates=judge_regenerates(conn, job_id, None, "concept"),
            max_regenerates=ctx.settings.judge_max_regenerates,
        )
        verdict = rule(judgement, error, situation)
        if verdict.action != APPLY:
            record_judgement(conn, **common, outcome=verdict.action, waiting_reason=verdict.reason)
            return
        try:
            with conn.begin_nested():  # a refused decision leaves nothing half-written
                _, decision_id = gates.decide_concept(conn, job_id, concept_decision(judgement, locked),
                                                      decided_by=f"judge:{judge.version}")
        except Refused as exc:
            record_judgement(conn, **common, outcome="waiting", waiting_reason=f"the gate refused: {exc}")
            return
        record_judgement(conn, **common, outcome="applied", gate_decision_id=decision_id)

    return Outcome(apply=apply)


def _asset(ctx: StageContext, judge: Judge | None, gates: Gates) -> Outcome:
    part_id = ctx.lease.part_job_id
    with ctx.engine.connect() as conn:
        part = conn.execute(
            text(f"SELECT {PART_COLUMNS} FROM part_jobs p JOIN jobs j ON j.id = p.job_id WHERE p.id = :id"),
            {"id": part_id},
        ).one()
    if judge is None or part.status != "ASSET_REVIEW" or part.gate_mode == "manual" or not part.preview_paths:
        return Outcome()
    round_key = part.raw_mesh_path
    case = AssetCase(prompt=part.prompt, size_m=float(part.declared_size_meters), source=part.source_image_path,
                     views=part.preview_paths, profile=_profile_line(part.profile, ctx.settings.profiles_dir))
    judgement, error, usage, billed = _call(lambda: judge.asset(case))
    ctx.check()
    if error:
        log.warning("part %s: %s could not judge the mesh: %s", part_id, judge.version, error)
    role = load_models().roles["asset_judge"]

    def apply(conn: Connection) -> None:
        locked = conn.execute(
            text("SELECT p.status, p.raw_mesh_path, p.raw_up_axis, j.gate_mode "
                 "FROM part_jobs p JOIN jobs j ON j.id = p.job_id WHERE p.id = :id FOR UPDATE OF p"),
            {"id": part_id},
        ).one()
        common = dict(job_id=ctx.lease.job_id, part_job_id=part_id, task_id=ctx.lease.task_id, gate="asset",
                      judge=judge, round_key=round_key, judgement=judgement, error=error, usage=usage,
                      billed=billed)
        if locked.status != "ASSET_REVIEW" or locked.raw_mesh_path != round_key:
            record_judgement(conn, **common, outcome="stale")
            return
        situation = Situation(
            gate="asset", gate_mode=locked.gate_mode, auto_allowed=role.auto, threshold=role.auto_threshold,
            regenerates=judge_regenerates(conn, ctx.lease.job_id, part_id, "asset"),
            max_regenerates=ctx.settings.judge_max_regenerates, up_axis=locked.raw_up_axis,
        )
        verdict = rule(judgement, error, situation)
        if verdict.action != APPLY:
            record_judgement(conn, **common, outcome=verdict.action, waiting_reason=verdict.reason)
            return
        try:
            with conn.begin_nested():
                decision_id = gates.decide_asset(conn, part_id, asset_decision(judgement),
                                                 decided_by=f"judge:{judge.version}")
        except Refused as exc:
            record_judgement(conn, **common, outcome="waiting", waiting_reason=f"the gate refused: {exc}")
            return
        record_judgement(conn, **common, outcome="applied", gate_decision_id=decision_id)

    return Outcome(apply=apply)
