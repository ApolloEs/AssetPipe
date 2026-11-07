"""What happens to a judgement: one pure rule, then the gates service applies it.

The gate modes (jobs.gate_mode, decision 0012):
- manual: no judge runs.
- suggest: the judgement is shown on the gate, pre-selected; a person decides.
  If nobody has when the rented GPU is about to go idle, the gpu-manager
  applies a confident, unflagged suggestion (timeout_applied), so the rental
  keeps working instead of being released. A doubtful one still waits.
- auto: the judge decides, through the gates service exactly as a person
  would, when all of these hold; otherwise the judgement waits for a person,
  with the reason shown on the gate:
    the call succeeded, the role allows auto (models.yaml), the confidence is
    at least the role's auto_threshold, nothing is flagged, and a regenerate
    stays within JUDGE_MAX_REGENERATES for this gate; at the concept gate the
    mode and profile are known (requested or suggested) and the mode is
    single; at the asset gate the up direction is known, and so is the front
    when the profile requires one (decision 0014).

The judge never kills a job or rejects an asset: it cannot answer either.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import Connection, Row, text

from assetpipe.gates.service import (
    AssetDecision,
    ConceptDecision,
    preselected,
    selection_of,
    wanted_profile,
)
from assetpipe.judge.core import Judgement

SUGGESTED, WAITING, APPLY = "suggested", "waiting", "apply"


@dataclass(frozen=True)
class Situation:
    """Everything the rule needs, read inside the deciding transaction."""
    gate_mode: str
    auto_allowed: bool  # the role's auto flag in models.yaml
    threshold: float
    regenerates: int  # the judge's own regenerates at this gate so far
    max_regenerates: int
    # concept gate: the mode and profile a decision would confirm; asset gate: None
    mode: str | None = None
    profile: str | None = None
    up_axis: str | None = None  # asset gate: the provider's report
    gate: str = "concept"
    front_required: bool = False  # asset gate: the job's profile requires a front (A3)


@dataclass(frozen=True)
class Verdict:
    action: str  # SUGGESTED, WAITING or APPLY
    reason: str | None = None  # why it waits


def rule(judgement: Judgement | None, error: str | None, s: Situation) -> Verdict:
    if judgement is None:
        return Verdict(WAITING, f"the judge failed: {error}")
    if s.gate_mode == "suggest":
        return Verdict(SUGGESTED)
    if s.gate_mode != "auto":
        return Verdict(WAITING, f"gate mode {s.gate_mode}: a person decides")
    if not s.auto_allowed:
        return Verdict(WAITING, "auto is not switched on for this judge (models.yaml)")
    if judgement.flags:
        return Verdict(WAITING, f"flagged: {', '.join(judgement.flags)}")
    if judgement.confidence < s.threshold:
        return Verdict(WAITING, f"confidence {judgement.confidence:.2f} is below {s.threshold:g}")
    if judgement.decision in ("regenerate", "edit") and s.regenerates >= s.max_regenerates:
        return Verdict(WAITING, f"the judge already regenerated {s.regenerates} time(s) here "
                                f"(JUDGE_MAX_REGENERATES = {s.max_regenerates})")
    if s.gate == "concept" and judgement.decision == "accept":
        if s.mode != "single":
            return Verdict(WAITING, "the mode is not known to be single: a person confirms it")
        if not s.profile:
            return Verdict(WAITING, "the profile is not known: a person confirms it")
    if s.gate == "asset" and judgement.decision == "accept" and not s.up_axis:
        return Verdict(WAITING, "the generator did not report which way is up")
    if s.gate == "asset" and judgement.decision == "accept" and s.front_required and not judgement.front:
        return Verdict(WAITING, "the judge could not tell which side is the front")
    return Verdict(APPLY)


def concept_situation(job: Row, **values) -> Situation:
    return Situation(
        mode=preselected(job.requested_mode, job.suggested_mode),
        profile=preselected(wanted_profile(job), job.suggested_profile),
        gate="concept", **values,
    )


def concept_decision(judgement: Judgement, job: Row) -> ConceptDecision:
    """The gate decision a concept judgement makes, as a reviewer's form would send it."""
    if judgement.decision == "regenerate":
        return ConceptDecision(decision="regenerate", reason=judgement.reason)
    chosen = selection_of(job, judgement.chosen or "")
    if judgement.decision == "edit":
        return ConceptDecision(decision="edit", reason=judgement.reason, chosen=chosen,
                               instruction=judgement.instruction or "")
    return ConceptDecision(
        decision="accept", reason=judgement.reason, chosen=chosen,
        mode=preselected(job.requested_mode, job.suggested_mode),
        profile=preselected(wanted_profile(job), job.suggested_profile),
    )


def asset_decision(judgement: Judgement) -> AssetDecision:
    """Accept with the provider's up direction and the judge's front, or regenerate
    from the same image (the next seed)."""
    if judgement.decision == "accept":
        return AssetDecision(decision="accept", reason=judgement.reason, front=judgement.front)
    return AssetDecision(decision=judgement.decision, reason=judgement.reason)


def judge_regenerates(conn: Connection, job_id, part_job_id, gate: str) -> int:
    """The judge's own regenerates (edits and backs included) at this gate so far."""
    owner = "part_job_id = :part" if gate == "asset" else "job_id = :job"
    return conn.execute(
        text(f"""
            SELECT count(*) FROM gate_decisions
            WHERE {owner} AND gate = :gate AND decision = 'regenerate' AND decided_by LIKE 'judge:%'
        """),
        {"part": part_job_id, "job": job_id, "gate": gate},
    ).scalar_one()
