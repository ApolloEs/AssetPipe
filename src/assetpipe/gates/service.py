"""The gates, concept, plan and asset review, as one service for every decider.

The web app (a reviewer's form) and the judge (decision 0012) both call it, so a
judge's decision is checked, recorded and applied exactly like yours. Only
decided_by differs: "user", or "judge:<version>". A kit is always a person's
call: the mode at the concept gate, and its parts at the plan gate.

Every decision runs in the caller's transaction: lock the job (or part), check
it is still waiting for this decision, record the decision with what was shown,
update the job or part, and enqueue the next task. Locking first makes a double
click, a second tab or a judge racing a reviewer harmless: the second finds the
decision made and is refused.

The concept gate confirms the mode and the profile. The form pre-selects what
the submitter asked for, otherwise the classifier's suggestion, otherwise
nothing: a suggestion is shown, never silently applied.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import Connection, Row, text

from assetpipe import parts
from assetpipe.contract.profile import FRONTS, ProfileError, list_profiles, load_profile
from assetpipe.generation import TRELLIS_PIPELINE_TYPES
from assetpipe.kits.plan import MAX_PART_PROMPT, KitPlan, parse_plan
from assetpipe.parts import forget_assembly, latest_kit_parts, settle_job, start_assembly
from assetpipe.providers.base import Provider
from assetpipe.queue.tasks import NewTask, enqueue
from assetpipe.uploads import upload_candidate

USER = "user"
# edit is recorded as a regenerate whose subject says what to redraw, and so is
# the asset gate's back (to the concept gate): gate_decisions keeps its four values
CONCEPT_DECISIONS = ("accept", "regenerate", "edit", "kill")
ASSET_DECISIONS = ("accept", "regenerate", "back", "reject")
PLAN_DECISIONS = ("accept", "regenerate", "kill")
# A kit part's concept gate: reject drops the part alone, never the kit
PART_CONCEPT_DECISIONS = ("accept", "regenerate", "edit", "reject")
# The kit gate: ship, redo some parts (recorded as a regenerate), or stop the kit
KIT_DECISIONS = ("accept", "regenerate", "kill")
# Far from any seed of the job's own rounds (1000 apart per regenerate): decision 0016
PART_SEED_STRIDE = 1_000_000
MAX_PROMPT = 2000
MAX_INSTRUCTION = 500
PIPELINE_TYPES = TRELLIS_PIPELINE_TYPES  # what the asset gate offers a regenerate

# The six choices as they look in the asset gate's viewer. model-viewer shows
# glTF's +Y as screen-up and looks along -Z, so +X is to the right.
UP_CHOICES = (
    ("+Y", "Already upright"),
    ("-Y", "Upside down"),
    ("+Z", "Top faces you"),
    ("-Z", "Top faces away"),
    ("+X", "Top points right"),
    ("-X", "Top points left"),
)
UP_AXES = tuple(axis for axis, _ in UP_CHOICES)

# Which preview view shows the front (decision 0014), as the asset gate offers them
FRONT_CHOICES = (
    ("front", "Front view (as generated)"),
    ("right", "Right view"),
    ("back", "Back view"),
    ("left", "Left view"),
)
assert tuple(front for front, _ in FRONT_CHOICES) == FRONTS

# What the concept gate reads of a job, to show it and to record what was shown
# gate_profile: the profile a person or the judge chose at this gate's last
# regenerate or edit, which a new round's staging and the next pre-selection
# follow (decision 0014). Read with FROM jobs, unaliased.
GATE_PROFILE = """(SELECT d.subject ->> 'chosen_profile' FROM gate_decisions d
                   WHERE d.job_id = jobs.id AND d.gate = 'concept'
                   ORDER BY d.decided_at DESC LIMIT 1)"""
CONCEPT_COLUMNS = f"""
    id, prompt, status, provider, concept_paths, concept_views, declared_size_meters, created_at,
    requested_mode, suggested_mode, requested_profile, suggested_profile,
    suggestion_reason, classifier_status, classifier_version, gate_mode, source_image,
    {GATE_PROFILE} AS gate_profile
"""
# What a kit part's concept gate reads, with the kit's anchor and its provider
PART_CONCEPT_COLUMNS = """
    p.id, p.job_id, p.name, p.status, p.prompt, p.declared_size_meters, p.profile, p.seed,
    p.concept_paths, p.concept_views, p.kit_part, p.updated_at,
    j.provider, j.prompt AS kit_prompt, j.selected_concept_path AS anchor, j.batch_id
"""
UPLOAD_NO_REGENERATE = ("this job starts from your own image: a regenerate would draw new images from the "
                        "description instead. Edit it, or kill the job and submit another")


class Refused(Exception):
    """A decision that cannot be applied. The message is shown to the reviewer."""


class NotFound(Exception):
    """No such job or part."""


class PlanInvalid(Refused):
    """A kit plan with problems: the gate shows each one, and the table as typed."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__("; ".join(errors))
        self.errors = errors


@dataclass(frozen=True)
class ConceptDecision:
    decision: str  # one of CONCEPT_DECISIONS
    reason: str | None = None  # required except on accept and edit
    chosen: str = ""  # accept, edit: a candidate's index ("2") or one of its views ("2:top")
    mode: str | None = None  # accept
    profile: str | None = None  # accept
    prompt: str = ""  # regenerate, edit: the amended prompt; empty keeps it
    instruction: str = ""  # edit: what to change


@dataclass(frozen=True)
class PlanDecision:
    decision: str  # one of PLAN_DECISIONS
    reason: str | None = None  # required except on accept
    plan: Any = None  # accept: the table as edited


@dataclass(frozen=True)
class RedoPart:
    part_id: UUID
    prompt: str = ""  # empty keeps the part's prompt


@dataclass(frozen=True)
class KitDecision:
    decision: str  # one of KIT_DECISIONS
    reason: str | None = None  # required except on accept
    redo: tuple[RedoPart, ...] = ()  # regenerate: the parts to make again
    leave_out: bool = False  # accept: ship without the planned parts that have no asset (K5)


@dataclass(frozen=True)
class AssetDecision:
    decision: str  # one of ASSET_DECISIONS
    reason: str | None = None  # required except on accept
    up_axis: str | None = None  # accept: None keeps what the provider reported
    front: str | None = None  # accept: the view showing the front; None is "front" unless the profile requires one
    source: str | None = None  # regenerate: another image of the round; None keeps it
    pipeline_type: str | None = None  # regenerate: another resolution
    prompt: str = ""  # back: the amended prompt
    instruction: str = ""  # back: what to change in this mesh's image


def selection_of(job: Row, path: str) -> str:
    """The form's value ("2", "2:top") for an image of the round, given its stored path."""
    for index, candidate in enumerate(job.concept_paths or []):
        if candidate["path"] == path:
            return str(index)
        for view in (job.concept_views or {}).get(candidate["path"]) or []:
            if view["path"] == path:
                return f"{index}:{view['view']}"
    raise Refused("that image is not part of this round")


def images_of_round(job: Row) -> dict[str, str]:
    """Every image of the job's last concept round, by path: candidates and their views."""
    images = {}
    for i, candidate in enumerate(job.concept_paths or []):
        images[candidate["path"]] = f"candidate {i + 1}"
        for view in (job.concept_views or {}).get(candidate["path"]) or []:
            images[view["path"]] = f"candidate {i + 1}, {view['view']} view"
    return images


def preselected(requested: str | None, suggested: str | None) -> str | None:
    """What the submitter asked for wins, then the suggestion, then nothing."""
    if requested and requested != "unspecified":
        return requested
    return suggested


def wanted_profile(job: Row) -> str | None:
    """The profile asked for so far: one chosen at the gate's last regenerate,
    else the submitter's. The classifier's suggestion comes after both."""
    return job.gate_profile or job.requested_profile


def _clean_reason(decision: str, reason: str | None) -> str | None:
    reason = (reason or "").strip()
    if decision not in ("accept", "edit") and not reason:
        raise Refused(f"say why you chose {decision}")
    return reason or None  # an optional note on an accept


def front_required(profile: str | None, profiles_dir: Path) -> bool:
    """Whether a job's profile requires someone to say which side is the front (A3)."""
    if not profile:
        return False
    try:
        return load_profile(profile, profiles_dir).front_required
    except ProfileError:
        return False  # a profile since removed: the contract will refuse the job anyway


@dataclass(frozen=True)
class Gates:
    providers: Mapping[str, Provider]
    profiles_dir: Path

    def can_edit(self, provider_name: str) -> bool:
        """Edit and Other views need a provider that redraws from a reference image."""
        provider = self.providers.get(provider_name)
        return bool(provider and provider.capabilities().image_editing)

    def front_required(self, profile: str | None) -> bool:
        return front_required(profile, self.profiles_dir)

    # --- concept gate -------------------------------------------------------------

    def lock_concept_job(self, conn: Connection, job_id: UUID) -> Row:
        job = conn.execute(
            text(f"SELECT {CONCEPT_COLUMNS} FROM jobs WHERE id = :id FOR UPDATE"), {"id": job_id}
        ).one_or_none()
        if job is None:
            raise NotFound(f"no job {job_id}")
        if job.status != "CONCEPT_REVIEW":
            raise Refused("this job was already decided")
        return job

    def decide_concept(
        self, conn: Connection, job_id: UUID, d: ConceptDecision, *, decided_by: str = USER,
    ) -> tuple[str | None, UUID]:
        """Apply a concept decision. Returns (a note for the decider or None, the decision's id)."""
        if d.decision not in CONCEPT_DECISIONS:
            raise Refused("unknown decision")
        reason = _clean_reason(d.decision, d.reason)
        job = self.lock_concept_job(conn, job_id)
        note = None
        if d.decision == "accept":
            decision_id = self._accept_concept(conn, job_id, job, d, reason, decided_by)
        elif d.decision == "regenerate":
            decision_id, note = self._regenerate_concepts(conn, job_id, job, d, reason, decided_by)
        elif d.decision == "edit":
            decision_id = self._edit_concept(conn, job_id, job, d, reason, decided_by)
        else:
            decision_id = _record(
                conn, job_id=job_id, gate="concept", decision="kill", reason=reason, decided_by=decided_by,
                subject=_concept_subject(job, chosen=None),
            )
            conn.execute(text("UPDATE jobs SET status = 'KILLED' WHERE id = :id"), {"id": job_id})
            # A part exists only after Back to the concept gate: it stops too
            conn.execute(
                text("UPDATE part_jobs SET status = 'KILLED' WHERE job_id = :id "
                     "AND status IN ('GENERATING', 'ASSET_REVIEW')"),
                {"id": job_id},
            )
        return note, decision_id

    def request_views(self, conn: Connection, job_id: UUID, candidate_index: str) -> None:
        """Ask for other views (back, side, top) of one candidate: a views task draws them."""
        job = self.lock_concept_job(conn, job_id)
        if not self.can_edit(job.provider):
            raise Refused(f"the {job.provider} provider cannot draw other views")
        candidate = _candidate(job, candidate_index)
        if candidate in (job.concept_views or {}):
            raise Refused("other views of this candidate are already drawn or on their way")
        conn.execute(
            text(
                """
                UPDATE jobs SET concept_views =
                    jsonb_set(coalesce(concept_views, '{}'::jsonb), ARRAY[:path], '[]'::jsonb)
                WHERE id = :id
                """
            ),
            {"path": candidate, "id": job_id},
        )
        enqueue(conn, NewTask("views", job_id))

    def _accept_concept(
        self, conn: Connection, job_id: UUID, job: Row, d: ConceptDecision, reason: str | None, decided_by: str,
    ) -> UUID:
        chosen = _chosen_image(job, d.chosen)
        if d.mode not in ("single", "kit"):
            raise Refused("confirm the mode: single or kit")
        if d.mode == "kit" and decided_by != USER:
            raise Refused("a person confirms a kit")
        # A kit's parts each get a profile at the plan gate: here it is only their default
        if d.mode == "single" and not d.profile:
            raise Refused("confirm the profile")
        if d.profile:
            try:
                load_profile(d.profile, self.profiles_dir)
            except ProfileError:
                raise Refused(f"unknown profile {d.profile!r}") from None

        decision_id = _record(
            conn, job_id=job_id, gate="concept", decision="accept", reason=reason, decided_by=decided_by,
            confirmed_mode=d.mode, subject=_concept_subject(job, chosen=chosen, chosen_profile=d.profile),
        )
        if d.mode == "kit":
            self._start_planning(conn, job_id, chosen, d.profile)
            return decision_id
        conn.execute(
            text(
                """
                UPDATE jobs SET status = 'IN_PROGRESS', confirmed_mode = :mode,
                                profile = :profile, selected_concept_path = :chosen
                WHERE id = :id
                """
            ),
            {"mode": d.mode, "profile": d.profile, "chosen": chosen, "id": job_id},
        )
        # After Back to the concept gate the job already has its part: it is meshed
        # again from the new image, so a job keeps exactly one part
        part_id = conn.execute(
            text(
                """
                UPDATE part_jobs SET source_image_path = :chosen, status = 'GENERATING',
                       raw_mesh_path = NULL, raw_tri_count = NULL, raw_up_axis = NULL, raw_front = NULL,
                       mesh_generation = NULL, preview_paths = NULL
                WHERE job_id = :id AND status = 'GENERATING'
                RETURNING id
                """
            ),
            {"id": job_id, "chosen": chosen},
        ).scalar_one_or_none()
        if part_id is None:
            part_id = conn.execute(
                text(
                    """
                    INSERT INTO part_jobs (job_id, name, source_image_path)
                    VALUES (:id, 'whole', :chosen)
                    RETURNING id
                    """
                ),
                {"id": job_id, "chosen": chosen},
            ).scalar_one()
        enqueue(conn, NewTask("mesh", job_id, part_id))
        return decision_id

    def _regenerate_concepts(
        self, conn: Connection, job_id: UUID, job: Row, d: ConceptDecision, reason: str | None, decided_by: str,
    ) -> tuple[UUID, str | None]:
        """A new round from the prompt. The note says when only the seed changes."""
        if job.source_image is not None:
            raise Refused(UPLOAD_NO_REGENERATE)
        prompt = d.prompt.strip() or job.prompt
        if len(prompt) > MAX_PROMPT:
            raise Refused(f"the prompt must be at most {MAX_PROMPT} characters")
        decision_id = _record(
            conn, job_id=job_id, gate="concept", decision="regenerate", reason=reason, decided_by=decided_by,
            subject=_concept_subject(job, chosen=None, chosen_profile=self._round_profile(d.profile, job)),
        )
        new_round(conn, job_id, job.prompt, prompt)
        if prompt == job.prompt:
            return decision_id, (
                "regenerate: recorded. Only the seed changed: FLUX.2 [klein] varies little between seeds, "
                "so amend the prompt or Edit a candidate to change what is drawn")
        return decision_id, None

    def _round_profile(self, chosen: str | None, job: Row) -> str | None:
        """The profile picked on the form when asking for a new round, kept so
        the round is staged for it and the gate pre-selects it again. Empty
        keeps the last one chosen at the gate; an unknown one is refused."""
        chosen = (chosen or "").strip()
        if not chosen:
            return job.gate_profile
        try:
            load_profile(chosen, self.profiles_dir)
        except ProfileError as exc:
            raise Refused(str(exc)) from None
        return chosen

    def _edit_concept(
        self, conn: Connection, job_id: UUID, job: Row, d: ConceptDecision, reason: str | None, decided_by: str,
    ) -> UUID:
        """A new round redrawn from one candidate (or view), as the instruction says."""
        instruction = d.instruction.strip()
        if not instruction or len(instruction) > MAX_INSTRUCTION:
            raise Refused(f"say what to change, in at most {MAX_INSTRUCTION} characters")
        if not self.can_edit(job.provider):
            raise Refused(f"the {job.provider} provider cannot edit an image")
        source = _chosen_image(job, d.chosen)
        # The subject keeps what was shown; "edit" tells the concept stage what to redraw
        prompt = d.prompt.strip() or job.prompt  # the object's description, amended or not
        if len(prompt) > MAX_PROMPT:
            raise Refused(f"the prompt must be at most {MAX_PROMPT} characters")
        decision_id = _record(
            conn, job_id=job_id, gate="concept", decision="regenerate", decided_by=decided_by,
            reason=reason or f"edit: {instruction}",
            subject={**_concept_subject(job, chosen=None, chosen_profile=self._round_profile(d.profile, job)),
                     "edit": {"from": source, "instruction": instruction}},
        )
        new_round(conn, job_id, job.prompt, prompt, edit=True)
        return decision_id

    # --- plan gate ----------------------------------------------------------------

    def _start_planning(self, conn: Connection, job_id: UUID, anchor: str, profile: str | None) -> None:
        """The accepted image becomes the kit's style anchor, and the planner drafts its parts.

        A part left by Back to the concept gate was meshless and is replaced by
        the plan's parts, so it stops here.
        """
        conn.execute(
            text("UPDATE part_jobs SET status = 'REJECTED' WHERE job_id = :id AND status = 'GENERATING'"),
            {"id": job_id},
        )
        conn.execute(
            text(
                """
                UPDATE jobs SET status = 'PLANNING', confirmed_mode = 'kit',
                                profile = COALESCE(:profile, profile), selected_concept_path = :anchor
                WHERE id = :id
                """
            ),
            {"profile": profile, "anchor": anchor, "id": job_id},
        )
        enqueue(conn, NewTask("kit_plan", job_id))

    def _accept_plan(
        self, conn: Connection, job_id: UUID, job: Row, plan: KitPlan, reason: str | None, decided_by: str,
    ) -> UUID:
        """The plan as accepted is kept, and each of its parts starts: a part row, then its concepts.

        Ordinals continue after any earlier part (one left by Back to the
        concept gate). Each part's seed is far from the job's, so it never
        equals the anchor's: reusing it redraws the anchor (decision 0016).
        """
        manifest = plan.to_json()
        decision_id = _record(conn, job_id=job_id, gate="plan", decision="accept", reason=reason,
                              decided_by=decided_by, subject={"plan": manifest})
        conn.execute(text("UPDATE kit_manifests SET manifest = CAST(:m AS jsonb) WHERE job_id = :id"),
                     {"m": json.dumps(manifest), "id": job_id})
        first = conn.execute(text("SELECT coalesce(max(ordinal) + 1, 0) FROM part_jobs WHERE job_id = :id"),
                             {"id": job_id}).scalar_one()
        for i, part in enumerate(plan.parts):
            spec = part.to_json()
            kit_part = {key: spec[key] for key in ("key", "pivot", "box_m", "count", "placements")}
            part_id = conn.execute(
                text(
                    """
                    INSERT INTO part_jobs (job_id, name, ordinal, prompt, declared_size_meters, profile, seed, kit_part)
                    VALUES (:job_id, :name, :ordinal, :prompt, :size, :profile, :seed, CAST(:kit_part AS jsonb))
                    RETURNING id
                    """
                ),
                {"job_id": job_id, "name": part.name, "ordinal": first + i, "prompt": part.prompt,
                 "size": part.size_m, "profile": part.profile, "seed": part_seed(job.seed, i),
                 "kit_part": json.dumps(kit_part)},
            ).scalar_one()
            enqueue(conn, NewTask("concept", job_id, part_id))
        conn.execute(text("UPDATE jobs SET status = 'IN_PROGRESS' WHERE id = :id"), {"id": job_id})
        return decision_id

    def _lock_plan_job(self, conn: Connection, job_id: UUID) -> Row:
        job = conn.execute(
            text(
                """
                SELECT j.status, j.seed, m.manifest FROM jobs j LEFT JOIN kit_manifests m ON m.job_id = j.id
                WHERE j.id = :id FOR UPDATE OF j
                """
            ),
            {"id": job_id},
        ).one_or_none()
        if job is None:
            raise NotFound(f"no job {job_id}")
        if job.status != "PLAN_REVIEW":
            raise Refused("this plan was already decided")
        return job

    def _checked_plan(self, raw: Any) -> KitPlan:
        plan, errors = parse_plan(raw, [p.name for p in list_profiles(self.profiles_dir)])
        if plan is None:
            raise PlanInvalid(errors)
        return plan

    def save_plan(self, conn: Connection, job_id: UUID, raw: Any) -> None:
        """Keep an edited plan without deciding: only a valid one replaces the draft."""
        self._lock_plan_job(conn, job_id)
        conn.execute(
            text("UPDATE kit_manifests SET manifest = CAST(:manifest AS jsonb) WHERE job_id = :id"),
            {"manifest": json.dumps(self._checked_plan(raw).to_json()), "id": job_id},
        )

    def decide_plan(self, conn: Connection, job_id: UUID, d: PlanDecision, *, decided_by: str = USER) -> UUID:
        """Apply a plan decision. Returns the decision's id. A person decides here, always."""
        if d.decision not in PLAN_DECISIONS:
            raise Refused("unknown decision")
        reason = _clean_reason(d.decision, d.reason)
        job = self._lock_plan_job(conn, job_id)
        if d.decision == "accept":
            return self._accept_plan(conn, job_id, job, self._checked_plan(d.plan), reason, decided_by)
        # What was on the gate when it was sent back or stopped: a new draft replaces it
        decision_id = _record(conn, job_id=job_id, gate="plan", decision=d.decision, reason=reason,
                              decided_by=decided_by, subject={"plan": job.manifest})
        if d.decision == "regenerate":
            conn.execute(text("UPDATE jobs SET status = 'PLANNING' WHERE id = :id"), {"id": job_id})
            enqueue(conn, NewTask("kit_plan", job_id))
        else:
            conn.execute(text("UPDATE jobs SET status = 'KILLED' WHERE id = :id"), {"id": job_id})
        return decision_id

    # --- a kit part's concept gate -------------------------------------------------

    def lock_concept_part(self, conn: Connection, part_id: UUID) -> Row:
        part = conn.execute(
            text(f"SELECT {PART_CONCEPT_COLUMNS} FROM part_jobs p JOIN jobs j ON j.id = p.job_id "
                 "WHERE p.id = :id FOR UPDATE OF p"),
            {"id": part_id},
        ).one_or_none()
        if part is None or part.kit_part is None:
            raise NotFound(f"no kit part {part_id}")
        if part.status != "CONCEPT_REVIEW":
            raise Refused("this part was already decided")
        return part

    def decide_part_concept(
        self, conn: Connection, part_id: UUID, d: ConceptDecision, *, decided_by: str = USER,
    ) -> UUID:
        """Accept one of a kit part's images (it is meshed next), draw again, edit one, or drop the part.

        The kit's mode and the part's profile were settled at the concept and
        plan gates, so nothing is confirmed here. Dropping a part stops it
        alone: the kit goes on, and the kit gate shows what is missing.
        """
        if d.decision not in PART_CONCEPT_DECISIONS:
            raise Refused("unknown decision")
        reason = _clean_reason(d.decision, d.reason)
        part = self.lock_concept_part(conn, part_id)
        record = dict(job_id=part.job_id, part_job_id=part_id, gate="concept", decided_by=decided_by)
        if d.decision == "accept":
            chosen = _chosen_image(part, d.chosen)
            decision_id = _record(conn, **record, decision="accept", reason=reason,
                                  subject=_part_concept_subject(part, chosen))
            conn.execute(
                text("UPDATE part_jobs SET source_image_path = :chosen, status = 'GENERATING' WHERE id = :id"),
                {"chosen": chosen, "id": part_id},
            )
            enqueue(conn, NewTask("mesh", part.job_id, part_id))
        elif d.decision == "reject":
            decision_id = _record(conn, **record, decision="reject", reason=reason,
                                  subject=_part_concept_subject(part, None))
            conn.execute(text("UPDATE part_jobs SET status = 'REJECTED' WHERE id = :id"), {"id": part_id})
            settle_job(conn, part.job_id)
        else:
            prompt = d.prompt.strip() or part.prompt
            if len(prompt) > MAX_PART_PROMPT:
                raise Refused(f"the prompt must be at most {MAX_PART_PROMPT} characters")
            subject = _part_concept_subject(part, None)
            if d.decision == "edit":
                instruction = d.instruction.strip()
                if not instruction or len(instruction) > MAX_INSTRUCTION:
                    raise Refused(f"say what to change, in at most {MAX_INSTRUCTION} characters")
                if not self.can_edit(part.provider):
                    raise Refused(f"the {part.provider} provider cannot edit an image")
                subject["edit"] = {"from": _chosen_image(part, d.chosen), "instruction": instruction}
                reason = reason or f"edit: {instruction}"
            decision_id = _record(conn, **record, decision="regenerate", reason=reason, subject=subject)
            part_new_round(conn, part.job_id, part_id, prompt)
        return decision_id

    def request_part_views(self, conn: Connection, part_id: UUID, candidate_index: str) -> None:
        """Other views (back, side, top) of one of a kit part's candidates."""
        part = self.lock_concept_part(conn, part_id)
        if not self.can_edit(part.provider):
            raise Refused(f"the {part.provider} provider cannot draw other views")
        candidate = _candidate(part, candidate_index)
        if candidate in (part.concept_views or {}):
            raise Refused("other views of this candidate are already drawn or on their way")
        conn.execute(
            text("UPDATE part_jobs SET concept_views = jsonb_set(coalesce(concept_views, '{}'::jsonb), "
                 "ARRAY[:path], '[]'::jsonb) WHERE id = :id"),
            {"path": candidate, "id": part_id},
        )
        enqueue(conn, NewTask("views", part.job_id, part_id))

    # --- kit gate -----------------------------------------------------------------

    def _lock_kit_job(self, conn: Connection, job_id: UUID) -> Row:
        # Lock order everywhere: parts, then the job
        conn.execute(text("SELECT id FROM part_jobs WHERE job_id = :id ORDER BY id FOR UPDATE"), {"id": job_id})
        job = conn.execute(
            text(
                """
                SELECT j.status, j.seed, m.manifest, m.assembled_glb_path, m.layout, m.checks, m.contract_version
                FROM jobs j JOIN kit_manifests m ON m.job_id = j.id WHERE j.id = :id FOR UPDATE OF j
                """
            ),
            {"id": job_id},
        ).one_or_none()
        if job is None:
            raise NotFound(f"no kit {job_id}")
        if job.status != "KIT_REVIEW":
            raise Refused("this kit was already decided")
        return job

    def decide_kit(self, conn: Connection, job_id: UUID, d: KitDecision, *, decided_by: str = USER) -> UUID:
        """Ship the kit, redo some of its parts, or stop it. A person decides here, always.

        Shipping needs the parts seen together (kit.glb), and every planned
        part shipped (K5), unless the decider leaves the missing ones out:
        that is recorded with the decision. A redo adds a new row for each
        part and marks a cataloged one rejected, so nothing is deleted and
        the kit returns here once the new parts have stopped.
        """
        if d.decision not in KIT_DECISIONS:
            raise Refused("unknown decision")
        reason = _clean_reason(d.decision, d.reason)
        job = self._lock_kit_job(conn, job_id)
        latest = latest_kit_parts(conn, job_id)
        subject: dict[str, Any] = {"kit": {
            "glb": job.assembled_glb_path, "layout": job.layout, "checks": job.checks,
            "contract_version": job.contract_version,
            "parts": [{"part_id": str(p.id), "key": p.key, "name": p.name, "status": p.status} for p in latest],
        }}
        record = dict(job_id=job_id, gate="kit", decided_by=decided_by, reason=reason)

        if d.decision == "accept":
            if job.assembled_glb_path is None:
                raise Refused("the kit is still being put together: accept once kit.glb is shown")
            shipped = {p.key for p in latest if p.status == "CATALOGED"}
            missing = [part for part in job.manifest["parts"] if part["key"] not in shipped]
            if missing and not d.leave_out:
                names = ", ".join(part["name"] for part in missing)
                raise Refused(f"not shipped: {names}. Redo them, or tick “ship without them”")
            subject["left_out"] = [part["key"] for part in missing]
            decision_id = _record(conn, **record, decision="accept", subject=subject)
            conn.execute(text("UPDATE jobs SET status = 'DONE' WHERE id = :id"), {"id": job_id})
        elif d.decision == "regenerate":
            subject["redo"] = self._redo_parts(conn, job_id, job.seed, latest, d.redo)
            decision_id = _record(conn, **record, decision="regenerate", subject=subject)
            conn.execute(text("UPDATE jobs SET status = 'IN_PROGRESS' WHERE id = :id"), {"id": job_id})
            forget_assembly(conn, job_id)
        else:
            decision_id = _record(conn, **record, decision="kill", subject=subject)
            conn.execute(text("UPDATE jobs SET status = 'KILLED' WHERE id = :id"), {"id": job_id})
            conn.execute(
                text("UPDATE tasks SET status = 'cancelled', finished_at = clock_timestamp(), lease_owner = NULL, "
                     "lease_expires_at = NULL, last_error = 'the kit was stopped at the kit gate' "
                     "WHERE job_id = :id AND status IN ('queued', 'leased')"),
                {"id": job_id},
            )
        return decision_id

    def _redo_parts(
        self, conn: Connection, job_id: UUID, job_seed: int, latest: list[Row], redo: tuple[RedoPart, ...],
    ) -> list[dict[str, Any]]:
        """A new row for each part to redo, drawn again from its own concept gate."""
        if not redo:
            raise Refused("tick the parts to redo")
        by_id = {p.id: p for p in latest}
        if len({r.part_id for r in redo}) != len(redo) or any(r.part_id not in by_id for r in redo):
            raise Refused("choose parts of this kit to redo")
        ordinal = conn.execute(text("SELECT max(ordinal) + 1 FROM part_jobs WHERE job_id = :id"),
                               {"id": job_id}).scalar_one()
        done = []
        for i, r in enumerate(redo):
            old = by_id[r.part_id]
            prompt = r.prompt.strip() or old.prompt
            if len(prompt) > MAX_PART_PROMPT:
                raise Refused(f"a part's prompt must be at most {MAX_PART_PROMPT} characters")
            # The asset stays in storage and on the job's page, no longer the kit's
            conn.execute(text("UPDATE part_jobs SET status = 'REJECTED' WHERE id = :id AND status = 'CATALOGED'"),
                         {"id": old.id})
            new_id = conn.execute(
                text(
                    """
                    INSERT INTO part_jobs (job_id, name, ordinal, prompt, declared_size_meters, profile, seed, kit_part)
                    SELECT job_id, name, :ordinal, :prompt, declared_size_meters, profile, :seed, kit_part
                    FROM part_jobs WHERE id = :old
                    RETURNING id
                    """
                ),
                # Past every index the plan used: never the seed of another part, nor the anchor's
                {"ordinal": ordinal + i, "prompt": prompt, "seed": part_seed(job_seed, ordinal + i), "old": old.id},
            ).scalar_one()
            enqueue(conn, NewTask("concept", job_id, new_id))
            done.append({"part_id": str(old.id), "key": old.key, "name": old.name, "was": old.status,
                         "prompt": prompt, "new_part_id": str(new_id)})
        return done

    def assemble_again(self, conn: Connection, job_id: UUID) -> None:
        """After the assembly failed for good: one more try, from the parts as they are."""
        job = self._lock_kit_job(conn, job_id)
        if job.assembled_glb_path is not None:
            raise Refused("the kit is already put together")
        running = conn.execute(
            text("SELECT EXISTS (SELECT 1 FROM tasks WHERE job_id = :id AND stage = 'kit_assemble' "
                 "AND status IN ('queued', 'leased'))"),
            {"id": job_id},
        ).scalar_one()
        if running:
            raise Refused("the kit is being put together now")
        start_assembly(conn, job_id)

    # --- asset gate ---------------------------------------------------------------

    def decide_asset(
        self, conn: Connection, part_id: UUID, d: AssetDecision, *, decided_by: str = USER,
    ) -> UUID:
        """Apply an asset decision. Returns the decision's id."""
        if d.decision not in ASSET_DECISIONS:
            raise Refused("unknown decision")
        reason = _clean_reason(d.decision, d.reason)
        # Lock order everywhere: part, then job. Opposite orders can deadlock.
        part = conn.execute(
            text(
                f"""
                SELECT p.job_id, p.status, p.raw_mesh_path, p.raw_tri_count, p.raw_up_axis, p.mesh_generation,
                       p.source_image_path, p.kit_part, j.provider, {parts.FACTS}, {parts.ROUND}
                FROM part_jobs p JOIN jobs j ON j.id = p.job_id WHERE p.id = :id FOR UPDATE OF p
                """
            ),
            {"id": part_id},
        ).one_or_none()
        if part is None:
            raise NotFound(f"no part {part_id}")
        if part.status != "ASSET_REVIEW":
            raise Refused("this asset was already decided")

        subject: dict[str, Any] = {
            "raw_mesh": part.raw_mesh_path,
            "raw_tri_count": part.raw_tri_count,
            "provider_up_axis": part.raw_up_axis,  # None: the provider did not know
            "source": part.source_image_path,  # the image this mesh was made from
        }
        if part.mesh_generation is not None:
            # What this mesh was made with: the part's own record is cleared by
            # a regenerate, this one is kept. Meshes from before migration 0011 have none.
            subject["mesh_generation"] = part.mesh_generation
        up_axis = front = None
        if d.decision == "accept":
            up_axis = _chosen_up_axis(d.up_axis, part.raw_up_axis)
            subject["up_axis"] = up_axis  # what normalize will rotate from
            front = _chosen_front(d.front, self.front_required(part.profile))
            subject["front"] = front  # the side normalize turns to face +Z
        elif d.decision == "regenerate":
            # From another image of the round, and/or at another resolution
            source = d.source or part.source_image_path
            if source != part.source_image_path and source not in images_of_round(part):
                raise Refused("choose an image of this job's last concept round")
            if d.pipeline_type is not None and d.pipeline_type not in PIPELINE_TYPES:
                raise Refused("unknown resolution")
            subject.update(regenerate_from=source, pipeline_type=d.pipeline_type)
        elif d.decision == "back":
            subject.update(self._back_to_concept_subject(d, part))

        decision_id = _record(
            conn, job_id=part.job_id, part_job_id=part_id, gate="asset", decided_by=decided_by,
            decision="regenerate" if d.decision == "back" else d.decision, reason=reason, subject=subject,
        )
        if d.decision == "accept":
            conn.execute(
                text("UPDATE part_jobs SET status = 'PROCESSING', raw_up_axis = :up, raw_front = :front "
                     "WHERE id = :id"),
                {"up": up_axis, "front": front, "id": part_id},
            )
            enqueue(conn, NewTask("normalize", part.job_id, part_id))
        elif d.decision == "regenerate":
            conn.execute(
                text(
                    """
                    UPDATE part_jobs SET status = 'GENERATING', source_image_path = :source,
                           raw_mesh_path = NULL, raw_tri_count = NULL, raw_up_axis = NULL, raw_front = NULL,
                           mesh_generation = NULL, preview_paths = NULL
                    WHERE id = :id
                    """
                ),
                {"id": part_id, "source": subject["regenerate_from"]},
            )
            enqueue(conn, NewTask("mesh", part.job_id, part_id))
        elif d.decision == "back":
            # The part waits, meshless, for the next concept accept, which meshes it again
            conn.execute(
                text(
                    """
                    UPDATE part_jobs SET status = 'GENERATING',
                           raw_mesh_path = NULL, raw_tri_count = NULL, raw_up_axis = NULL, raw_front = NULL,
                           mesh_generation = NULL, preview_paths = NULL
                    WHERE id = :id
                    """
                ),
                {"id": part_id},
            )
            if part.kit_part is not None:
                # A kit part has its own concept round, drawn in the kit's style again
                if len(subject["prompt"]) > MAX_PART_PROMPT:
                    raise Refused(f"a part's prompt must be at most {MAX_PART_PROMPT} characters")
                part_new_round(conn, part.job_id, part_id, subject["prompt"])
            else:
                new_round(conn, part.job_id, part.prompt, subject["prompt"], edit="edit" in subject)
        else:
            conn.execute(text("UPDATE part_jobs SET status = 'REJECTED' WHERE id = :id"), {"id": part_id})
            # Stopped by a person: a single is KILLED now, a kit goes on with its other parts
            settle_job(conn, part.job_id)
        return decision_id

    def _back_to_concept_subject(self, d: AssetDecision, part: Row) -> dict[str, Any]:
        """Back to the concept gate: a new round, redrawn from this mesh's image when an
        instruction says what to change, otherwise drawn afresh from the (amended) prompt."""
        instruction = d.instruction.strip()
        prompt = d.prompt.strip() or part.prompt
        if len(instruction) > MAX_INSTRUCTION or len(prompt) > MAX_PROMPT:
            raise Refused("the instruction or the prompt is too long")
        if instruction and not self.can_edit(part.provider):
            raise Refused(f"the {part.provider} provider cannot edit an image")
        subject: dict[str, Any] = {"back_to_concept": True, "prompt": prompt}
        if instruction:
            subject["edit"] = {"from": part.source_image_path, "instruction": instruction}
        return subject


# --- shared -----------------------------------------------------------------------


def _record(
    conn: Connection,
    *,
    job_id: UUID,
    gate: str,
    decision: str,
    reason: str | None,
    subject: dict[str, Any],
    decided_by: str,
    part_job_id: UUID | None = None,
    confirmed_mode: str | None = None,
) -> UUID:
    return conn.execute(
        text(
            """
            INSERT INTO gate_decisions (job_id, part_job_id, gate, decision, reason,
                                        confirmed_mode, decided_by, subject)
            VALUES (:job_id, :part_job_id, :gate, :decision, :reason,
                    :mode, :decided_by, CAST(:subject AS jsonb))
            RETURNING id
            """
        ),
        {
            "job_id": job_id,
            "part_job_id": part_job_id,
            "gate": gate,
            "decision": decision,
            "reason": reason,
            "mode": confirmed_mode,
            "decided_by": decided_by,
            "subject": json.dumps(subject),
        },
    ).scalar_one()


def _candidate(job: Row, value: str) -> str:
    """A candidate's path from its index in the form."""
    candidates = job.concept_paths or []
    try:
        index = int(value)
    except ValueError:
        raise Refused("choose one of the candidate images") from None
    # Explicit bounds: candidates[-1] is valid Python and would pick the last one.
    if not 0 <= index < len(candidates):
        raise Refused("choose one of the candidate images")
    return candidates[index]["path"]


def _chosen_image(job: Row, value: str) -> str:
    """A candidate ("2"), or one of its other views ("2:top"): any image of the round."""
    index, _, view = value.partition(":")
    chosen = _candidate(job, index)
    if view:
        views = {v["view"]: v["path"] for v in (job.concept_views or {}).get(chosen) or []}
        if view not in views:
            raise Refused("choose one of the candidate images or their views")
        chosen = views[view]
    return chosen


def _concept_subject(job: Row, *, chosen: str | None, chosen_profile: str | None = None) -> dict[str, Any]:
    """What the reviewer was shown, and chose. The suggestion is recorded as it
    stood at the decision: a regenerate may replace it later."""
    suggestion = None
    if job.classifier_status == "ok":
        suggestion = {
            "mode": job.suggested_mode,
            "profile": job.suggested_profile,
            "reason": job.suggestion_reason,
            "version": job.classifier_version,
        }
    return {
        "prompt": job.prompt,
        "candidates": job.concept_paths or [],
        "views": job.concept_views or {},
        "chosen": chosen,
        "requested_mode": job.requested_mode,
        "requested_profile": job.requested_profile,
        "suggestion": suggestion,
        "chosen_profile": chosen_profile,
    }


def new_round(conn: Connection, job_id: UUID, old_prompt: str, prompt: str, *, edit: bool = False) -> None:
    """Back to QUEUED with a concept task, before which the stage stores nothing.

    Back to QUEUED before enqueueing: the concept stage only stores candidates
    for a QUEUED job, so otherwise the new round would be dropped.

    A job from your own image that is sent back without an edit has nothing
    to draw: it returns to the concept gate at once, its image the one
    candidate again, rather than drawing from the description (decision 0015).
    """
    job = conn.execute(
        text("SELECT seed, source_image, gate_mode, classifier_status FROM jobs WHERE id = :id"), {"id": job_id}
    ).one()
    if job.source_image is not None and not edit:
        conn.execute(
            text(
                "UPDATE jobs SET status = 'CONCEPT_REVIEW', prompt = :prompt, "
                "concept_paths = CAST(:candidates AS jsonb), concept_views = NULL WHERE id = :id"
            ),
            {"prompt": prompt, "id": job_id,
             "candidates": json.dumps([upload_candidate(job.source_image, job.seed)])},
        )
        # The judge looks again, as after a drawn round; with a new prompt the
        # classify task below enqueues it once the new suggestion is in
        if job.gate_mode != "manual" and job.classifier_status != "not_run" and prompt == old_prompt:
            enqueue(conn, NewTask("judge", job_id))
    else:
        conn.execute(
            text(
                "UPDATE jobs SET status = 'QUEUED', prompt = :prompt, concept_paths = NULL, concept_views = NULL "
                "WHERE id = :id"
            ),
            {"prompt": prompt, "id": job_id},
        )
        enqueue(conn, NewTask("concept", job_id))

    # A suggestion describes the prompt it was made for. A new prompt is
    # classified again; the old suggestion stays in this decision's subject.
    if prompt != old_prompt:
        conn.execute(
            text(
                """
                UPDATE jobs SET classifier_status = 'not_run', classifier_version = NULL,
                       suggested_mode = NULL, suggested_profile = NULL, suggestion_reason = NULL
                WHERE id = :id
                """
            ),
            {"id": job_id},
        )
        enqueue(conn, NewTask("classify", job_id))


def part_seed(job_seed: int, index: int) -> int:
    """A kit part's base seed: never the anchor's, which is a seed of the job's own rounds
    (job seed + 1000 per regenerate + its place in the round)."""
    return job_seed + PART_SEED_STRIDE * (index + 1)


def part_new_round(conn: Connection, job_id: UUID, part_id: UUID, prompt: str) -> None:
    """A kit part back to drawing: its round cleared, its prompt kept or amended, a concept task.

    What to redraw, if anything, the concept stage reads from the decision
    that started the round (its subject's edit).
    """
    conn.execute(
        text(
            """
            UPDATE part_jobs SET status = 'GENERATING', prompt = :prompt,
                   concept_paths = NULL, concept_views = NULL, source_image_path = NULL
            WHERE id = :id
            """
        ),
        {"prompt": prompt, "id": part_id},
    )
    enqueue(conn, NewTask("concept", job_id, part_id))


def _part_concept_subject(part: Row, chosen: str | None) -> dict[str, Any]:
    """What a kit part's concept gate showed: its prompt, its round, the kit's anchor."""
    return {
        "prompt": part.prompt,
        "candidates": part.concept_paths or [],
        "views": part.concept_views or {},
        "chosen": chosen,
        "part": part.name,
        "anchor": part.anchor,
    }


def _chosen_front(chosen: str | None, required: bool) -> str:
    """The decider's choice; without one, the front as generated, unless the
    profile requires someone to say (a vehicle, a character: A3)."""
    if chosen is None:
        if required:
            raise Refused("choose which view shows the front")
        return "front"
    if chosen not in FRONTS:
        raise Refused("unknown front")
    return chosen


def _chosen_up_axis(chosen: str | None, known: str | None) -> str:
    """The decider's choice wins; otherwise what the provider reported.

    With neither, accepting is refused: normalize must never guess which way is up.
    """
    chosen = chosen or known
    if chosen is None:
        raise Refused("choose which way is up in this mesh")
    if chosen not in UP_AXES:
        raise Refused("unknown up direction")
    return chosen
