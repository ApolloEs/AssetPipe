"""The gates in the browser: concept review, the kit plan, a kit part's image, asset review and the whole kit.

Only the forms live here. What a decision checks, records and applies is the
gates service (assetpipe.gates.service), which the judge calls too, so a
reviewer's decision and a judge's go through exactly the same code. Each POST
reads its form into a decision, runs it in one transaction, and flashes what
happened.

decided_by is "user": one person uses the system and there are no accounts.

The review queue (decision 0013): ?batch=<id> shows only that batch's jobs,
?focus=1 shows one at a time, oldest first, and ?at=<id> picks which. After a
decision the page returns to the item that came next when it was shown: the
decided one has left the gate, so the queue moves on with no cursor stored.
static/review.js adds the keyboard.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from flask import Blueprint, abort, flash, redirect, render_template, request, url_for
from sqlalchemy import Connection, Row, text
from werkzeug.wrappers import Response

from assetpipe import uploads
from assetpipe.batches import get_batch
from assetpipe.contract.profile import list_profiles
from assetpipe.gates.service import (
    CONCEPT_COLUMNS,
    FRONT_CHOICES,
    PART_CONCEPT_COLUMNS,
    PIPELINE_TYPES,
    UP_CHOICES,
    AssetDecision,
    ConceptDecision,
    Gates,
    KitDecision,
    NotFound,
    PlanDecision,
    PlanInvalid,
    RedoPart,
    Refused,
    images_of_round,
    preselected,
)
from assetpipe.judge.stage import concept_round_key
from assetpipe.kits.plan import (
    FLOOR_PIVOT,
    MAX_PARTS,
    PIVOT_VALUES,
    parse_plan,
    placements_to_text,
    plan_from_form,
    plan_warnings,
)
from assetpipe.costs.report import job_costs
from assetpipe.parts import FACTS as PART_FACTS
from assetpipe.parts import LATEST_KIT_PARTS
from assetpipe.parts import ROUND as PART_ROUND
from assetpipe.web import services

bp = Blueprint("gates", __name__, url_prefix="/gates")


def gates() -> Gates:
    svc = services()
    return Gates(svc.providers, svc.settings.profiles_dir)


def can_edit(provider_name: str) -> bool:
    return gates().can_edit(provider_name)


# --- the review queue -------------------------------------------------------------


@dataclass(frozen=True)
class Queue:
    """Which of a gate's waiting items the page shows, and the links around them."""

    batch: Row | None  # the batch filter, if any
    focus: bool  # one at a time
    total: int  # waiting, within the filter
    position: int | None = None  # 1-based, when focused
    current: UUID | None = None
    previous: UUID | None = None
    next: UUID | None = None


def place(ids: Sequence[UUID], at: UUID | None) -> int:
    """The index to show: `at` while it still waits, else the oldest (0)."""
    return ids.index(at) if at in ids else 0


def focus_on(ids: Sequence[UUID], at: UUID | None) -> tuple[int, UUID, UUID]:
    """(index shown, previous, next) in a queue that wraps around. ids must not be empty."""
    i = place(ids, at)
    return i, ids[i - 1], ids[(i + 1) % len(ids)]


def _uuid_arg(name: str) -> UUID | None:
    try:
        return UUID(request.args.get(name, ""))
    except ValueError:
        return None


def _queue(conn: Connection, items: list[Any]) -> tuple[Queue, list[Any]]:
    """The queue from the request's arguments, and the items to show."""
    batch_id = _uuid_arg("batch")
    batch = get_batch(conn, batch_id) if batch_id else None
    focus = request.args.get("focus") == "1"
    if not focus or not items:
        return Queue(batch, focus, len(items)), items
    ids = [item.id for item in items]
    i, previous, following = focus_on(ids, _uuid_arg("at"))
    return Queue(batch, True, len(items), i + 1, ids[i], previous, following), [items[i]]


def queue_url(endpoint: str, queue: Queue, at: UUID | None = None) -> str:
    """The gate's URL with the queue's filter and focus kept."""
    args: dict[str, Any] = {}
    if queue.batch is not None:
        args["batch"] = queue.batch.id
    if queue.focus:
        args["focus"] = 1
        if at is not None:
            args["at"] = at
    return url_for(endpoint, **args)


def _back(endpoint: str, field: str = "next") -> Response:
    """After a POST: to the queue page the form named (`next`: the item after this one,
    `here`: this one, for what keeps it at the gate), or the gate's plain page."""
    back = request.form.get(field) or ""
    if not back.startswith(url_for(endpoint)) or back.startswith("//"):
        back = url_for(endpoint)
    return redirect(back, 303)


# --- concept gate -----------------------------------------------------------------


def _last_decision(conn: Connection, job_id: UUID) -> Row | None:
    """What started this round: shown on the gate, so a regenerate's note is not lost."""
    return conn.execute(
        text(
            """
            SELECT gate, decision, reason, subject, decided_at FROM gate_decisions
            WHERE job_id = :id ORDER BY decided_at DESC LIMIT 1
            """
        ),
        {"id": job_id},
    ).one_or_none()


VERDICT_COLUMNS = """
    version, status, error, decision, chosen, instruction, front, scores, confidence, flags, reason,
    outcome, waiting_reason, created_at
"""


def _verdict(conn: Connection, *, job_id: UUID | None = None, part_id: UUID | None = None,
             round_key: str | None) -> Row | None:
    """The judge's latest judgement of what the gate shows now, if any."""
    if round_key is None:
        return None
    owner = "part_job_id = :part AND gate = 'asset'" if part_id else "job_id = :job AND gate = 'concept'"
    return conn.execute(
        text(f"SELECT {VERDICT_COLUMNS} FROM judgements WHERE {owner} AND round_key = :key "
             "ORDER BY created_at DESC LIMIT 1"),
        {"job": job_id, "part": part_id, "key": round_key},
    ).one_or_none()


def _views_pending(conn: Connection, job_id: UUID) -> bool:
    return conn.execute(
        text("SELECT EXISTS (SELECT 1 FROM tasks WHERE job_id = :id AND stage = 'views' "
             "AND status IN ('queued', 'leased'))"),
        {"id": job_id},
    ).scalar_one()


@bp.get("/concept")
def concept_gate() -> str:
    svc = services()
    with svc.engine.connect() as conn:
        jobs = conn.execute(
            text(
                f"""
                SELECT {CONCEPT_COLUMNS} FROM jobs WHERE status = 'CONCEPT_REVIEW'
                  AND (CAST(:batch AS uuid) IS NULL OR batch_id = :batch)
                -- a batch's jobs share one created_at (one transaction): its line order next
                ORDER BY created_at,
                         CASE WHEN batch_id IS NOT NULL THEN CAST(split_part(idempotency_key, ':', -1) AS integer) END,
                         id
                """
            ),
            {"batch": _uuid_arg("batch")},
        ).all()
        queue, jobs = _queue(conn, jobs)
        last = {job.id: _last_decision(conn, job.id) for job in jobs}
        pending = {job.id: _views_pending(conn, job.id) for job in jobs}
        verdicts = {job.id: _verdict(conn, job_id=job.id, round_key=concept_round_key(job.concept_paths))
                    for job in jobs}
    return render_template(
        "gates/concept.html",
        jobs=jobs,
        last=last,
        pending=pending,
        verdicts=verdicts,
        can_edit=can_edit,
        profiles=list_profiles(svc.settings.profiles_dir),
        preselected=preselected,
        origins=uploads.ORIGIN_LABELS,
        unknown_licence=uploads.UNKNOWN_LICENCE,
        queue=queue,
        queue_url=lambda at=None: queue_url("gates.concept_gate", queue, at),
    )


@bp.post("/concept/<uuid:job_id>/views")
def concept_views(job_id: UUID) -> Response:
    """Ask for other views (back, side, top) of one candidate: a views task draws them."""
    try:
        with services().engine.begin() as conn:
            gates().request_views(conn, job_id, request.form.get("candidate", ""))
    except NotFound:
        abort(404)
    except Refused as exc:
        flash(str(exc), "error")
    else:
        flash("drawing the other views: back, side and top (about a minute once the GPU is up)", "ok")
    return _back("gates.concept_gate", "here")


@bp.post("/concept/<uuid:job_id>")
def decide_concept(job_id: UUID) -> Response:
    form = request.form
    decision = ConceptDecision(
        decision=form.get("decision", ""),
        reason=form.get("reason"),
        chosen=form.get("chosen", ""),
        mode=form.get("mode"),
        profile=form.get("profile", ""),
        prompt=form.get("prompt", ""),
        instruction=form.get("instruction", ""),
    )
    try:
        with services().engine.begin() as conn:
            note, _ = gates().decide_concept(conn, job_id, decision)
    except NotFound:
        abort(404)
    except Refused as exc:
        flash(str(exc), "error")
        return _back("gates.concept_gate", "here")  # still waiting: stay on it
    flash(note or f"{decision.decision}: recorded", "ok")
    return _back("gates.concept_gate")


# --- plan gate --------------------------------------------------------------------


def _plan_warnings(manifest: Any, profile_names: Sequence[str]) -> list[str]:
    plan, _ = parse_plan(manifest, profile_names)
    return plan_warnings(plan) if plan else []


def _plan_page(drafts: dict[UUID, Any] | None = None, problems: dict[UUID, list[str]] | None = None) -> str:
    """The gate. drafts and problems: a table that was refused, shown again as typed."""
    svc = services()
    profiles = list_profiles(svc.settings.profiles_dir)
    names = [p.name for p in profiles]
    with svc.engine.connect() as conn:
        jobs = conn.execute(
            text(
                """
                SELECT j.id, j.prompt, j.declared_size_meters, j.selected_concept_path, j.created_at,
                       m.manifest, m.planner_version, m.plan_error
                FROM jobs j JOIN kit_manifests m ON m.job_id = j.id
                WHERE j.status = 'PLAN_REVIEW' AND (CAST(:batch AS uuid) IS NULL OR j.batch_id = :batch)
                ORDER BY j.created_at, j.id
                """
            ),
            {"batch": _uuid_arg("batch")},
        ).all()
        queue, jobs = _queue(conn, jobs)
    return render_template(
        "gates/plan.html",
        jobs=jobs, drafts=drafts or {}, problems=problems or {}, profiles=profiles,
        warnings={job.id: _plan_warnings((drafts or {}).get(job.id, job.manifest), names) for job in jobs},
        pivot_values=PIVOT_VALUES, floor_pivot=FLOOR_PIVOT, placements_text=placements_to_text,
        max_parts=MAX_PARTS, queue=queue, queue_url=lambda at=None: queue_url("gates.plan_gate", queue, at),
    )


@bp.get("/plan")
def plan_gate() -> str:
    return _plan_page()


@bp.post("/plan/<uuid:job_id>")
def decide_plan(job_id: UUID) -> Response | tuple[str, int]:
    form = request.form
    action = form.get("decision", "")
    raw = plan_from_form(form)
    try:
        with services().engine.begin() as conn:
            if action == "save":
                gates().save_plan(conn, job_id, raw)
            else:
                gates().decide_plan(conn, job_id, PlanDecision(decision=action, reason=form.get("reason"), plan=raw))
    except NotFound:
        abort(404)
    except PlanInvalid as exc:
        return _plan_page({job_id: raw}, {job_id: exc.errors}), 422  # nothing typed is lost
    except Refused as exc:
        flash(str(exc), "error")
        return _back("gates.plan_gate", "here")
    flash("plan saved" if action == "save" else f"{action}: recorded", "ok")
    return _back("gates.plan_gate", "here" if action == "save" else "next")


# --- asset gate -------------------------------------------------------------------


@bp.get("/asset")
def asset_gate() -> str:
    with services().engine.connect() as conn:
        parts = conn.execute(
            text(
                f"""
                SELECT p.id, p.job_id, p.name, p.kit_part, p.raw_mesh_path, p.raw_tri_count, p.raw_up_axis,
                       p.source_image_path, p.mesh_generation, p.preview_paths, j.gate_mode,
                       {PART_FACTS}, j.provider, j.prompt AS kit_prompt, j.selected_concept_path,
                       {PART_ROUND}
                FROM part_jobs p JOIN jobs j ON j.id = p.job_id
                WHERE p.status = 'ASSET_REVIEW'
                  AND (CAST(:batch AS uuid) IS NULL OR j.batch_id = :batch)
                ORDER BY p.updated_at,
                         CASE WHEN j.batch_id IS NOT NULL THEN CAST(split_part(j.idempotency_key, ':', -1) AS integer) END,
                         p.id
                """
            ),
            {"batch": _uuid_arg("batch")},
        ).all()
        queue, parts = _queue(conn, parts)
        verdicts = {part.id: _verdict(conn, part_id=part.id, round_key=part.raw_mesh_path) for part in parts}
    return render_template(
        "gates/asset.html", parts=parts, up_choices=UP_CHOICES, images_of=images_of_round,
        front_choices=FRONT_CHOICES, front_required=gates().front_required,
        pipeline_types=PIPELINE_TYPES, can_edit=can_edit, verdicts=verdicts,
        queue=queue, queue_url=lambda at=None: queue_url("gates.asset_gate", queue, at),
    )


@bp.post("/asset/<uuid:part_id>")
def decide_asset(part_id: UUID) -> Response:
    form = request.form
    decision = AssetDecision(
        decision=form.get("decision", ""),
        reason=form.get("reason"),
        up_axis=form.get("up_axis") or None,
        front=form.get("front") or None,
        source=form.get("source") or None,
        pipeline_type=form.get("pipeline_type") or None,
        prompt=form.get("prompt", ""),
        instruction=form.get("instruction", ""),
    )
    try:
        with services().engine.begin() as conn:
            gates().decide_asset(conn, part_id, decision)
    except NotFound:
        abort(404)
    except Refused as exc:
        flash(str(exc), "error")
        return _back("gates.asset_gate", "here")  # still waiting: stay on it
    flash(f"{decision.decision}: recorded", "ok")
    return _back("gates.asset_gate")


# --- kit gate ---------------------------------------------------------------------


def kit_parts(conn: Connection, job_id: UUID) -> list[Row]:
    """The newest row of each of the kit's parts, with its asset if it has one."""
    return conn.execute(
        text(
            f"""
            SELECT l.*, a.glb_path, a.thumbnail_path, a.tris_after
            FROM ({LATEST_KIT_PARTS}) l LEFT JOIN assets a ON a.part_job_id = l.id
            ORDER BY l.plan_order
            """
        ),
        {"id": job_id},
    ).all()


def assembly_task(conn: Connection, job_id: UUID) -> Row | None:
    """The kit's latest assembly: running, done, or dead (and why)."""
    return conn.execute(
        text("SELECT status, last_error, created_at FROM tasks WHERE job_id = :id AND stage = 'kit_assemble' "
             "ORDER BY created_at DESC LIMIT 1"),
        {"id": job_id},
    ).one_or_none()


@bp.get("/kit")
def kit_gate() -> str:
    """Each kit whose parts have all stopped: seen together, shipped, redone in part, or stopped."""
    with services().engine.connect() as conn:
        kits = conn.execute(
            text(
                """
                SELECT j.id, j.prompt, j.selected_concept_path, j.updated_at,
                       m.manifest, m.assembled_glb_path, m.thumbnail_path, m.manifest_path, m.layout, m.checks,
                       m.contract_version
                FROM jobs j JOIN kit_manifests m ON m.job_id = j.id
                WHERE j.status = 'KIT_REVIEW' AND (CAST(:batch AS uuid) IS NULL OR j.batch_id = :batch)
                ORDER BY j.updated_at, j.id
                """
            ),
            {"batch": _uuid_arg("batch")},
        ).all()
        queue, kits = _queue(conn, kits)
        parts = {kit.id: kit_parts(conn, kit.id) for kit in kits}
        tasks = {kit.id: assembly_task(conn, kit.id) for kit in kits}
        money = job_costs(conn, [kit.id for kit in kits]) if kits else {}
    return render_template(
        "gates/kit.html", kits=kits, parts=parts, tasks=tasks, money=money,
        queue=queue, queue_url=lambda at=None: queue_url("gates.kit_gate", queue, at),
    )


@bp.post("/kit/<uuid:job_id>")
def decide_kit(job_id: UUID) -> Response:
    form = request.form
    try:
        redo = tuple(RedoPart(UUID(value), form.get(f"prompt-{value}", "")) for value in form.getlist("redo"))
    except ValueError:
        abort(400)
    decision = KitDecision(decision=form.get("decision", ""), reason=form.get("reason"), redo=redo,
                           leave_out=bool(form.get("leave_out")))
    try:
        with services().engine.begin() as conn:
            gates().decide_kit(conn, job_id, decision)
    except NotFound:
        abort(404)
    except Refused as exc:
        flash(str(exc), "error")
        return _back("gates.kit_gate", "here")
    flash({"accept": "kit shipped", "regenerate": f"redoing {len(redo)} part(s): they return to the part gate",
           "kill": "kit stopped"}[decision.decision], "ok")
    return _back("gates.kit_gate")


@bp.post("/kit/<uuid:job_id>/assemble")
def assemble_kit(job_id: UUID) -> Response:
    try:
        with services().engine.begin() as conn:
            gates().assemble_again(conn, job_id)
    except NotFound:
        abort(404)
    except Refused as exc:
        flash(str(exc), "error")
    else:
        flash("putting the parts together again", "ok")
    return _back("gates.kit_gate", "here")


# --- a kit part's concept gate ----------------------------------------------------


@bp.get("/parts")
def part_gate() -> str:
    """Each kit part waiting for its image to be picked, beside the kit's anchor."""
    with services().engine.connect() as conn:
        parts_waiting = conn.execute(
            text(
                f"""
                SELECT {PART_CONCEPT_COLUMNS} FROM part_jobs p JOIN jobs j ON j.id = p.job_id
                WHERE p.status = 'CONCEPT_REVIEW' AND p.kit_part IS NOT NULL
                  AND (CAST(:batch AS uuid) IS NULL OR j.batch_id = :batch)
                ORDER BY j.created_at, p.job_id, p.ordinal
                """
            ),
            {"batch": _uuid_arg("batch")},
        ).all()
        queue, parts_waiting = _queue(conn, parts_waiting)
        last = {part.id: conn.execute(
            text("SELECT gate, decision, reason, subject, decided_at FROM gate_decisions "
                 "WHERE part_job_id = :id ORDER BY decided_at DESC LIMIT 1"),
            {"id": part.id},
        ).one_or_none() for part in parts_waiting}
        pending = {part.id: conn.execute(
            text("SELECT EXISTS (SELECT 1 FROM tasks WHERE part_job_id = :id AND stage = 'views' "
                 "AND status IN ('queued', 'leased'))"),
            {"id": part.id},
        ).scalar_one() for part in parts_waiting}
    return render_template(
        "gates/part_concept.html", parts=parts_waiting, last=last, pending=pending, can_edit=can_edit,
        queue=queue, queue_url=lambda at=None: queue_url("gates.part_gate", queue, at),
    )


@bp.post("/parts/<uuid:part_id>/views")
def part_views(part_id: UUID) -> Response:
    try:
        with services().engine.begin() as conn:
            gates().request_part_views(conn, part_id, request.form.get("candidate", ""))
    except NotFound:
        abort(404)
    except Refused as exc:
        flash(str(exc), "error")
    else:
        flash("drawing the other views: back, side and top (about a minute once the GPU is up)", "ok")
    return _back("gates.part_gate", "here")


@bp.post("/parts/<uuid:part_id>")
def decide_part(part_id: UUID) -> Response:
    form = request.form
    decision = ConceptDecision(
        decision=form.get("decision", ""),
        reason=form.get("reason"),
        chosen=form.get("chosen", ""),
        prompt=form.get("prompt", ""),
        instruction=form.get("instruction", ""),
    )
    try:
        with services().engine.begin() as conn:
            gates().decide_part_concept(conn, part_id, decision)
    except NotFound:
        abort(404)
    except Refused as exc:
        flash(str(exc), "error")
        return _back("gates.part_gate", "here")
    flash("part dropped: the kit goes on without it" if decision.decision == "reject"
          else f"{decision.decision}: recorded", "ok")
    return _back("gates.part_gate")
