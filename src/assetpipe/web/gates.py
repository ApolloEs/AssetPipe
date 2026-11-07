"""The two gates in the browser: concept review and asset review.

Only the forms live here. What a decision checks, records and applies is the
gates service (assetpipe.gates.service), which the judge calls too, so a
reviewer's decision and a judge's go through exactly the same code. Each POST
reads its form into a decision, runs it in one transaction, and flashes what
happened.

decided_by is "user": one person uses the system and there are no accounts.
"""

from __future__ import annotations

from uuid import UUID

from flask import Blueprint, abort, flash, redirect, render_template, request, url_for
from sqlalchemy import Connection, Row, text
from werkzeug.wrappers import Response

from assetpipe.contract.profile import list_profiles
from assetpipe.gates.service import (
    CONCEPT_COLUMNS,
    PIPELINE_TYPES,
    UP_CHOICES,
    AssetDecision,
    ConceptDecision,
    Gates,
    NotFound,
    Refused,
    images_of_round,
    preselected,
)
from assetpipe.judge.core import PREVIEW_VIEWS
from assetpipe.judge.stage import concept_round_key
from assetpipe.web import services

bp = Blueprint("gates", __name__, url_prefix="/gates")


def gates() -> Gates:
    svc = services()
    return Gates(svc.providers, svc.settings.profiles_dir)


def can_edit(provider_name: str) -> bool:
    return gates().can_edit(provider_name)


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
    version, status, error, decision, chosen, instruction, scores, confidence, flags, reason,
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
                ORDER BY created_at
                """
            )
        ).all()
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
    return redirect(url_for("gates.concept_gate"), 303)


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
    else:
        flash(note or f"{decision.decision}: recorded", "ok")
    return redirect(url_for("gates.concept_gate"), 303)


# --- asset gate -------------------------------------------------------------------


@bp.get("/asset")
def asset_gate() -> str:
    with services().engine.connect() as conn:
        parts = conn.execute(
            text(
                """
                SELECT p.id, p.job_id, p.raw_mesh_path, p.raw_tri_count, p.raw_up_axis, p.source_image_path,
                       p.mesh_generation, p.preview_paths, j.gate_mode,
                       j.prompt, j.profile, j.provider, j.declared_size_meters, j.selected_concept_path,
                       j.concept_paths, j.concept_views
                FROM part_jobs p JOIN jobs j ON j.id = p.job_id
                WHERE p.status = 'ASSET_REVIEW'
                ORDER BY p.updated_at
                """
            )
        ).all()
        verdicts = {part.id: _verdict(conn, part_id=part.id, round_key=part.raw_mesh_path) for part in parts}
    return render_template(
        "gates/asset.html", parts=parts, up_choices=UP_CHOICES, images_of=images_of_round,
        pipeline_types=PIPELINE_TYPES, can_edit=can_edit, verdicts=verdicts, preview_views=PREVIEW_VIEWS,
    )


@bp.post("/asset/<uuid:part_id>")
def decide_asset(part_id: UUID) -> Response:
    form = request.form
    decision = AssetDecision(
        decision=form.get("decision", ""),
        reason=form.get("reason"),
        up_axis=form.get("up_axis") or None,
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
    else:
        flash(f"{decision.decision}: recorded", "ok")
    return redirect(url_for("gates.asset_gate"), 303)
