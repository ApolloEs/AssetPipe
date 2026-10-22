"""The two human gates: concept review and asset review.

Every decision is one transaction: lock the job (or part), check it is still
waiting for this decision, record the decision with what was shown, update
the job or part, and enqueue the next task. Locking first makes a double
click or a second tab harmless: the second request finds the decision made.

decided_by is "user": one person uses the system and there are no accounts.
A future automated decider records its own name instead.

The concept gate confirms the mode and the profile. Each is pre-selected with
what the submitter asked for, otherwise the classifier's suggestion, otherwise
nothing: a suggestion is shown, never silently applied.
"""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID

from flask import Blueprint, abort, flash, redirect, render_template, request, url_for
from sqlalchemy import Connection, Row, text
from werkzeug.datastructures import ImmutableMultiDict
from werkzeug.wrappers import Response

from assetpipe.contract.profile import ProfileError, list_profiles, load_profile
from assetpipe.queue.tasks import NewTask, enqueue
from assetpipe.web import services

bp = Blueprint("gates", __name__, url_prefix="/gates")

DECIDED_BY = "user"
CONCEPT_DECISIONS = ("accept", "regenerate", "kill")
ASSET_DECISIONS = ("accept", "regenerate", "reject")
MAX_PROMPT = 2000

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


class Refused(Exception):
    """A decision that cannot be applied. The message is shown to the reviewer."""


def _record(
    conn: Connection,
    *,
    job_id: UUID,
    gate: str,
    decision: str,
    reason: str | None,
    subject: dict[str, Any],
    part_job_id: UUID | None = None,
    confirmed_mode: str | None = None,
) -> None:
    conn.execute(
        text(
            """
            INSERT INTO gate_decisions (job_id, part_job_id, gate, decision, reason,
                                        confirmed_mode, decided_by, subject)
            VALUES (:job_id, :part_job_id, :gate, :decision, :reason,
                    :mode, :decided_by, CAST(:subject AS jsonb))
            """
        ),
        {
            "job_id": job_id,
            "part_job_id": part_job_id,
            "gate": gate,
            "decision": decision,
            "reason": reason,
            "mode": confirmed_mode,
            "decided_by": DECIDED_BY,
            "subject": json.dumps(subject),
        },
    )


def _reason(form: ImmutableMultiDict, decision: str) -> str | None:
    reason = form.get("reason", "").strip()
    if decision != "accept" and not reason:
        raise Refused(f"say why you chose {decision}")
    return reason or None  # an optional note on an accept


# --- concept gate -----------------------------------------------------------------


# What the concept gate reads of a job, to show it and to record what was shown
CONCEPT_COLUMNS = """
    id, prompt, status, concept_paths, declared_size_meters, created_at,
    requested_mode, suggested_mode, requested_profile, suggested_profile,
    suggestion_reason, classifier_status, classifier_version
"""


def preselected(requested: str | None, suggested: str | None) -> str | None:
    """What the submitter asked for wins, then the suggestion, then nothing."""
    if requested and requested != "unspecified":
        return requested
    return suggested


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
    return render_template(
        "gates/concept.html",
        jobs=jobs,
        profiles=list_profiles(svc.settings.profiles_dir),
        preselected=preselected,
    )


@bp.post("/concept/<uuid:job_id>")
def decide_concept(job_id: UUID) -> Response:
    form = request.form
    decision = form.get("decision")
    try:
        if decision not in CONCEPT_DECISIONS:
            raise Refused("unknown decision")
        reason = _reason(form, decision)

        with services().engine.begin() as conn:
            job = conn.execute(
                text(f"SELECT {CONCEPT_COLUMNS} FROM jobs WHERE id = :id FOR UPDATE"),
                {"id": job_id},
            ).one_or_none()
            if job is None:
                abort(404)
            if job.status != "CONCEPT_REVIEW":
                raise Refused("this job was already decided")

            if decision == "accept":
                _accept_concept(conn, job_id, job, form, reason)
            elif decision == "regenerate":
                _regenerate_concepts(conn, job_id, job, form, reason)
            else:
                _record(
                    conn, job_id=job_id, gate="concept", decision="kill", reason=reason,
                    subject=_concept_subject(job, chosen=None),
                )
                conn.execute(
                    text("UPDATE jobs SET status = 'KILLED' WHERE id = :id"), {"id": job_id}
                )
    except Refused as exc:
        flash(str(exc), "error")
    else:
        flash(f"{decision}: recorded", "ok")
    return redirect(url_for("gates.concept_gate"), 303)


def _concept_subject(
    job: Row, *, chosen: str | None, chosen_profile: str | None = None
) -> dict[str, Any]:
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
        "chosen": chosen,
        "requested_mode": job.requested_mode,
        "requested_profile": job.requested_profile,
        "suggestion": suggestion,
        "chosen_profile": chosen_profile,
    }


def _accept_concept(
    conn: Connection, job_id: UUID, job: Row, form: ImmutableMultiDict, reason: str | None
) -> None:
    candidates = job.concept_paths or []
    try:
        index = int(form.get("chosen", ""))
    except ValueError:
        raise Refused("choose one of the candidate images") from None
    # Explicit bounds: candidates[-1] is valid Python and would pick the last one.
    if not 0 <= index < len(candidates):
        raise Refused("choose one of the candidate images")
    chosen = candidates[index]["path"]

    mode = form.get("mode")
    if mode not in ("single", "kit"):
        raise Refused("confirm the mode: single or kit")
    if mode == "kit":
        raise Refused("kit mode is not available yet")

    profile = form.get("profile", "")
    if not profile:
        raise Refused("confirm the profile")
    try:
        load_profile(profile, services().settings.profiles_dir)
    except ProfileError:
        raise Refused(f"unknown profile {profile!r}") from None

    _record(
        conn, job_id=job_id, gate="concept", decision="accept", reason=reason,
        confirmed_mode=mode,
        subject=_concept_subject(job, chosen=chosen, chosen_profile=profile),
    )
    conn.execute(
        text(
            """
            UPDATE jobs SET status = 'IN_PROGRESS', confirmed_mode = :mode,
                            profile = :profile, selected_concept_path = :chosen
            WHERE id = :id
            """
        ),
        {"mode": mode, "profile": profile, "chosen": chosen, "id": job_id},
    )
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


def _regenerate_concepts(
    conn: Connection, job_id: UUID, job: Row, form: ImmutableMultiDict, reason: str | None
) -> None:
    prompt = form.get("prompt", "").strip() or job.prompt
    if len(prompt) > MAX_PROMPT:
        raise Refused(f"the prompt must be at most {MAX_PROMPT} characters")

    # The subject keeps the prompt and candidates that were turned down.
    _record(
        conn, job_id=job_id, gate="concept", decision="regenerate", reason=reason,
        subject=_concept_subject(job, chosen=None),
    )
    # Back to QUEUED before enqueueing: the concept stage only stores
    # candidates for a QUEUED job, so otherwise the new round would be dropped.
    conn.execute(
        text(
            "UPDATE jobs SET status = 'QUEUED', prompt = :prompt, concept_paths = NULL "
            "WHERE id = :id"
        ),
        {"prompt": prompt, "id": job_id},
    )
    enqueue(conn, NewTask("concept", job_id))

    # A suggestion describes the prompt it was made for. A new prompt is
    # classified again; the old suggestion stays in this decision's subject.
    if prompt != job.prompt:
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


# --- asset gate -------------------------------------------------------------------


@bp.get("/asset")
def asset_gate() -> str:
    with services().engine.connect() as conn:
        parts = conn.execute(
            text(
                """
                SELECT p.id, p.job_id, p.raw_mesh_path, p.raw_tri_count, p.raw_up_axis,
                       j.prompt, j.profile, j.declared_size_meters, j.selected_concept_path
                FROM part_jobs p JOIN jobs j ON j.id = p.job_id
                WHERE p.status = 'ASSET_REVIEW'
                ORDER BY p.updated_at
                """
            )
        ).all()
    return render_template("gates/asset.html", parts=parts, up_choices=UP_CHOICES)


@bp.post("/asset/<uuid:part_id>")
def decide_asset(part_id: UUID) -> Response:
    form = request.form
    decision = form.get("decision")
    try:
        if decision not in ASSET_DECISIONS:
            raise Refused("unknown decision")
        reason = _reason(form, decision)

        with services().engine.begin() as conn:
            # Lock order everywhere: part, then job. Opposite orders can deadlock.
            part = conn.execute(
                text(
                    """
                    SELECT job_id, status, raw_mesh_path, raw_tri_count, raw_up_axis
                    FROM part_jobs WHERE id = :id FOR UPDATE
                    """
                ),
                {"id": part_id},
            ).one_or_none()
            if part is None:
                abort(404)
            if part.status != "ASSET_REVIEW":
                raise Refused("this asset was already decided")

            subject = {
                "raw_mesh": part.raw_mesh_path,
                "raw_tri_count": part.raw_tri_count,
                "provider_up_axis": part.raw_up_axis,  # None: the provider did not know
            }
            up_axis = None
            if decision == "accept":
                up_axis = _chosen_up_axis(form, part.raw_up_axis)
                subject["up_axis"] = up_axis  # what normalize will rotate from

            _record(
                conn, job_id=part.job_id, part_job_id=part_id, gate="asset",
                decision=decision, reason=reason, subject=subject,
            )
            if decision == "accept":
                conn.execute(
                    text(
                        "UPDATE part_jobs SET status = 'PROCESSING', raw_up_axis = :up "
                        "WHERE id = :id"
                    ),
                    {"up": up_axis, "id": part_id},
                )
                enqueue(conn, NewTask("normalize", part.job_id, part_id))
            elif decision == "regenerate":
                conn.execute(
                    text(
                        """
                        UPDATE part_jobs SET status = 'GENERATING',
                               raw_mesh_path = NULL, raw_tri_count = NULL, raw_up_axis = NULL
                        WHERE id = :id
                        """
                    ),
                    {"id": part_id},
                )
                enqueue(conn, NewTask("mesh", part.job_id, part_id))
            else:
                _set_part(conn, part_id, "REJECTED")
                # Stopped by a person: KILLED, once no part can still succeed.
                conn.execute(
                    text(
                        """
                        UPDATE jobs SET status = 'KILLED'
                        WHERE id = :id AND status = 'IN_PROGRESS'
                          AND NOT EXISTS (
                              SELECT 1 FROM part_jobs
                              WHERE job_id = :id AND status NOT IN ('REJECTED', 'FAILED')
                          )
                        """
                    ),
                    {"id": part.job_id},
                )
    except Refused as exc:
        flash(str(exc), "error")
    else:
        flash(f"{decision}: recorded", "ok")
    return redirect(url_for("gates.asset_gate"), 303)


def _chosen_up_axis(form: ImmutableMultiDict, known: str | None) -> str:
    """The reviewer's choice wins; otherwise what the provider reported.

    With neither, accepting is refused: normalize must never guess which way is up.
    """
    chosen = form.get("up_axis") or known
    if chosen is None:
        raise Refused("choose which way is up in this mesh")
    if chosen not in UP_AXES:
        raise Refused("unknown up direction")
    return chosen


def _set_part(conn: Connection, part_id: UUID, status: str) -> None:
    conn.execute(
        text("UPDATE part_jobs SET status = :status WHERE id = :id"),
        {"status": status, "id": part_id},
    )
