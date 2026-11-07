"""Batches in the browser and as JSON (decision 0013).

    GET  /jobs/batch              the form: prompts as lines or a CSV, shared settings
    POST /jobs/batch              validate, store, then on to the batch's page
    GET  /batches                 every batch, newest first, with progress and cost
    GET  /batches/<id>            one batch: progress, cost, contract results, the
                                  judge's agreement, and a contact sheet of turntables
    POST /assets/batches          submit a batch (JSON), idempotent on idempotency_key
    GET  /assets/batches/<id>     a batch's state (JSON)

Like /jobs/new beside POST /assets, the form and the JSON API share one
implementation (assetpipe.batches), so they agree on what a valid batch is.

"Start the GPU now" (run_now) presses Run now after the batch is stored. Without
it the batch's prompts simply count toward GPU_BATCH_START, like any others.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

from flask import Blueprint, Response, abort, flash, jsonify, redirect, render_template, request, url_for
from sqlalchemy import Row, text
from werkzeug.datastructures import ImmutableMultiDict

from assetpipe import batches
from assetpipe.contract import CONTRACT_VERSION
from assetpipe.contract.profile import list_profiles
from assetpipe.generation import TRELLIS_PIPELINE_TYPES
from assetpipe.judge import default_gate_mode, gate_modes
from assetpipe.web import services
from assetpipe.web.api import DEFAULT_PROVIDER, JOB_COLUMNS, job_json
from assetpipe.web.dashboard import MIN_REPORTED, _clause_results, _judge
from assetpipe.web.gpu import ManagerUnavailable, manager

bp = Blueprint("batches", __name__)

MAX_CSV_BYTES = 1_000_000


def _validate(body: Any) -> tuple[batches.Batch | None, list[str]]:
    svc = services()
    return batches.validate(body, svc.providers, svc.settings.profiles_dir,
                            gate_modes=gate_modes(svc.settings), default_gate_mode=default_gate_mode(svc.settings))


def _run_now() -> str | None:
    """Press Run now. Returns why it could not be, or None."""
    try:
        reply = manager().post("/run-now")
    except ManagerUnavailable as exc:
        return str(exc)
    return None if reply.get("ok", True) else str(reply.get("error") or "the gpu-manager refused Run now")


# --- JSON ---------------------------------------------------------------------------------


def batch_json(batch: Row, *, with_jobs: bool = True) -> dict[str, Any]:
    with services().engine.connect() as conn:
        jobs = batches.batch_jobs(conn, batch.id)
        cost = batches.batch_cost(conn, [job.id for job in jobs])
        full = conn.execute(
            text(f"SELECT {JOB_COLUMNS} FROM jobs WHERE batch_id = :id ORDER BY created_at"), {"id": batch.id},
        ).all() if with_jobs else []
    lines = {job.id: job.line for job in jobs}
    return {
        "id": str(batch.id),
        "name": batch.name,
        "defaults": batch.defaults,
        "line_count": batch.line_count,
        "created_at": batch.created_at.isoformat(),
        "progress": batches.progress(jobs),
        "cost": {
            "total_usd": round(cost.total.total, 6),
            "assets": len(cost.assets),
            "per_asset_usd": None if cost.per_asset is None else round(cost.per_asset, 6),
            "complete": cost.total.known,
        },
        "jobs": sorted(({"line": lines.get(row.id), **job_json(row)} for row in full),
                       key=lambda j: j["line"] or 0),
        "links": {"self": url_for("batches.get_batch_json", batch_id=batch.id),
                  "page": url_for("batches.batch_page", batch_id=batch.id)},
    }


@bp.post("/assets/batches")
def submit_json() -> tuple[Response, int] | tuple[Response, int, dict[str, str]]:
    body = request.get_json(silent=True)
    if body is None:
        return jsonify(errors=["body must be JSON (Content-Type: application/json)"]), 400
    batch, errors = _validate(body)
    if errors:
        return jsonify(errors=errors), 422
    row, outcome = batches.submit_batch(services().engine, batch)
    if outcome == "conflict":
        return jsonify(errors=["idempotency_key was already used for a different batch "
                               "(or a line's key, <key>:<line>, for another job)"]), 409
    result = batch_json(row)
    if outcome == "created" and body.get("run_now") is True:
        problem = _run_now()
        result["run_now"] = problem or "requested"
    if outcome == "created":
        return jsonify(result), 201, {"Location": url_for("batches.get_batch_json", batch_id=row.id)}
    return jsonify(result), 200


@bp.get("/assets/batches/<uuid:batch_id>")
def get_batch_json(batch_id: UUID) -> tuple[Response, int]:
    with services().engine.connect() as conn:
        batch = batches.get_batch(conn, batch_id)
    if batch is None:
        return jsonify(errors=["no such batch"]), 404
    return jsonify(batch_json(batch)), 200


# --- the form ------------------------------------------------------------------------------


def _body(form: ImmutableMultiDict, csv_text: str | None) -> dict[str, Any]:
    """The form as the JSON body POST /assets/batches takes."""
    defaults: dict[str, Any] = {"mode": form.get("mode"), "profile": form.get("profile") or None}
    size = form.get("declared_size_meters", "").strip()
    if size:
        try:
            defaults["declared_size_meters"] = float(size)
        except ValueError:
            defaults["declared_size_meters"] = size
    for name in ("provider", "gate_mode"):
        if form.get(name):
            defaults[name] = form[name]
    if form.get("pipeline_type"):
        defaults["generation"] = {"pipeline_type": form["pipeline_type"]}
    body: dict[str, Any] = {
        "idempotency_key": form.get("idempotency_key", ""),
        "name": form.get("name") or None,
        "defaults": defaults,
    }
    if csv_text is not None:
        body["csv"] = csv_text
    else:
        body["text"] = form.get("text", "")
    return body


def _csv_upload() -> tuple[str | None, str | None]:
    """The uploaded CSV's text, or None when none was chosen; and an error."""
    upload = request.files.get("csv")
    if upload is None or not upload.filename:
        return None, None
    data = upload.read(MAX_CSV_BYTES + 1)
    if len(data) > MAX_CSV_BYTES:
        return None, f"the CSV is larger than {MAX_CSV_BYTES // 1000} kB"
    try:
        return data.decode("utf-8-sig"), None
    except UnicodeDecodeError:
        return None, "the CSV must be UTF-8 text"


def _render(values: dict[str, str], errors: list[str], status: int = 200) -> tuple[str, int]:
    svc = services()
    return render_template(
        "jobs/batch.html",
        values=values,
        errors=errors,
        profiles=list_profiles(svc.settings.profiles_dir),
        providers=sorted(svc.providers),
        default_provider=DEFAULT_PROVIDER,
        pipeline_types=TRELLIS_PIPELINE_TYPES,
        gate_modes=gate_modes(svc.settings),
        default_gate_mode=default_gate_mode(svc.settings),
        max_lines=batches.MAX_BATCH_LINES,
        gpu=bool(svc.settings.gpu_manager_url),
    ), status


@bp.get("/jobs/batch")
def new_batch() -> tuple[str, int]:
    return _render({"idempotency_key": str(uuid4())}, [])


@bp.post("/jobs/batch")
def submit_batch() -> Response | tuple[str, int]:
    form = request.form
    csv_text, problem = _csv_upload()
    if problem:
        return _render(form.to_dict(), [problem], 422)
    batch, errors = _validate(_body(form, csv_text))
    if errors:
        return _render(form.to_dict(), errors, 422)

    row, outcome = batches.submit_batch(services().engine, batch)
    if outcome == "conflict":
        values = {**form.to_dict(), "idempotency_key": str(uuid4())}
        return _render(values, ["That form was already submitted as a different batch. "
                                "Submit again to create a new batch with these values."], 409)
    if outcome == "retry":
        flash("Already submitted: this is that batch", "ok")
    else:
        flash(f"Batch submitted: {len(batch.jobs)} job(s)", "ok")
        if form.get("run_now"):
            problem = _run_now()
            flash(f"Run now could not be pressed: {problem}" if problem else "Run now: renting at the next tick",
                  "error" if problem else "ok")
    return redirect(url_for("batches.batch_page", batch_id=row.id), 303)


# --- pages --------------------------------------------------------------------------------


@bp.get("/batches")
def index() -> str:
    with services().engine.connect() as conn:
        rows = batches.recent_batches(conn)
        jobs = batches.jobs_by_batch(conn, [b.id for b in rows])
        listed = [
            {"batch": b, "progress": batches.progress(jobs[b.id]),
             "cost": batches.batch_cost(conn, [j.id for j in jobs[b.id]])}
            for b in rows
        ]
    return render_template("batches/index.html", listed=listed)


@bp.get("/batches/<uuid:batch_id>")
def batch_page(batch_id: UUID) -> str:
    with services().engine.connect() as conn:
        batch = batches.get_batch(conn, batch_id)
        if batch is None:
            abort(404)
        jobs = batches.batch_jobs(conn, batch_id)
        sheet = batches.contact_sheet(conn, batch_id)
        cost = batches.batch_cost(conn, [job.id for job in jobs])
        waiting = conn.execute(
            text(
                """
                SELECT (SELECT count(*) FROM jobs WHERE batch_id = :id AND status = 'CONCEPT_REVIEW') AS concept,
                       (SELECT count(*) FROM part_jobs p JOIN jobs j ON j.id = p.job_id
                        WHERE j.batch_id = :id AND p.status = 'ASSET_REVIEW') AS asset
                """
            ),
            {"id": batch_id},
        ).one()
        page = {
            "batch": batch,
            "jobs": jobs,
            "states": {job.id: batches.job_state(job.status, job.parts) for job in jobs},
            "progress": batches.progress(jobs),
            "sheet": sheet,
            "cost": cost,
            "batch_waiting": waiting,
            "clauses": _clause_results(conn, batch_id),
            "judge": _judge(conn, batch_id),
        }
    return render_template("batches/batch.html", contract_version=CONTRACT_VERSION,
                           min_reported=MIN_REPORTED, **page)
