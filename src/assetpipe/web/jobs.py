"""Submitting a job from the browser.

    GET  /jobs/new    the form
    POST /jobs/new    validate, store, then on to the job's page

The form is a second face of POST /assets, not a second implementation: it
validates with api.validate and stores with api.submit_job, so the two can
never disagree about what a valid job is.

Each rendered form carries a fresh idempotency key, so a double click or a
browser resubmit returns the job already made instead of paying for another.
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from flask import Blueprint, flash, redirect, render_template, request, url_for
from werkzeug.datastructures import ImmutableMultiDict
from werkzeug.wrappers import Response

from assetpipe.contract.profile import list_profiles
from assetpipe.generation import TRELLIS_PIPELINE_TYPES
from assetpipe.judge import default_gate_mode, gate_modes
from assetpipe.web import services
from assetpipe.web.api import DEFAULT_PROVIDER, submit_job, validate

bp = Blueprint("jobs", __name__, url_prefix="/jobs")


def _body(form: ImmutableMultiDict) -> dict[str, Any]:
    """The form as the JSON body POST /assets takes. Numbers that do not parse
    are passed on as text, so validate reports them with its usual message."""
    body: dict[str, Any] = {
        "prompt": form.get("prompt", ""),
        "idempotency_key": form.get("idempotency_key", ""),
        "mode": form.get("mode"),
        # Empty: let the classifier suggest
        "profile": form.get("profile") or None,
    }
    size = form.get("declared_size_meters", "").strip()
    if size:
        try:
            body["declared_size_meters"] = float(size)
        except ValueError:
            body["declared_size_meters"] = size
    if form.get("provider"):
        body["provider"] = form["provider"]
    if form.get("gate_mode"):
        body["gate_mode"] = form["gate_mode"]
    # Empty: the confirmed profile's resolution
    if form.get("pipeline_type"):
        body["generation"] = {"pipeline_type": form["pipeline_type"]}
    seed = form.get("seed", "").strip()
    if seed:
        try:
            body["seed"] = int(seed)
        except ValueError:
            body["seed"] = seed
    return body


def _render(values: dict[str, str], errors: list[str], status: int = 200) -> tuple[str, int]:
    svc = services()
    default = svc.providers.get(DEFAULT_PROVIDER)
    return render_template(
        "jobs/new.html",
        values=values,
        errors=errors,
        profiles=list_profiles(svc.settings.profiles_dir),
        providers=sorted(svc.providers),
        fixture_names=getattr(default, "asset_names", None),
        pipeline_types=TRELLIS_PIPELINE_TYPES,
        gate_modes=gate_modes(svc.settings),
        default_gate_mode=default_gate_mode(svc.settings),
    ), status


@bp.get("/new")
def new_job() -> tuple[str, int]:
    return _render({"idempotency_key": str(uuid4())}, [])


@bp.post("/new")
def submit_new_job() -> Response | tuple[str, int]:
    svc = services()
    form = request.form
    job, errors = validate(_body(form), svc.providers, svc.settings.profiles_dir,
                           gate_modes=gate_modes(svc.settings), default_gate_mode=default_gate_mode(svc.settings))
    if errors:
        # Nothing was stored, so the same key is still unused
        return _render(form.to_dict(), errors, 422)

    row, outcome = submit_job(svc.engine, job)
    if outcome == "conflict":
        # This form was submitted before and then edited: a new key makes the
        # next submit a new job, rather than silently showing the old one
        values = {**form.to_dict(), "idempotency_key": str(uuid4())}
        message = (
            f"That form was already submitted as job {row.id}. "
            "Submit again to create a new job with these values."
        )
        return _render(values, [message], 409)

    flash("Job submitted" if outcome == "created" else "Already submitted: this is that job", "ok")
    return redirect(url_for("catalog.job", job_id=row.id), 303)
