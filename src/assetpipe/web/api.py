"""Job submission API (JSON)

    POST /assets        submit a job, idempotent on idempotency_key
    GET  /assets/<id>   a job's current state

Submission writes the job, its concept task and its classify task in one
transaction then returns at once -> no worker needs to be running for a job to be accepted

The mode and the profile are each requested (the profile optionally), may be
suggested by the classifier, and are confirmed at the concept gate. `profile`
in the response is the confirmed one: null until the gate decides.

`generation` (optional) overrides the profile's generation settings for this
job, e.g. {"pipeline_type": "1024_cascade"}, for experiments (decision 0010).

`gate_mode` (optional): manual, suggest or auto (decision 0012), among those
the judges can offer. Without one, GATE_MODE applies when it can.

`image` (optional): your own image as the concept (decision 0015),
{"data": <base64 PNG or JPEG>, "origin": own|licensed|unknown, "licence": <SPDX>,
"attribution"?, "url"?, "filename"?}. The prompt is still required, as a short
description of the object: the classifier, the judge, Edit and Other views
read it. Such a job starts at the concept gate with the image as its one
candidate; no concepts are drawn, so it waits for no GPU until it is accepted.
"""

from __future__ import annotations

import json
import math
import secrets
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from flask import Blueprint, Response, jsonify, request, url_for
from sqlalchemy import Connection, Engine, Row, text

from assetpipe import generation, uploads
from assetpipe.contract.profile import ProfileError, load_profile
from assetpipe.judge import default_gate_mode, gate_modes
from assetpipe.providers.base import Provider
from assetpipe.queue.tasks import NewTask, enqueue
from assetpipe.uploads import ImageError, PreparedImage
from assetpipe.web import services

bp = Blueprint("api", __name__, url_prefix="/assets")

MODES = ("single", "kit", "unspecified")
DEFAULT_PROVIDER = "fixture"
MAX_PROMPT = 2000
MAX_KEY = 200
MAX_SEED = 2 ** 63 - 1 # job.seed is bigint

# Compared on a repeated idempotency key. Seed only when the client sent one:
# an omitted seed is chosen at random, and a retry would choose another
COMPARED = ("prompt", "requested_mode", "requested_profile", "declared_size_meters", "provider", "generation",
            "source_image")

JOB_COLUMNS = """
    id, status, prompt, requested_mode, suggested_mode, confirmed_mode,
    requested_profile, suggested_profile, profile, classifier_status,
    declared_size_meters, provider, seed, generation, gate_mode, batch_id, source_image, created_at, updated_at
"""


def validate(
    body: Any, providers: Mapping[str, Provider], profiles_dir: Path, *,
    gate_modes: Sequence[str] = ("manual",), default_gate_mode: str = "manual",
) -> tuple[dict[str, Any], list[str]]:
    """Check a submission. Returns (clean values, errors). Errors empty means valid

    gate_modes: the modes the judges can offer now; default_gate_mode: one of them.
    """
    if not isinstance(body, dict):
        return {}, ["body must be a JSON object"]

    errors: list[str] = []
    job: dict[str, Any] = {}

    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        errors.append("prompt is required")
    elif len(prompt) > MAX_PROMPT:
        errors.append(f"prompt must be at most {MAX_PROMPT} characters")
    else:
        job["prompt"] = prompt.strip()

    key = body.get("idempotency_key")
    if not isinstance(key, str) or not key.strip():
        errors.append("idempotency_key is required")
    elif len(key) > MAX_KEY:
        errors.append(f"idempotency_key must be at most {MAX_KEY} characters")
    else:
        job["idempotency_key"] = key

    # No default: the system may suggest a mode, never apply it silently
    mode = body.get("mode")
    if mode not in MODES:
        errors.append(f"mode is required: one of {', '.join(MODES)}")
    elif mode == "kit":
        errors.append("kit mode is not available yet, submit as single or unspecified")
    else:
        job["requested_mode"] = mode

    # Optional: without one the gate pre-selects the classifier's suggestion
    profile = body.get("profile")
    if profile is None:
        job["requested_profile"] = None
    elif not isinstance(profile, str) or not profile:
        errors.append("profile must be the name of a profile")
    else:
        # The real loader, not just "the file exists": a broken profile is
        # refused here rather than failing later inside Blender.
        try:
            load_profile(profile, profiles_dir)
        except ProfileError as exc:
            errors.append(str(exc))
        else:
            job["requested_profile"] = profile

    size = body.get("declared_size_meters")
    # bool is a subclass of int in Python. reject true/false explicitly
    if isinstance(size, bool) or not isinstance(size, (int, float)):
        errors.append("declared_size_meters is required: a number of meters")
    elif not math.isfinite(size) or size <= 0:
        errors.append("declared_size_meters must be greater than 0")
    else:
        job["declared_size_meters"] = float(size)

    # Your own image: checked and cleaned here, written to storage by store_upload
    image = body.get("image")
    if image is not None:
        source, problems = uploads.check_source(image)
        errors.extend(problems)
        if isinstance(image, dict):
            try:
                job["upload"] = uploads.prepare_image(uploads.decode_base64(image.get("data")))
            except ImageError as exc:
                errors.append(str(exc))
            else:
                job["source_image"] = source

    provider_name = body.get("provider", DEFAULT_PROVIDER)
    provider = providers.get(provider_name) if isinstance(provider_name, str) else None
    if provider is None:
        errors.append(f"unknown provider {provider_name!r}")
    elif image is None and not provider.capabilities().text_conditioning:
        # Capability negotiation: refuse now, not halfway through the pipeline.
        # A job from your own image draws nothing from its text.
        errors.append(f"provider {provider_name!r} cannot generate from a text prompt")
    else:
        job["provider"] = provider_name

    # Optional: without it the confirmed profile's settings apply
    settings = body.get("generation")
    if settings is None:
        job["generation"] = None
    elif "provider" in job:
        problems = generation.check(job["provider"], settings)
        errors.extend(problems)
        if not problems:
            job["generation"] = settings or None

    gate_mode = body.get("gate_mode") or default_gate_mode
    if gate_mode not in gate_modes:
        errors.append(f"gate_mode must be one of {', '.join(gate_modes)} "
                      "(suggest and auto need the judges' API keys; auto, switching on in models.yaml)")
    else:
        job["gate_mode"] = gate_mode

    if "seed" in body:
        seed = body["seed"]
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= MAX_SEED:
            errors.append(f"seed must be an integer from 0 to {MAX_SEED}")
        else:
            job["seed"] = seed

    return job, errors

def job_json(row: Row) -> dict[str, Any]:
    return {
        "id": str(row.id),
        "status": row.status,
        "prompt": row.prompt,
        "mode": row.requested_mode,
        "suggested_mode": row.suggested_mode,
        "confirmed_mode": row.confirmed_mode,
        "requested_profile": row.requested_profile,
        "suggested_profile": row.suggested_profile,
        "profile": row.profile,
        "classifier_status": row.classifier_status,
        "declared_size_meters": row.declared_size_meters,
        "provider": row.provider,
        "seed": row.seed,
        "generation": row.generation,
        "gate_mode": row.gate_mode,
        "batch_id": None if row.batch_id is None else str(row.batch_id),
        "source_image": row.source_image,
        "created_at": row.created_at.isoformat(),
        "updated_at": row.updated_at.isoformat(),
        "links": {"self": url_for("api.get_job", job_id=row.id)},
    }

def _find_by_key(conn: Connection, key: str) -> Row:
    return conn.execute(
        text(f"SELECT {JOB_COLUMNS} FROM jobs WHERE idempotency_key = :key"), {"key": key}
    ).one()

def _same_request(existing: Row, job: dict[str, Any], seed_sent: bool) -> bool:
    fields = COMPARED + (("seed",) if seed_sent else ())
    return all(getattr(existing, f) == job[f] for f in fields)

Submitted = Literal["created", "retry", "conflict"]


def store_upload(job: dict[str, Any], storage_dir: Path) -> dict[str, Any]:
    """A validated job with its uploaded image written to storage, ready for
    insert_job. A job without one is returned as it is.

    Written before the job's transaction: a retry, or a submit that fails
    after, leaves at most a file the same bytes will reuse.
    """
    upload: PreparedImage | None = job.get("upload")
    if upload is None:
        return job
    job = {k: v for k, v in job.items() if k != "upload"}
    job["source_image"] = {
        "path": uploads.save(upload, storage_dir), "sha256": upload.sha256,
        "width": upload.width, "height": upload.height, **job["source_image"],
    }
    return job


def insert_job(conn: Connection, job: dict[str, Any]) -> tuple[Row, Submitted]:
    """Store a validated job and queue its first tasks, inside the caller's transaction.

    Idempotent on its key. created: a new job. retry: the key's job, the same
    request again. conflict: the key was already used for a different request;
    nothing written. A batch calls this once per line in one transaction.
    """
    job = dict(job)
    seed_sent = "seed" in job
    job.setdefault("seed", secrets.randbelow(2**31))
    job.setdefault("generation", None)
    job.setdefault("gate_mode", "manual")
    job.setdefault("batch_id", None)
    job.setdefault("source_image", None)
    source = job["source_image"]
    if "upload" in job or (source is not None and "path" not in source):
        raise ValueError("store_upload first: the image is not in storage yet")
    # Your own image: the job starts at the concept gate with it as the one candidate
    status = "QUEUED" if source is None else "CONCEPT_REVIEW"
    candidates = None if source is None else [uploads.upload_candidate(source, job["seed"])]

    # ON CONFLICT: a concurrent duplicate waits for the first insert to commit
    # then inserts nothing, the SELECT below then finds that job
    new_id = conn.execute(
        text(
            """
            INSERT INTO jobs (idempotency_key, prompt, requested_profile, declared_size_meters,
                                provider, seed, requested_mode, generation, gate_mode, batch_id,
                                source_image, status, concept_paths)
            VALUES (:idempotency_key, :prompt, :requested_profile, :declared_size_meters,
                    :provider, :seed, :requested_mode, CAST(:generation_json AS jsonb), :gate_mode, :batch_id,
                    CAST(:source_json AS jsonb), :status, CAST(:candidates_json AS jsonb))
            ON CONFLICT (idempotency_key) DO NOTHING
            RETURNING id
            """
        ),
        {
            **job, "status": status,
            "generation_json": None if job["generation"] is None else json.dumps(job["generation"]),
            "source_json": None if source is None else json.dumps(source),
            "candidates_json": None if candidates is None else json.dumps(candidates),
        },
    ).scalar_one_or_none()

    if new_id is not None:
        # In parallel: the suggestion is usually ready before the candidates.
        # Your own image is the candidate, so nothing is drawn; the classifier
        # still runs, and enqueues the judge when the gate mode asks for one.
        if source is None:
            enqueue(conn, NewTask("concept", new_id))
        enqueue(conn, NewTask("classify", new_id))
    row = _find_by_key(conn, job["idempotency_key"])

    if new_id is not None:
        return row, "created"
    return row, "retry" if _same_request(row, job, seed_sent) else "conflict"


def submit_job(engine: Engine, job: dict[str, Any]) -> tuple[Row, Submitted]:
    """Store a validated job and queue its first tasks, in a transaction of its own.

    The one way a single job is created, for the JSON API and the browser form alike.
    """
    with engine.begin() as conn:
        return insert_job(conn, job)


@bp.post("")
def submit() -> tuple[Response, int] | tuple[Response, int, dict[str, str]]:
    svc = services()
    body = request.get_json(silent=True)
    if body is None:
        return jsonify(errors=["body must be JSON (Content-Type: application/json)"]), 400

    job, errors = validate(body, svc.providers, svc.settings.profiles_dir,
                           gate_modes=gate_modes(svc.settings), default_gate_mode=default_gate_mode(svc.settings))
    if errors:
        return jsonify(errors=errors), 422

    row, outcome = submit_job(svc.engine, store_upload(job, svc.settings.storage_dir))
    if outcome == "created":
        return jsonify(job_json(row)), 201, {"Location": url_for("api.get_job", job_id=row.id)}
    if outcome == "retry":
        return jsonify(job_json(row)), 200  # a retry: same job
    return jsonify(errors=["idempotency_key was already used for a different request"]), 409

@bp.get("/<uuid:job_id>")
def get_job(job_id: UUID) -> tuple[Response, int]:
    with services().engine.connect() as conn:
        row = conn.execute(
            text(f"SELECT {JOB_COLUMNS} FROM jobs WHERE id = :id"), {"id": job_id}
        ).one_or_none()
    if row is None:
        return jsonify(errors=["no such job"]), 404
    return jsonify(job_json(row)), 200

