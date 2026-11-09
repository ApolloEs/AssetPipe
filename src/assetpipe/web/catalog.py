"""The catalog: jobs in progress, finished assets, and the provenance page behind every job.

    GET  /catalog          jobs in progress, shipped kits, then every cataloged asset, newest first
    GET  /catalog/active   only the jobs in progress; ?gpu=1 those using or waiting
                           for the GPU, ?ids=… a chosen few (after a release)
    POST /jobs/cancel      cancel the ticked jobs (assetpipe.cancel), optional reason
    GET  /jobs/<id>        one job: what was asked, who decided what, what the
                           contract measured, what it cost (costs.report), what shipped

The provenance is not copied into the assets row: it is joined from the
tables that already hold it, so there is one source for each fact.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any
from uuid import UUID

from flask import Blueprint, abort, flash, redirect, render_template, request, url_for
from sqlalchemy import Connection, text
from werkzeug.wrappers import Response

from assetpipe import uploads
from assetpipe.batches import get_batch
from assetpipe.cancel import ACTIVE, NotCancellable, cancel_job
from assetpipe.costs.report import asset_costs, job_costs, session_costs
from assetpipe.gpuhost.sessions import hold_since
from assetpipe.parts import FACTS, latest_kit_parts
from assetpipe.providers import GPU_PROVIDERS
from assetpipe.queue.tasks import PROVIDER_STAGES
from assetpipe.web import services

bp = Blueprint("catalog", __name__)


def active_jobs(conn: Connection, *, gpu_only: bool = False, ids: list[UUID] | None = None) -> list[Any]:
    """Every job not finished yet, oldest first: where it is, and how it stands with the GPU.

    held: every GPU task it has waiting is older than a release that held work
    back, so it runs on the next GPU but rents none by itself.
    """
    return conn.execute(
        text(
            """
            SELECT j.id, j.prompt, j.provider, j.status, j.created_at,
                   cur.stage, cur.status AS task_status,
                   ARRAY(SELECT p.status FROM part_jobs p WHERE p.job_id = j.id ORDER BY p.ordinal) AS parts,
                   gpu.running AS on_gpu, gpu.queued AS waits_for_gpu,
                   (gpu.waiting AND CAST(:since AS timestamptz) IS NOT NULL
                    AND gpu.newest <= :since) AS held
            FROM jobs j
            LEFT JOIN LATERAL (
                SELECT stage, status FROM tasks
                WHERE job_id = j.id AND status IN ('queued', 'leased')
                ORDER BY created_at DESC LIMIT 1
            ) cur ON true
            LEFT JOIN LATERAL (
                SELECT bool_or(t.status = 'leased') AS running, bool_or(t.status = 'queued') AS queued,
                       count(*) > 0 AS waiting, max(t.created_at) AS newest
                FROM tasks t
                WHERE t.job_id = j.id AND j.provider = ANY(:providers)
                  AND t.stage = ANY(:stages) AND t.status IN ('queued', 'leased')
            ) gpu ON true
            WHERE j.status = ANY(:active)
              AND (CAST(:ids AS uuid[]) IS NULL OR j.id = ANY(:ids))
              AND (NOT :gpu_only OR gpu.waiting)
            ORDER BY j.created_at
            """
        ),
        {"since": hold_since(conn), "providers": list(GPU_PROVIDERS), "stages": list(PROVIDER_STAGES),
         "active": list(ACTIVE), "ids": ids, "gpu_only": gpu_only},
    ).all()


@bp.get("/catalog/active")
def active() -> str:
    ids = [UUID(v) for v in request.args.get("ids", "").split(",") if v.strip()] or None
    gpu_only = request.args.get("gpu") == "1"
    with services().engine.connect() as conn:
        jobs = active_jobs(conn, gpu_only=gpu_only, ids=ids)
    return render_template("catalog/active.html", jobs=jobs, gpu_only=gpu_only, chosen=bool(ids))


@bp.post("/jobs/cancel")
def cancel() -> Response:
    """Cancel each ticked job in its own transaction: one already finished does not stop the rest."""
    back = request.form.get("next") or ""
    if not back.startswith("/") or back.startswith("//"):
        back = url_for("catalog.active")
    reason = request.form.get("reason", "").strip() or None
    try:
        ids = [UUID(v) for v in request.form.getlist("job_id")]
    except ValueError:
        ids = []
    if not ids:
        flash("Tick at least one job to cancel", "error")
        return redirect(back, 303)
    cancelled, stopped, refused = 0, 0, []
    for job_id in ids:
        try:
            with services().engine.begin() as conn:
                stopped += cancel_job(conn, job_id, reason)
            cancelled += 1
        except NotCancellable as exc:
            refused.append(str(exc))
    if cancelled:
        flash(f"Cancelled {cancelled} job(s); {stopped} task(s) stopped", "ok")
    if refused:
        flash(f"{len(refused)} not cancelled: {'; '.join(sorted(set(refused)))}", "error")
    return redirect(back, 303)


@bp.get("/catalog")
def catalog() -> str:
    with services().engine.connect() as conn:
        jobs = active_jobs(conn)
        assets = conn.execute(
            text(
                f"""
                SELECT a.part_job_id, p.job_id, p.name, p.kit_part IS NOT NULL AS in_kit, {FACTS},
                       a.glb_path, a.fbx_path, a.thumbnail_path,
                       a.tris_before, a.tris_after, a.bytes_before, a.bytes_after,
                       a.output_licence, a.lods, a.created_at,
                       j.source_image ->> 'licence' AS source_licence,
                       ARRAY(
                           SELECT DISTINCT v.clause FROM validation_results v
                           WHERE v.part_job_id = a.part_job_id
                             AND NOT v.passed AND v.severity = 'warning'
                           ORDER BY v.clause
                       ) AS warnings
                FROM assets a
                JOIN part_jobs p ON p.id = a.part_job_id
                JOIN jobs j ON j.id = p.job_id
                -- a kit part redone at the kit gate keeps its asset, no longer shipped
                WHERE p.status = 'CATALOGED'
                ORDER BY a.created_at DESC
                """
            )
        ).all()
        costs = asset_costs(conn, [a.part_job_id for a in assets])
        kits = shipped_kits(conn)
        kit_money = job_costs(conn, [k.id for k in kits])
    return render_template("catalog/index.html", assets=assets, jobs=jobs, costs=costs, kits=kits,
                           kit_money=kit_money)


def shipped_kits(conn: Connection) -> list[Any]:
    """Every kit accepted at the kit gate, newest first, with how many parts it shipped."""
    return conn.execute(
        text(
            """
            SELECT j.id, j.prompt, j.updated_at, m.manifest, m.assembled_glb_path, m.thumbnail_path,
                   m.manifest_path, m.layout, m.checks,
                   (SELECT count(*) FROM part_jobs p
                    WHERE p.job_id = j.id AND p.kit_part IS NOT NULL AND p.status = 'CATALOGED') AS shipped
            FROM jobs j JOIN kit_manifests m ON m.job_id = j.id
            WHERE j.status = 'DONE' AND m.assembled_glb_path IS NOT NULL
            ORDER BY j.updated_at DESC
            """
        )
    ).all()


@bp.get("/jobs/<uuid:job_id>")
def job(job_id: UUID) -> str:
    with services().engine.connect() as conn:
        job = conn.execute(text("SELECT * FROM jobs WHERE id = :id"), {"id": job_id}).one_or_none()
        if job is None:
            abort(404)
        parts = _parts(conn, job_id)
        money = job_costs(conn, [job_id])[job_id]
        kit = conn.execute(text("SELECT * FROM kit_manifests WHERE job_id = :id"), {"id": job_id}).one_or_none()
        return render_template(
            "catalog/job.html",
            job=job,
            kit=kit,
            kit_parts=latest_kit_parts(conn, job_id) if kit else [],
            left_out=_left_out(conn, job_id) if kit else [],
            cancellable=job.status in ACTIVE,
            decisions=_decisions(conn, job_id),
            judgements=_judgements(conn, job_id),
            cost=_cost(conn, job_id),
            money=money,
            sessions=session_costs(conn, money.total.sessions) if money.total.sessions else [],
            parts=parts,
            runs=_runs(conn, [part.id for part in parts]),
            tasks=_tasks(conn, job_id),
            batch=get_batch(conn, job.batch_id) if job.batch_id else None,
            origins=uploads.ORIGIN_LABELS,
            unknown_licence=uploads.UNKNOWN_LICENCE,
        )


def _decisions(conn: Connection, job_id: UUID) -> list[Any]:
    return conn.execute(
        text(
            """
            SELECT gate, decision, reason, confirmed_mode, decided_by, decided_at,
                   subject, part_job_id
            FROM gate_decisions WHERE job_id = :id
            ORDER BY decided_at
            """
        ),
        {"id": job_id},
    ).all()


def _left_out(conn: Connection, job_id: UUID) -> list[str]:
    """The planned parts the kit gate shipped the kit without, by key."""
    return conn.execute(
        text("SELECT subject -> 'left_out' FROM gate_decisions WHERE job_id = :id AND gate = 'kit' "
             "AND decision = 'accept' ORDER BY decided_at DESC LIMIT 1"),
        {"id": job_id},
    ).scalar_one_or_none() or []


def _judgements(conn: Connection, job_id: UUID) -> list[Any]:
    """Every judge call for the job: what it answered, what it cost, what happened to it."""
    return conn.execute(
        text(
            """
            SELECT gate, version, status, error, decision, confidence, flags, reason,
                   outcome, waiting_reason, cost_usd, created_at
            FROM judgements WHERE job_id = :id
            ORDER BY created_at
            """
        ),
        {"id": job_id},
    ).all()


def _cost(conn: Connection, job_id: UUID) -> list[Any]:
    """What was used, per kind: GPU-seconds, images, API calls (the dollars: costs.report)."""
    return conn.execute(
        text(
            """
            SELECT kind, sum(quantity) AS quantity, count(*) AS events,
                   sum(cost_usd) AS cost_usd
            FROM cost_events WHERE job_id = :id
            GROUP BY kind ORDER BY kind
            """
        ),
        {"id": job_id},
    ).all()


def _parts(conn: Connection, job_id: UUID) -> list[Any]:
    return conn.execute(
        text(
            """
            SELECT p.id, p.name, p.ordinal, p.status, p.source_image_path,
                   p.raw_mesh_path, p.raw_tri_count, p.raw_up_axis, p.raw_front,
                   p.normalized_tri_count, p.mesh_generation, p.updated_at,
                   a.glb_path, a.fbx_path, a.thumbnail_path,
                   a.tris_before, a.tris_after, a.bytes_before, a.bytes_after,
                   a.output_licence, a.lods, a.created_at AS cataloged_at
            FROM part_jobs p
            LEFT JOIN assets a ON a.part_job_id = p.id
            WHERE p.job_id = :id
            ORDER BY p.ordinal
            """
        ),
        {"id": job_id},
    ).all()


def _runs(conn: Connection, part_ids: list[UUID]) -> dict[UUID, list[dict[str, Any]]]:
    """Per part, one entry per judging task (validate, optimize) with its clause rows."""
    if not part_ids:
        return {}
    rows = conn.execute(
        text(
            """
            SELECT v.part_job_id, v.task_id, t.stage, v.clause, v.lod, v.severity, v.passed,
                   v.detail, v.profile, v.contract_version, v.created_at
            FROM validation_results v
            JOIN tasks t ON t.id = v.task_id
            WHERE v.part_job_id = ANY(:ids)
            ORDER BY v.created_at, v.task_id, v.lod, v.clause
            """
        ),
        {"ids": part_ids},
    ).mappings().all()

    runs: dict[UUID, dict[UUID, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        run = runs[row["part_job_id"]].setdefault(
            row["task_id"],
            {
                "stage": row["stage"],
                "created_at": row["created_at"],
                "profile": row["profile"],
                "fingerprint": (row["detail"] or {}).get("profile_fingerprint"),
                "contract_version": row["contract_version"],
                "results": [],
            },
        )
        run["results"].append(row)
    return {part: list(by_task.values()) for part, by_task in runs.items()}


def _tasks(conn: Connection, job_id: UUID) -> list[Any]:
    return conn.execute(
        text(
            """
            SELECT stage, status, attempts, max_attempts, last_error, created_at, finished_at
            FROM tasks WHERE job_id = :id
            ORDER BY created_at
            """
        ),
        {"id": job_id},
    ).all()
