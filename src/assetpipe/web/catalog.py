"""The catalog: finished assets, and the provenance page behind every job.

    GET /catalog          every cataloged asset, newest first
    GET /jobs/<id>        one job: what was asked, who decided what, what the
                          contract measured, what it cost, what shipped

Read-only. The provenance is not copied into the assets row: it is joined from
the tables that already hold it, so there is one source for each fact.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any
from uuid import UUID

from flask import Blueprint, abort, render_template
from sqlalchemy import Connection, text

from assetpipe.web import services

bp = Blueprint("catalog", __name__)


@bp.get("/catalog")
def catalog() -> str:
    with services().engine.connect() as conn:
        assets = conn.execute(
            text(
                """
                SELECT a.part_job_id, p.job_id, j.prompt, j.profile, j.declared_size_meters,
                       a.glb_path, a.fbx_path, a.thumbnail_path,
                       a.tris_before, a.tris_after, a.bytes_before, a.bytes_after,
                       a.output_licence, a.created_at,
                       ARRAY(
                           SELECT DISTINCT v.clause FROM validation_results v
                           WHERE v.part_job_id = a.part_job_id
                             AND NOT v.passed AND v.severity = 'warning'
                           ORDER BY v.clause
                       ) AS warnings
                FROM assets a
                JOIN part_jobs p ON p.id = a.part_job_id
                JOIN jobs j ON j.id = p.job_id
                ORDER BY a.created_at DESC
                """
            )
        ).all()
    return render_template("catalog/index.html", assets=assets)


@bp.get("/jobs/<uuid:job_id>")
def job(job_id: UUID) -> str:
    with services().engine.connect() as conn:
        job = conn.execute(text("SELECT * FROM jobs WHERE id = :id"), {"id": job_id}).one_or_none()
        if job is None:
            abort(404)
        parts = _parts(conn, job_id)
        return render_template(
            "catalog/job.html",
            job=job,
            decisions=_decisions(conn, job_id),
            cost=_cost(conn, job_id),
            parts=parts,
            runs=_runs(conn, [part.id for part in parts]),
            tasks=_tasks(conn, job_id),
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


def _cost(conn: Connection, job_id: UUID) -> list[Any]:
    """Quantity per kind. cost_usd stays empty until a provider reports prices."""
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
                   p.raw_mesh_path, p.raw_tri_count, p.raw_up_axis,
                   p.normalized_tri_count, p.updated_at,
                   a.glb_path, a.fbx_path, a.thumbnail_path,
                   a.tris_before, a.tris_after, a.bytes_before, a.bytes_after,
                   a.output_licence, a.created_at AS cataloged_at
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
            SELECT v.part_job_id, v.task_id, t.stage, v.clause, v.severity, v.passed,
                   v.detail, v.profile, v.contract_version, v.created_at
            FROM validation_results v
            JOIN tasks t ON t.id = v.task_id
            WHERE v.part_job_id = ANY(:ids)
            ORDER BY v.created_at, v.task_id, v.clause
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
