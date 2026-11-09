"""The dashboard: what the pipeline is doing and what it refused.

Read-only. Every number is derived from the tables at request time, never
stored: queue depth, worker liveness and classifier agreement would all go
stale or become unrecomputable if they were kept as columns. The GPU panel's
buttons post to web/gpu.py, which asks the gpu-manager.

Worker liveness: alive = active and seen within one lease length. A busy
worker is seen on every renew, an idle one on its idle touch; a worker that
was neither for a whole lease has stopped renewing anything it held, so the
sweeper will reclaim its task.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from flask import Blueprint, render_template
from sqlalchemy import Connection, text

from assetpipe import batches
from assetpipe.contract import CONTRACT_VERSION
from assetpipe.costs.report import (
    charged_today,
    cost_by_day,
    cost_by_stage,
    session_costs,
)
from assetpipe.gpuhost.sessions import (
    fast_path_stats,
    hold_since,
    open_session,
    read_demand,
)
from assetpipe.parts import PROFILE, PROMPT
from assetpipe.web import services
from assetpipe.web.gpu import manager_state

bp = Blueprint("dashboard", __name__)

JOB_STATUSES = ("QUEUED", "CONCEPT_REVIEW", "PLANNING", "PLAN_REVIEW", "IN_PROGRESS", "KIT_REVIEW",
                "DONE", "KILLED", "FAILED")
STAGES = ("concept", "views", "kit_plan", "mesh", "normalize", "validate", "optimize", "catalog", "kit_assemble")
RECENT_JOBS = 50
RECENT_DEAD = 20
RECENT_SESSIONS = 15
RECENT_BATCHES = 5
# Below this many jobs a rate is noise: show the count, withhold the percentage.
MIN_REPORTED = 30


@dataclass(frozen=True)
class Rate:
    hits: int
    n: int

    @property
    def percent(self) -> float | None:
        """None until there are enough jobs for the number to mean something."""
        if self.n < MIN_REPORTED:
            return None
        return 100 * self.hits / self.n


@bp.get("/dashboard")
def dashboard() -> str:
    svc = services()
    with svc.engine.connect() as conn:
        queue = _queue_by_stage(conn)
        clauses = _clause_results(conn)
        page = {
            "jobs_by_status": _jobs_by_status(conn),
            "queue": queue,
            "queue_totals": {
                k: sum(row[k] for row in queue) for k in ("ready", "delayed", "leased", "dead")
            },
            "workers": _workers(conn, svc.settings.lease_seconds),
            "quarantined": _quarantined(conn),
            "dead_tasks": _dead_tasks(conn),
            "clauses": clauses,
            "classifier": _classifier(conn),
            "judge": _judge(conn),
            "recent_jobs": _recent_jobs(conn),
            "recent_batches": _recent_batches(conn),
            "cost": _cost(conn),
            "gpu": _gpu(conn, svc.settings) if svc.settings.gpu_manager_url else None,
        }
    page["chart_data"] = _chart_data(queue, clauses)
    return render_template(
        "dashboard.html", contract_version=CONTRACT_VERSION, min_reported=MIN_REPORTED, **page
    )


def _gpu(conn: Connection, settings) -> dict[str, Any]:
    """The GPU panel: the session and demand from the tables, the reason from the manager."""
    state, unavailable = manager_state()
    session = open_session(conn)
    now = conn.execute(text("SELECT now()")).scalar_one()
    idle = None
    if session is not None and session.state == "ready":
        idle = now - (session.last_busy_at or session.ready_at or now)
    today, today_estimated = charged_today(conn)
    return {
        "state": state, "unavailable": unavailable, "session": session, "now": now,
        "up": None if session is None or session.contract_at is None else now - session.contract_at,
        "idle": idle, "demand": read_demand(conn, hold_since(conn)),
        "spent_today": today, "today_estimated": today_estimated,
        "fast_path": fast_path_stats(conn),
        # The manager's own rules when it answers: it is the one that applies them
        "batch_start": (state or {}).get("rules", {}).get("batch_start", settings.gpu_batch_start),
        "daily_budget": ((state or {}).get("caps") or {}).get("daily_budget_usd", settings.gpu_daily_budget_usd),
    }


def _jobs_by_status(conn: Connection) -> dict[str, int]:
    counts = dict(conn.execute(text("SELECT status, count(*) FROM jobs GROUP BY status")).all())
    return {status: counts.get(status, 0) for status in JOB_STATUSES}


def _queue_by_stage(conn: Connection) -> list[dict[str, Any]]:
    """Per stage: ready to claim, waiting out a backoff, running, and dead."""
    rows = conn.execute(
        text(
            """
            SELECT stage,
                   count(*) FILTER (WHERE status = 'queued' AND run_after <= now()) AS ready,
                   count(*) FILTER (WHERE status = 'queued' AND run_after > now()) AS delayed,
                   count(*) FILTER (WHERE status = 'leased') AS leased,
                   count(*) FILTER (WHERE status = 'dead') AS dead
            FROM tasks GROUP BY stage
            """
        )
    ).mappings().all()
    by_stage = {row["stage"]: row for row in rows}
    empty = {"ready": 0, "delayed": 0, "leased": 0, "dead": 0}
    return [{"stage": stage, **{k: by_stage.get(stage, empty)[k] for k in empty}} for stage in STAGES]


def _workers(conn: Connection, lease_seconds: float) -> list[dict[str, Any]]:
    """Workers seen in the last day; older ones are history, however they ended.

    An alive worker is always in the window (it is seen every heartbeat). A
    worker killed without deregistering stays 'active' in its row forever, so
    status alone cannot be the filter.
    """
    rows = conn.execute(
        text(
            """
            SELECT w.id, w.hostname, w.pid, w.status, w.started_at, w.last_seen_at,
                   w.status = 'active'
                       AND w.last_seen_at > now() - make_interval(secs => :lease) AS fresh,
                   t.stage AS task_stage, t.job_id AS task_job_id
            FROM workers w
            LEFT JOIN tasks t ON t.lease_owner = w.id AND t.status = 'leased'
            WHERE w.last_seen_at > now() - interval '1 day'
            ORDER BY w.status = 'active' DESC, w.last_seen_at DESC
            """
        ),
        {"lease": lease_seconds},
    ).mappings().all()
    return [
        {
            **row,
            "state": "stopped" if row["status"] == "stopped"
            else "alive" if row["fresh"] else "presumed dead",
        }
        for row in rows
    ]


def _quarantined(conn: Connection) -> list[dict[str, Any]]:
    """Each quarantined part with the hard clauses that refused it."""
    rows = conn.execute(
        text(
            f"""
            SELECT p.id AS part_id, p.job_id, p.updated_at, {PROMPT} AS prompt, {PROFILE} AS profile,
                   v.clause, v.lod, v.detail
            FROM part_jobs p
            JOIN jobs j ON j.id = p.job_id
            LEFT JOIN validation_results v
                   ON v.part_job_id = p.id AND NOT v.passed AND v.severity = 'hard'
            WHERE p.status = 'QUARANTINED'
            ORDER BY p.updated_at DESC, v.lod, v.clause
            """
        )
    ).mappings().all()
    parts: dict[Any, dict[str, Any]] = {}
    for row in rows:
        part = parts.setdefault(
            row["part_id"],
            {k: row[k] for k in ("part_id", "job_id", "updated_at", "prompt", "profile")}
            | {"failed": []},
        )
        if row["clause"] is not None:
            part["failed"].append({
                "clause": row["clause"], "lod": row["lod"], "detail": row["detail"] or {},
                # Which level refused it: a chain fails when any of its levels does (decision 0011)
                "label": row["clause"] if not row["lod"] else f"{row['clause']} (LOD{row['lod']})",
            })
    return list(parts.values())


def _dead_tasks(conn: Connection) -> list[Any]:
    return conn.execute(
        text(
            """
            SELECT t.id, t.stage, t.attempts, t.last_error, t.finished_at, t.job_id, j.prompt
            FROM tasks t JOIN jobs j ON j.id = t.job_id
            WHERE t.status = 'dead'
            ORDER BY t.finished_at DESC
            LIMIT :limit
            """
        ),
        {"limit": RECENT_DEAD},
    ).all()


def _clause_results(conn: Connection, batch_id: UUID | None = None) -> list[dict[str, Any]]:
    """Runs and passes per clause and severity, under the current contract only.

    Severity is part of the key: a clause a profile relaxes is recorded as a
    warning for that profile and stays hard for the others. So is whether the
    level judged was LOD0 or one after it, so a clause that fails only on the
    cheaper levels of the LOD chain shows on its own row (decision 0011).

    batch_id: only that batch's jobs (the batch page).
    """
    rows = conn.execute(
        text(
            """
            SELECT v.clause, v.severity, v.lod > 0 AS lower_levels, max(v.detail->>'title') AS title,
                   count(*) AS runs, count(*) FILTER (WHERE v.passed) AS passed
            FROM validation_results v
            WHERE v.contract_version = :version
              AND (CAST(:batch AS uuid) IS NULL OR v.part_job_id IN (
                    SELECT p.id FROM part_jobs p JOIN jobs j ON j.id = p.job_id WHERE j.batch_id = :batch))
            GROUP BY v.clause, v.severity, v.lod > 0
            ORDER BY v.clause, v.lod > 0, v.severity
            """
        ),
        {"version": CONTRACT_VERSION, "batch": batch_id},
    ).mappings().all()
    return [
        {**row, "failed": row["runs"] - row["passed"],
         "label": f"{row['clause']} (LOD1+)" if row["lower_levels"] else row["clause"]}
        for row in rows
    ]


def _judge(conn: Connection, batch_id: UUID | None = None) -> dict[str, Any]:
    """The judge per version and gate (decision 0012): how often you decided as it
    judged, on the rounds you decided yourself after it answered (suggest mode,
    or auto when it waited for you); and what it decided alone, and its spend.
    A suggestion you decided is later swept as stale by suggest mode's timeout,
    so stale judgements count too: what matters is that your decision followed.

    Accept or not: its accept against yours (its edit and regenerate, and your
    edit, regenerate, back, kill or reject, all mean "not as it is"). Same pick:
    when both accepted at the concept gate, the same image.

    batch_id: only that batch's jobs (the batch page).
    """
    batch = {"batch": batch_id}
    in_batch = "(CAST(:batch AS uuid) IS NULL OR job_id IN (SELECT id FROM jobs WHERE batch_id = :batch))"
    by_version = conn.execute(
        text(
            """
            SELECT g.version, g.gate, count(*) AS n,
                   count(*) FILTER (WHERE (g.decision = 'accept') = (d.decision = 'accept')) AS agreed,
                   count(*) FILTER (WHERE g.decision = 'accept' AND d.decision = 'accept') AS both_accepted,
                   count(*) FILTER (WHERE g.decision = 'accept' AND d.decision = 'accept'
                                      AND g.chosen = d.subject ->> 'chosen') AS same_pick
            FROM judgements g
            JOIN LATERAL (
                SELECT decision, subject, decided_by FROM gate_decisions d
                WHERE d.job_id = g.job_id AND d.gate = g.gate
                  AND (g.part_job_id IS NULL OR d.part_job_id = g.part_job_id)
                  AND d.decided_at >= g.created_at
                ORDER BY d.decided_at LIMIT 1
            ) d ON true
            WHERE g.status = 'ok' AND g.outcome IN ('suggested', 'waiting', 'stale') AND d.decided_by = 'user'
              AND (CAST(:batch AS uuid) IS NULL OR g.job_id IN (SELECT id FROM jobs WHERE batch_id = :batch))
            GROUP BY g.version, g.gate
            ORDER BY g.version, g.gate
            """
        ),
        batch,
    ).all()
    outcomes = dict(conn.execute(
        text(f"SELECT outcome, count(*) FROM judgements WHERE {in_batch} GROUP BY 1"), batch).all())
    spend = conn.execute(
        text(f"SELECT coalesce(sum(cost_usd), 0), count(*) FROM judgements WHERE {in_batch}"), batch).one()
    return {
        "versions": [
            (row.version, row.gate, Rate(row.agreed, row.n),
             Rate(row.same_pick, row.both_accepted) if row.gate == "concept" else None)
            for row in by_version
        ],
        "outcomes": outcomes,
        "spend": float(spend[0]),
        "calls": spend[1],
    }


def _classifier(conn: Connection) -> dict[str, Any]:
    """Agreement with the human at the concept gate, per classifier version,
    for the mode and the profile separately.

    Only jobs with a suggestion that the gate has since decided count: no
    suggestion means not run, failed, or awaiting the gate, and none of those
    is a disagreement. An ok run always suggests both, so both rates share
    the denominator.
    """
    by_version = conn.execute(
        text(
            """
            SELECT classifier_version AS version, count(*) AS n,
                   count(*) FILTER (WHERE suggested_mode = confirmed_mode) AS mode_agreed,
                   count(*) FILTER (WHERE suggested_profile = profile) AS profile_agreed
            FROM jobs
            WHERE classifier_status = 'ok' AND confirmed_mode IS NOT NULL
            GROUP BY classifier_version
            ORDER BY classifier_version
            """
        )
    ).all()
    statuses = dict(
        conn.execute(text("SELECT classifier_status, count(*) FROM jobs GROUP BY 1")).all()
    )
    promotions = conn.execute(
        text(
            """
            SELECT count(*) FILTER (WHERE confirmed_mode = 'single') AS singles,
                   count(*) FILTER (WHERE promoted_to_kit_at IS NOT NULL) AS promoted
            FROM jobs
            """
        )
    ).one()
    return {
        "versions": [
            (row.version, Rate(row.mode_agreed, row.n), Rate(row.profile_agreed, row.n))
            for row in by_version
        ],
        "not_run": statuses.get("not_run", 0),
        "failed": statuses.get("failed", 0),
        "ok": statuses.get("ok", 0),
        "promotions": Rate(promotions.promoted, promotions.singles),
    }


def _recent_jobs(conn: Connection) -> list[Any]:
    """The newest jobs, each with its part's status and the task it waits on."""
    return conn.execute(
        text(
            """
            SELECT j.id, j.prompt, j.status, j.profile, j.requested_profile, j.created_at,
                   p.status AS part_status, t.stage AS task_stage, t.status AS task_status
            FROM jobs j
            LEFT JOIN part_jobs p ON p.job_id = j.id AND p.ordinal = 0
            LEFT JOIN LATERAL (
                SELECT stage, status FROM tasks
                WHERE job_id = j.id AND status IN ('queued', 'leased')
                ORDER BY created_at DESC LIMIT 1
            ) t ON true
            ORDER BY j.created_at DESC
            LIMIT :limit
            """
        ),
        {"limit": RECENT_JOBS},
    ).all()


def _recent_batches(conn: Connection) -> list[dict[str, Any]]:
    """The newest batches with their progress and cost (decision 0013)."""
    rows = batches.recent_batches(conn, RECENT_BATCHES)
    jobs = batches.jobs_by_batch(conn, [b.id for b in rows])
    return [
        {"batch": b, "progress": batches.progress(jobs[b.id]),
         "cost": batches.batch_cost(conn, [j.id for j in jobs[b.id]])}
        for b in rows
    ]


def _cost(conn: Connection) -> dict[str, Any]:
    """Dollars per stage and per day, and each GPU session against what vast.ai charged."""
    sessions = session_costs(conn, limit=RECENT_SESSIONS)
    return {
        "by_stage": cost_by_stage(conn),
        "by_day": cost_by_day(conn),
        "sessions": sessions,
        "overhead": sum(s.overhead or 0.0 for s in sessions if s.attributed),
        "unattributed": sum(s.unattributed for s in sessions),
    }


def _chart_data(queue: list[dict[str, Any]], clauses: list[dict[str, Any]]) -> dict[str, Any]:
    """The same numbers as the tables, shaped for dashboard.js."""
    per_clause: dict[str, dict[str, int]] = defaultdict(
        lambda: {"passed": 0, "failed_hard": 0, "failed_warning": 0}
    )
    for row in clauses:
        counts = per_clause[row["label"]]
        counts["passed"] += row["passed"]
        counts[f"failed_{row['severity']}"] += row["failed"]
    return {
        "queue": {
            "labels": [row["stage"] for row in queue],
            "ready": [row["ready"] for row in queue],
            "delayed": [row["delayed"] for row in queue],
            "leased": [row["leased"] for row in queue],
        },
        "clauses": {
            "labels": list(per_clause),
            **{
                key: [counts[key] for counts in per_clause.values()]
                for key in ("passed", "failed_hard", "failed_warning")
            },
        },
    }
