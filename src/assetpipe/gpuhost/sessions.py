"""What the gpu-manager reads and writes: the demand for the GPU, and gpu_sessions rows.

Demand is read from the tasks themselves, never stored: a job needs the GPU
while one of its GPU-provider concept or mesh tasks is queued or running.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import Connection, Row, text

from assetpipe.costs.report import charged_today
from assetpipe.gpuhost.policy import OPEN, Demand, Session
from assetpipe.providers import GPU_PROVIDERS
from assetpipe.queue.tasks import PROVIDER_STAGES

_PARAMS = {"providers": list(GPU_PROVIDERS), "stages": list(PROVIDER_STAGES)}


def read_demand(conn: Connection, since: datetime | None = None) -> Demand:
    """What waits for the GPU. With `since` (a release that held work back),
    a job whose waiting GPU tasks were all created before it is held: it runs
    on the next GPU, but does not rent one by itself. A task created after it
    (a new prompt, a gate accept on a held job) counts as usual."""
    row = conn.execute(
        text(
            """
            WITH gpu_tasks AS (
                -- what needs the GPU: a job, or one of a kit's parts, so a kit's
                -- six parts count as six prompts toward GPU_BATCH_START (a single's
                -- concept and mesh tasks are still one job)
                SELECT t.job_id, CASE WHEN p.kit_part IS NOT NULL THEN p.id ELSE t.job_id END AS unit,
                       t.status, t.created_at,
                       CAST(:since AS timestamptz) IS NOT NULL AND t.created_at <= :since AS held
                FROM tasks t JOIN jobs j ON j.id = t.job_id
                LEFT JOIN part_jobs p ON p.id = t.part_job_id
                WHERE j.provider = ANY(:providers) AND t.stage = ANY(:stages)
                    AND t.status IN ('queued', 'leased')
            )
            SELECT
                (SELECT count(DISTINCT unit) FROM gpu_tasks) AS waiting,
                (SELECT count(DISTINCT unit) FROM gpu_tasks WHERE NOT held) AS fresh,
                (SELECT clock_timestamp() - min(created_at) FROM gpu_tasks
                 WHERE status = 'queued' AND NOT held) AS oldest,
                -- waiting on a person (or the planner, just before the plan gate)
                -- to send more GPU work: a kit's plan and part gates hold it too
                (SELECT count(*) FROM jobs j
                 WHERE j.provider = ANY(:providers)
                   AND j.id NOT IN (SELECT job_id FROM gpu_tasks)
                   AND (j.status IN ('CONCEPT_REVIEW', 'PLANNING', 'PLAN_REVIEW')
                        OR EXISTS (SELECT 1 FROM part_jobs p WHERE p.job_id = j.id
                                   AND p.status IN ('CONCEPT_REVIEW', 'ASSET_REVIEW')))
                ) AS at_gate
            """
        ),
        {**_PARAMS, "since": since},
    ).one()
    return Demand(waiting=row.waiting, at_gate=row.at_gate, oldest_wait=row.oldest,
                  held=row.waiting - row.fresh)


def hold_since(conn: Connection) -> datetime | None:
    """When the latest holding release happened, unless a GPU was rented since.

    A later session that reached a contract ends the hold: the held work runs
    on it. A rental attempt that never got a contract does not."""
    return conn.execute(
        text(
            """
            SELECT h.ended_at FROM gpu_sessions h
            WHERE h.holds_waiting_work AND h.ended_at IS NOT NULL
              AND NOT EXISTS (SELECT 1 FROM gpu_sessions s
                              WHERE s.requested_at > h.ended_at AND s.contract_at IS NOT NULL)
            ORDER BY h.ended_at DESC LIMIT 1
            """
        )
    ).scalar_one_or_none()


SESSION_COLUMNS = """
    id, state, started_by, offer_id, instance_id, gpu_name, dph, host, port, detail, end_reason,
    create_attempts, offers_gone, credit_before, credit_after,
    requested_at, contract_at, ready_at, last_busy_at, ended_at
"""
# What update_session may write: the queue's columns stay out of reach
WRITABLE = frozenset({
    "state", "offer_id", "instance_id", "gpu_name", "dph", "host", "port", "detail", "end_reason",
    "create_attempts", "offers_gone", "credit_before", "credit_after", "contract_at", "ready_at",
    "last_busy_at", "holds_waiting_work",
})


def open_session(conn: Connection) -> Row | None:
    return conn.execute(
        text(f"SELECT {SESSION_COLUMNS} FROM gpu_sessions WHERE state = ANY(:open)"),
        {"open": list(OPEN)},
    ).one_or_none()


def as_policy_session(row: Row | None) -> Session | None:
    if row is None:
        return None
    return Session(state=row.state, started_by=row.started_by, contract_at=row.contract_at,
                   ready_at=row.ready_at, last_busy_at=row.last_busy_at)


def start_session(conn: Connection, started_by: str, **fields: Any) -> UUID:
    """A new open session. The unique index refuses a second open one."""
    unknown = set(fields) - WRITABLE - {"requested_at"}
    if unknown:
        raise ValueError(f"not gpu_sessions columns: {sorted(unknown)}")
    columns = ["started_by", *fields]
    return conn.execute(
        text(f"INSERT INTO gpu_sessions ({', '.join(columns)}) "
             f"VALUES ({', '.join(':' + c for c in columns)}) RETURNING id"),
        {"started_by": started_by, **fields},
    ).scalar_one()


def update_session(conn: Connection, session_id: UUID, **fields: Any) -> None:
    unknown = set(fields) - WRITABLE
    if unknown:
        raise ValueError(f"not writable gpu_sessions columns: {sorted(unknown)}")
    if not fields:
        return
    sets = ", ".join(f"{c} = :{c}" for c in fields)
    conn.execute(text(f"UPDATE gpu_sessions SET {sets} WHERE id = :id"), {"id": session_id, **fields})


def touch_busy(conn: Connection, session_id: UUID) -> None:
    conn.execute(text("UPDATE gpu_sessions SET last_busy_at = now() WHERE id = :id"), {"id": session_id})


def close_session(conn: Connection, session_id: UUID, state: str, reason: str, **fields: Any) -> None:
    """ended (released and confirmed gone) or failed (it never became ready, or broke)."""
    if state not in ("ended", "failed"):
        raise ValueError(f"a session closes as ended or failed, not {state!r}")
    update_session(conn, session_id, **fields)
    conn.execute(
        text("UPDATE gpu_sessions SET state = :state, end_reason = :reason, ended_at = now() WHERE id = :id"),
        {"id": session_id, "state": state, "reason": reason},
    )


def spent_today(conn: Connection) -> float:
    """Today's GPU spend (UTC day), for GPU_DAILY_BUDGET_USD: what vast.ai charged
    for sessions that ended, $/h for the time of the rest (costs.report)."""
    return charged_today(conn)[0]


def settling_session(conn: Connection, window: timedelta) -> Row | None:
    """The latest session, if it closed within `window` with a credit read: vast.ai
    bills in arrears, so its last charges can land after it closed. Once another
    session is requested, a later charge could be either's, and settling stops."""
    return conn.execute(
        text(
            """
            SELECT s.id, s.ended_at, s.credit_after FROM gpu_sessions s
            WHERE s.ended_at > now() - :window AND s.contract_at IS NOT NULL
              AND s.credit_after IS NOT NULL
              AND NOT EXISTS (SELECT 1 FROM gpu_sessions o WHERE o.requested_at > s.requested_at)
            """
        ),
        {"window": window},
    ).one_or_none()


def fast_path_stats(conn: Connection, days: int = 30) -> Mapping[str, Any]:
    """The Choose a card path: time from click to contract, and how often the offer was gone."""
    row = conn.execute(
        text(
            """
            SELECT
                percentile_cont(0.5) WITHIN GROUP (
                    ORDER BY extract(epoch FROM contract_at - requested_at)
                ) FILTER (WHERE started_by = 'choose' AND contract_at IS NOT NULL) AS median_seconds,
                count(*) FILTER (WHERE started_by = 'choose') AS picks,
                coalesce(sum(create_attempts), 0) AS attempts,
                coalesce(sum(offers_gone), 0) AS gone
            FROM gpu_sessions WHERE requested_at > now() - :days
            """
        ),
        {"days": timedelta(days=days)},
    ).one()
    return {"median_seconds": row.median_seconds, "picks": row.picks,
            "attempts": row.attempts, "gone": row.gone}


class Store:
    """The functions above, each in its own transaction: what the manager calls.

    The manager's tests pass an in-memory stand-in with the same methods.
    """

    def __init__(self, engine, gates=None, max_regenerates: int = 1) -> None:
        self.engine = engine
        self.gates = gates  # the gates service, for suggest mode's timeout (None: no timeout)
        self.max_regenerates = max_regenerates

    def demand(self) -> Demand:
        from assetpipe.judge.timeout import due

        with self.engine.connect() as conn:
            demand = read_demand(conn, hold_since(conn))
            if self.gates is not None and demand.at_gate:
                demand = replace(demand, suggestions_due=due(conn, self.max_regenerates, self.gates.profiles_dir))
            return demand

    def apply_suggestions(self) -> int:
        """Suggest mode's timeout: apply the due judge suggestions. Returns how many."""
        from assetpipe.judge.timeout import apply_due

        if self.gates is None:
            return 0
        with self.engine.begin() as conn:
            return apply_due(conn, self.gates, self.max_regenerates)

    def open(self) -> Row | None:
        with self.engine.connect() as conn:
            return open_session(conn)

    def start(self, started_by: str, **fields: Any) -> UUID:
        with self.engine.begin() as conn:
            return start_session(conn, started_by, **fields)

    def update(self, session_id: UUID, **fields: Any) -> None:
        with self.engine.begin() as conn:
            update_session(conn, session_id, **fields)

    def busy(self, session_id: UUID) -> None:
        with self.engine.begin() as conn:
            touch_busy(conn, session_id)

    def close(self, session_id: UUID, state: str, reason: str, **fields: Any) -> None:
        with self.engine.begin() as conn:
            close_session(conn, session_id, state, reason, **fields)

    def spent_today(self) -> float:
        with self.engine.connect() as conn:
            return spent_today(conn)

    def settling(self, window: timedelta) -> Row | None:
        with self.engine.connect() as conn:
            return settling_session(conn, window)
