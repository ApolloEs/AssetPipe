"""What jobs, assets and GPU sessions cost, worked out when a page is shown.

Nothing here is stored: a session's charge can still change (it is open, or
vast.ai's credit is read when it ends), and a stored share would go stale.

A session's charge is vast.ai's credit before minus after, when both were
read; otherwise its $/h times the time it was up (estimated). Its direct cost
is its GPU events' dollars, and the rest is overhead: booting, downloading
the weights, the idle tail before release, data and storage. The overhead is
shared among the jobs the session served, in proportion to their GPU-seconds
on it. A session that served no GPU-seconds at all (a test, an empty Run now)
cannot be shared: its whole charge is unattributed.

An asset's cost is what its own part spent, plus an equal share of what the
job spent outside its cataloged parts (concepts, classifying, a rejected part),
so a job's assets add up to the job.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import Connection, text


def _f(value: Any) -> float | None:
    return None if value is None else float(value)


@dataclass(frozen=True)
class SessionCost:
    id: UUID
    gpu_name: str | None
    dph: float | None
    started_by: str
    state: str
    end_reason: str | None
    requested_at: datetime
    contract_at: datetime | None
    ended_at: datetime | None
    up: timedelta | None
    estimated: float | None        # $/h x time up
    credit_charged: float | None   # vast.ai's credit before - after, once ended
    direct: float                  # its GPU events' dollars
    gpu_seconds: float
    jobs: int

    @property
    def charged(self) -> float | None:
        return self.credit_charged if self.credit_charged is not None else self.estimated

    @property
    def overhead(self) -> float | None:
        return None if self.charged is None else self.charged - self.direct

    @property
    def attributed(self) -> bool:
        return self.gpu_seconds > 0

    @property
    def unattributed(self) -> float:
        """The charge nobody's GPU-seconds can carry."""
        return 0.0 if self.attributed else (self.charged or 0.0)


def make_session_cost(row: Mapping[str, Any]) -> SessionCost:
    end = row["ended_at"] or row["now"]
    up = end - row["contract_at"] if row["contract_at"] else None
    dph = _f(row["dph"])
    estimated = dph * up.total_seconds() / 3600 if up is not None and dph is not None else None
    before, after = _f(row["credit_before"]), _f(row["credit_after"])
    credit = None
    # Only a finished session has a final figure; a top-up during it shows as a rise, not a charge
    if row["ended_at"] and before is not None and after is not None and before >= after:
        credit = before - after
    return SessionCost(
        id=row["id"], gpu_name=row["gpu_name"], dph=dph, started_by=row["started_by"],
        state=row["state"], end_reason=row["end_reason"], requested_at=row["requested_at"],
        contract_at=row["contract_at"], ended_at=row["ended_at"], up=up, estimated=estimated,
        credit_charged=credit, direct=_f(row["direct"]) or 0.0,
        gpu_seconds=_f(row["gpu_seconds"]) or 0.0, jobs=row["jobs"] or 0,
    )


def session_costs(
    conn: Connection, ids: Iterable[UUID] | None = None, limit: int | None = None,
) -> list[SessionCost]:
    """Sessions newest first: the ones named, or the latest `limit`."""
    rows = conn.execute(
        text(
            """
            SELECT s.id, s.gpu_name, s.dph, s.started_by, s.state, s.end_reason, s.requested_at,
                   s.contract_at, s.ended_at, s.credit_before, s.credit_after, now() AS now,
                   e.direct, e.gpu_seconds, e.jobs
            FROM gpu_sessions s
            LEFT JOIN LATERAL (
                SELECT sum(c.cost_usd) AS direct, sum(c.quantity) AS gpu_seconds,
                       count(DISTINCT c.job_id) AS jobs
                FROM cost_events c WHERE c.gpu_session_id = s.id AND c.kind = 'gpu_seconds'
            ) e ON true
            WHERE CAST(:ids AS uuid[]) IS NULL OR s.id = ANY(:ids)
            ORDER BY s.requested_at DESC
            LIMIT :limit
            """
        ),
        {"ids": None if ids is None else list(ids), "limit": limit},
    ).mappings().all()
    return [make_session_cost(row) for row in rows]


@dataclass(frozen=True)
class Cost:
    """One job's or one asset's cost, in parts."""
    gpu_direct: float = 0.0
    overhead: float = 0.0          # its share of its sessions' overhead
    api: float = 0.0
    gpu_seconds: float = 0.0
    unpriced: bool = False         # an event whose dollars are unknown
    partial: bool = False          # GPU work from before its time was recorded
    sessions: frozenset[UUID] = field(default_factory=frozenset)

    @property
    def total(self) -> float:
        return self.gpu_direct + self.overhead + self.api

    @property
    def known(self) -> bool:
        return not (self.unpriced or self.partial)

    def __add__(self, other: Cost) -> Cost:
        return Cost(
            self.gpu_direct + other.gpu_direct, self.overhead + other.overhead, self.api + other.api,
            self.gpu_seconds + other.gpu_seconds, self.unpriced or other.unpriced,
            self.partial or other.partial, self.sessions | other.sessions,
        )

    def scaled(self, factor: float) -> Cost:
        return replace(self, gpu_direct=self.gpu_direct * factor, overhead=self.overhead * factor,
                       api=self.api * factor, gpu_seconds=self.gpu_seconds * factor)


@dataclass(frozen=True)
class Event:
    """Cost events summed by job, part, kind and session."""
    job_id: UUID
    part_job_id: UUID | None
    kind: str
    gpu_session_id: UUID | None
    quantity: float
    cost_usd: float | None
    unpriced: bool


def event_cost(event: Event, sessions: Mapping[UUID, SessionCost]) -> Cost:
    """One summed event as a Cost, with its share of its session's overhead."""
    if event.kind == "api_call":
        return Cost(api=event.cost_usd or 0.0, unpriced=event.unpriced)
    if event.kind != "gpu_seconds":
        return Cost()  # an image count: its GPU time is a gpu_seconds event of its own
    cost = Cost(gpu_direct=event.cost_usd or 0.0, gpu_seconds=event.quantity, unpriced=event.unpriced)
    session = sessions.get(event.gpu_session_id) if event.gpu_session_id else None
    if session is None:
        return cost
    overhead = 0.0
    if session.attributed and session.overhead is not None:
        overhead = session.overhead * event.quantity / session.gpu_seconds
    return replace(cost, overhead=overhead, sessions=frozenset({session.id}))


def split_to_assets(by_part: Mapping[UUID | None, Cost], assets: list[UUID]) -> dict[UUID, Cost]:
    """Each asset's own part, plus an equal share of everything else the job spent."""
    if not assets:
        return {}
    shared = sum((cost for part, cost in by_part.items() if part not in assets), Cost())
    share = shared.scaled(1 / len(assets))
    # partial and unpriced spread to every asset: each one's figure is then incomplete
    return {asset: by_part.get(asset, Cost()) + share for asset in assets}


@dataclass(frozen=True)
class JobCost:
    total: Cost
    assets: dict[UUID, Cost]   # cataloged part -> its cost


def job_costs(conn: Connection, job_ids: Iterable[UUID]) -> dict[UUID, JobCost]:
    job_ids = list(job_ids)
    if not job_ids:
        return {}
    rows = conn.execute(
        text(
            """
            SELECT c.job_id, c.part_job_id, c.kind, c.gpu_session_id,
                   sum(c.quantity) AS quantity, sum(c.cost_usd) AS cost_usd,
                   bool_or(c.cost_usd IS NULL) AS unpriced
            FROM cost_events c WHERE c.job_id = ANY(:ids)
            GROUP BY c.job_id, c.part_job_id, c.kind, c.gpu_session_id
            """
        ),
        {"ids": job_ids},
    ).mappings().all()
    events = [
        Event(row["job_id"], row["part_job_id"], row["kind"], row["gpu_session_id"],
              _f(row["quantity"]) or 0.0, _f(row["cost_usd"]), bool(row["unpriced"]))
        for row in rows
    ]
    sessions = {s.id: s for s in session_costs(conn, {e.gpu_session_id for e in events if e.gpu_session_id})}
    # Images drawn on the GPU before their time was recorded (migration 0010):
    # an image count with no GPU-seconds event from the same task
    partial = set(conn.execute(
        text(
            """
            SELECT DISTINCT i.job_id FROM cost_events i
            WHERE i.job_id = ANY(:ids) AND i.kind = 'image_generation'
              AND NOT EXISTS (SELECT 1 FROM cost_events g
                              WHERE g.task_id = i.task_id AND g.kind = 'gpu_seconds')
            """
        ),
        {"ids": job_ids},
    ).scalars())
    assets: dict[UUID, list[UUID]] = defaultdict(list)
    for job_id, part_id in conn.execute(
        text(
            """
            SELECT p.job_id, p.id FROM part_jobs p JOIN assets a ON a.part_job_id = p.id
            WHERE p.job_id = ANY(:ids) ORDER BY p.ordinal
            """
        ),
        {"ids": job_ids},
    ):
        assets[job_id].append(part_id)

    by_part: dict[UUID, dict[UUID | None, Cost]] = defaultdict(lambda: defaultdict(Cost))
    for event in events:
        by_part[event.job_id][event.part_job_id] += event_cost(event, sessions)
    result = {}
    for job_id in job_ids:
        parts = {part: replace(cost, partial=job_id in partial) for part, cost in by_part[job_id].items()}
        total = sum(parts.values(), Cost(partial=job_id in partial))
        result[job_id] = JobCost(total=total, assets=split_to_assets(parts, assets[job_id]))
    return result


def asset_costs(conn: Connection, part_ids: Iterable[UUID]) -> dict[UUID, Cost]:
    """Cataloged parts -> their cost (the catalog page)."""
    part_ids = list(part_ids)
    if not part_ids:
        return {}
    job_ids = conn.execute(
        text("SELECT DISTINCT job_id FROM part_jobs WHERE id = ANY(:ids)"), {"ids": part_ids},
    ).scalars().all()
    found: dict[UUID, Cost] = {}
    for job in job_costs(conn, job_ids).values():
        found |= job.assets
    return {part: found[part] for part in part_ids if part in found}


def cost_by_stage(conn: Connection) -> list[Mapping[str, Any]]:
    """Direct dollars per stage, all time: GPU time, API calls, and what is unpriced."""
    return conn.execute(
        text(
            """
            SELECT coalesce(t.stage, '(no task)') AS stage,
                   sum(c.cost_usd) FILTER (WHERE c.kind = 'gpu_seconds') AS gpu_usd,
                   sum(c.quantity) FILTER (WHERE c.kind = 'gpu_seconds') AS gpu_seconds,
                   sum(c.cost_usd) FILTER (WHERE c.kind = 'api_call') AS api_usd,
                   count(*) FILTER (WHERE c.kind = 'api_call') AS api_calls,
                   sum(c.quantity) FILTER (WHERE c.kind = 'image_generation') AS images,
                   count(*) FILTER (WHERE c.cost_usd IS NULL AND c.kind <> 'image_generation') AS unpriced
            FROM cost_events c LEFT JOIN tasks t ON t.id = c.task_id
            GROUP BY 1 ORDER BY min(c.created_at)
            """
        )
    ).mappings().all()


def cost_by_day(conn: Connection, days: int = 14) -> list[dict[str, Any]]:
    """Per UTC day, newest first: API calls, direct GPU time, and the sessions' charges
    (by the day each was rented). The day's total is API plus what the GPU was charged."""
    since = {"since": timedelta(days=days)}
    direct = conn.execute(
        text(
            """
            SELECT (c.created_at AT TIME ZONE 'UTC')::date AS day,
                   coalesce(sum(c.cost_usd) FILTER (WHERE c.kind = 'api_call'), 0) AS api,
                   coalesce(sum(c.cost_usd) FILTER (WHERE c.kind = 'gpu_seconds'), 0) AS gpu_direct
            FROM cost_events c WHERE c.created_at > now() - :since
            GROUP BY 1
            """
        ),
        since,
    ).mappings().all()
    days_: dict[Any, dict[str, Any]] = {
        row["day"]: {"day": row["day"], "api": float(row["api"]), "gpu_direct": float(row["gpu_direct"]),
                     "gpu_charged": 0.0, "estimated": False}
        for row in direct
    }
    session_ids = conn.execute(
        text("SELECT id FROM gpu_sessions WHERE contract_at > now() - :since"), since,
    ).scalars().all()
    for s in session_costs(conn, session_ids):
        day = s.contract_at.astimezone(UTC).date()
        entry = days_.setdefault(day, {"day": day, "api": 0.0, "gpu_direct": 0.0,
                                       "gpu_charged": 0.0, "estimated": False})
        entry["gpu_charged"] += s.charged or 0.0
        entry["estimated"] |= s.credit_charged is None
    for entry in days_.values():
        entry["total"] = entry["api"] + entry["gpu_charged"]
    return sorted(days_.values(), key=lambda e: e["day"], reverse=True)


def charged_today(conn: Connection) -> tuple[float, bool]:
    """Today's GPU spend (UTC day), and whether any of it is an estimate.

    A session rented today and ended counts what vast.ai charged; one still
    open, or one that started yesterday, counts $/h for its time today.
    """
    rows = conn.execute(
        text(
            """
            SELECT s.dph, s.credit_before, s.credit_after,
                   s.contract_at >= date_trunc('day', now()) AND s.ended_at IS NOT NULL AS whole,
                   extract(epoch FROM least(coalesce(s.ended_at, now()), now())
                           - greatest(s.contract_at, date_trunc('day', now()))) / 3600 AS hours
            FROM gpu_sessions s
            WHERE s.contract_at IS NOT NULL AND s.dph IS NOT NULL
              AND coalesce(s.ended_at, now()) > date_trunc('day', now())
            """
        )
    ).mappings().all()
    total, estimated = 0.0, False
    for row in rows:
        before, after = _f(row["credit_before"]), _f(row["credit_after"])
        if row["whole"] and before is not None and after is not None and before >= after:
            total += before - after
        else:
            total += float(row["dph"]) * float(row["hours"])
            estimated = True
    return total, estimated
