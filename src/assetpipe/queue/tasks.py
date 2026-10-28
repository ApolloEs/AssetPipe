from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from uuid import UUID

from sqlalchemy import Connection, Row, text


class LeaseLost(Exception):
    """The lease expired or was taken over. Nothing it guards may be written"""

@dataclass(frozen=True)
class Lease:
    task_id: UUID
    token: int
    worker_id: str
    stage: str
    job_id: UUID
    part_job_id: UUID | None
    attempt: int

@dataclass(frozen=True)
class NewTask:
    stage: str
    job_id: UUID
    part_job_id: UUID | None = None

@dataclass(frozen=True)
class Outcome:
    """What a stage reports back to the queue
    
    `apply` runs inside the fenced transaction. the queue does not know or care what it writes
    `next_tasks` are enqueued int the same transaction
    """
    apply: Callable[[Connection], None] | None = None
    next_tasks: Sequence[NewTask] = ()


@dataclass(frozen=True)
class DeadTask:
    """A task that just ran out of attempts. Its owner must be marked failed."""
    task_id: UUID
    stage: str
    job_id: UUID
    part_job_id: UUID | None
    last_error: str


# Called with the tasks that just died, inside the transaction that killed them.
# The queue knows nothing about jobs, so the caller decides what "failed" means.
OnDead = Callable[[Connection, Sequence[DeadTask]], None]


# The lease is still held by whoever has this token. Constant SQL only
# All values are bound parameters
_HELD = """
    id = :task_id
    AND lease_token = :token
    AND status = 'leased'
    AND lease_expires_at > clock_timestamp()
"""

# Clears the lease. ck_tasks_lease_iff_leased requires this wherever the task leaves 'leased'
_RELEASE = "lease_owner = NULL, lease_expires_at = NULL"

# Out of attempts -> dead (and finished). Otherwise back to the queue
_REQUEUE_OR_DEAD = """
    status = CASE WHEN attempts >= max_attempts THEN 'dead' ELSE 'queued' END,
    finished_at = CASE WHEN attempts >= max_attempts THEN clock_timestamp() END
"""

# Retry delay after a failed or expired attempt: 10s, 20s, 40s, ... capped at
# 10 minutes. In SQL so that fail() and sweep() share one definition; sweep()
# updates many rows at once, each with its own attempt count.
_BACKOFF = "LEAST(10 * power(2, attempts - 1), 600) * interval '1 second'"

_RETURNING = "RETURNING id, stage, job_id, part_job_id, status, last_error"

# The stages that call the job's provider. claim() routes them by provider;
# a GPU provider's tasks of these stages need its GPU.
PROVIDER_STAGES = ("concept", "views", "mesh")


def _lease_params(lease: Lease) -> dict[str, object]:
    return {"task_id": lease.task_id, "token": lease.token}



# WORKERS----------------------------------------------------------------------------------

def register_worker(conn: Connection, worker_id: str, hostname: str, pid: int) -> None:
    """Upsert this worker as active. Must run before its first claim (FK)."""
    conn.execute(
        text(
            """
            INSERT INTO workers (id, hostname, pid)
            VALUES (:id, :hostname, :pid)
            ON CONFLICT (id) DO UPDATE SET
                hostname = EXCLUDED.hostname,
                pid = EXCLUDED.pid,
                status = 'active',
                started_at = now(),
                last_seen_at = now()
            """
        ),
        {"id": worker_id, "hostname": hostname, "pid": pid},
    )

def stop_worker(conn: Connection, worker_id: str) -> None:
    conn.execute(
        text("UPDATE workers SET status = 'stopped', last_seen_at = now() WHERE id = :id"),
        {"id": worker_id},
    )

def touch_worker(conn: Connection, worker_id: str) -> None:
    """An idle worker is still alive. renew() does this for a busy one.

    Without it an idle worker's last_seen_at goes as stale as a crashed one's,
    and the dashboard could not tell them apart.
    """
    conn.execute(
        text("UPDATE workers SET last_seen_at = now() WHERE id = :id AND status = 'active'"),
        {"id": worker_id},
    )


# TASKS--------------------------------------------------------------------------------------

def enqueue(conn: Connection, task: NewTask) -> UUID:
    return conn.execute(
        text(
            """
            INSERT INTO tasks (stage, job_id, part_job_id)
            VALUES (:stage, :job_id, :part_job_id)
            RETURNING id
            """
        ),
        {"stage": task.stage, "job_id": task.job_id, "part_job_id": task.part_job_id},
    ).scalar_one()

def claim(
    conn: Connection, worker_id: str, lease_for: timedelta, *, stages: Sequence[str] | None = None,
    providers: Sequence[str] | None = None, exclude_providers: Sequence[str] | None = None,
) -> Lease | None:
    """Lease the oldest runnable task or return None if there is none

    stages limits the claim to tasks this worker can run. a task for any other stage waits in the queue for a worker that can
    None claims any stage (for tests), a worker always passes its own list

    providers and exclude_providers filter by the job's provider, and only on
    the stages that call one (PROVIDER_STAGES); every other stage is claimed
    whatever made the job. The GPU worker takes trellis2's concept and mesh
    tasks (providers), the general worker everything else (exclude_providers),
    so a trellis2 task waits for the GPU instead of failing without it.

    Commit right after this, the lease only protects the task once other workers can see it
    """
    row = conn.execute(
        text(
            """
            UPDATE tasks SET
                status = 'leased',
                lease_owner = :worker_id,
                lease_token = lease_token + 1,
                attempts = attempts + 1,
                lease_expires_at = clock_timestamp() + :lease_for,
                last_heartbeat_at = clock_timestamp()
            WHERE id = (
                SELECT t.id FROM tasks t JOIN jobs j ON j.id = t.job_id
                WHERE t.status = 'queued' AND t.run_after <= clock_timestamp()
                    AND (CAST(:stages AS text[]) IS NULL OR t.stage = ANY(:stages))
                    AND (CAST(:providers AS text[]) IS NULL
                         OR t.stage <> ALL(:provider_stages) OR j.provider = ANY(:providers))
                    AND (CAST(:exclude AS text[]) IS NULL
                         OR t.stage <> ALL(:provider_stages) OR j.provider <> ALL(:exclude))
                ORDER BY t.run_after
                LIMIT 1
                FOR UPDATE OF t SKIP LOCKED
            )
            RETURNING id, lease_token, stage, job_id, part_job_id, attempts
            """
        ),
        {
            "worker_id": worker_id, "lease_for": lease_for,
            "stages": None if stages is None else list(stages),
            "providers": None if providers is None else list(providers),
            "exclude": None if exclude_providers is None else list(exclude_providers),
            "provider_stages": list(PROVIDER_STAGES),
        },
    ).one_or_none()

    if row is None:
        return None
    return Lease(
        task_id=row.id,
        token=row.lease_token,
        worker_id=worker_id,
        stage=row.stage,
        job_id=row.job_id,
        part_job_id=row.part_job_id,
        attempt=row.attempts,
    )

def renew(conn: Connection, lease: Lease, lease_for: timedelta) -> bool:
    """Extend the lease. false means it is lost and the worker must abort"""
    result = conn.execute(
        text(
            f"""
            UPDATE tasks SET
                lease_expires_at = clock_timestamp() + :lease_for,
                last_heartbeat_at = clock_timestamp()
            WHERE {_HELD}
            """
        ),
        {**_lease_params(lease), "lease_for": lease_for},
    )
    if result.rowcount != 1:
        return False

    conn.execute(
        text("UPDATE workers SET last_seen_at = now() WHERE id = :id"),
        {"id": lease.worker_id},
    )
    return True

def complete(conn: Connection, lease: Lease, outcome: Outcome) -> None:
    """Mark the task succeeded and apply the stage's outcome

    The fencing UPDATE runs first and locks the row until commit, so neither the sweeper
    nor another worker can take the task over mid-transaction.
    If `Outcome.apply` raises, everything rolls back and the task stays leased
    the caller should then call `fail` in a new transaction
    """
    result = conn.execute(
        text(
            f"""
            UPDATE tasks SET
                status = 'succeeded',
                finished_at = clock_timestamp(),
                {_RELEASE}
            WHERE {_HELD}
            """
        ),
        _lease_params(lease),
    )
    if result.rowcount != 1:
        raise LeaseLost(f"task {lease.task_id} token {lease.token}")

    if outcome.apply is not None:
        outcome.apply(conn)

    for task in outcome.next_tasks:
        enqueue(conn, task)

def _dead_tasks(rows: Sequence[Row]) -> list[DeadTask]:
    return [
        DeadTask(
            task_id=row.id,
            stage=row.stage,
            job_id=row.job_id,
            part_job_id=row.part_job_id,
            last_error=row.last_error,
        )
        for row in rows
        if row.status == "dead"
    ]


def fail(
    conn: Connection, lease: Lease, error: str, *, on_dead: OnDead | None = None
) -> None:
    """Record a failed attempt, retry later or mark dead when out of attempts

    If this was the last attempt, on_dead runs in this same transaction, so the
    task can never end up dead while its owner still looks alive.
    """
    row = conn.execute(
        text(
            f"""
            UPDATE tasks SET
                {_REQUEUE_OR_DEAD},
                run_after = clock_timestamp() + {_BACKOFF},
                last_error = :error,
                {_RELEASE}
            WHERE {_HELD}
            {_RETURNING}
            """
        ),
        {**_lease_params(lease), "error": error},
    ).one_or_none()
    if row is None:
        raise LeaseLost(f"task {lease.task_id} token {lease.token}")

    dead = _dead_tasks([row])
    if dead and on_dead is not None:
        on_dead(conn, dead)

def sweep(conn: Connection, *, on_dead: OnDead | None = None) -> int:
    """Return expired leases to the queue (or mark them dead), returns the count

    Requeued tasks back off like failed ones: a task that kills its worker must
    not be handed straight to the next worker.
    The token is not changed here, a stale worker is already fenced out by status != 'leased'
    and the next claim increments the token anyway
    """
    rows = conn.execute(
        text(
            f"""
            UPDATE tasks SET
                {_REQUEUE_OR_DEAD},
                run_after = clock_timestamp() + {_BACKOFF},
                last_error = 'lease expired',
                {_RELEASE}
            WHERE status = 'leased' AND lease_expires_at <= clock_timestamp()
            {_RETURNING}
            """
        )
    ).all()

    dead = _dead_tasks(rows)
    if dead and on_dead is not None:
        on_dead(conn, dead)
    return len(rows)




