"""Cancelling a job, at any step: queued, generating, at a gate, processing.

One transaction per job. Its parts and then the job are locked first, so a
gate decision or a second cancel waits for this one, then finds the job no
longer active.

- Its queued and leased tasks become `cancelled`, lease cleared. A worker
  running one finds out on its next heartbeat: renew() no longer matches, the
  LeaseKeeper marks the lease lost, a Blender stage is killed, and a call to
  the GPU server is discarded when it returns. If the stage finishes first,
  complete() finds the lease gone and writes nothing.
- Its unfinished parts become KILLED, the job KILLED, with when and why.

Every stage's own writes are guarded by status (WHERE status = ...), so
nothing a stage still holds can bring the job back.
"""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import Connection, text

ACTIVE = ("QUEUED", "CONCEPT_REVIEW", "PLANNING", "PLAN_REVIEW", "IN_PROGRESS", "KIT_REVIEW")
UNFINISHED_PARTS = ("GENERATING", "CONCEPT_REVIEW", "ASSET_REVIEW", "PROCESSING")


class NotCancellable(ValueError):
    """The job is already finished, killed or failed: there is nothing to cancel."""


def cancel_job(conn: Connection, job_id: UUID, reason: str | None = None) -> int:
    """Cancel one job; returns how many of its tasks were stopped. Call inside a transaction."""
    # Lock order everywhere: parts, then the job (gates/service.py does the same)
    conn.execute(text("SELECT id FROM part_jobs WHERE job_id = :id ORDER BY id FOR UPDATE"), {"id": job_id})
    status = conn.execute(
        text("SELECT status FROM jobs WHERE id = :id FOR UPDATE"), {"id": job_id}
    ).scalar_one_or_none()
    if status is None:
        raise NotCancellable("no such job")
    if status not in ACTIVE:
        raise NotCancellable(f"the job is already {status}")

    stopped = conn.execute(
        text(
            """
            UPDATE tasks SET status = 'cancelled', finished_at = clock_timestamp(),
                             lease_owner = NULL, lease_expires_at = NULL,
                             last_error = 'cancelled by a person'
            WHERE job_id = :id AND status IN ('queued', 'leased')
            """
        ),
        {"id": job_id},
    ).rowcount
    conn.execute(
        text("UPDATE part_jobs SET status = 'KILLED' WHERE job_id = :id AND status = ANY(:unfinished)"),
        {"id": job_id, "unfinished": list(UNFINISHED_PARTS)},
    )
    conn.execute(
        text("UPDATE jobs SET status = 'KILLED', cancelled_at = now(), cancel_reason = :reason WHERE id = :id"),
        {"id": job_id, "reason": (reason or "").strip() or None},
    )
    return stopped
