"""cancel and hold

Revision ID: 0008
Revises: 0007
Create Date: 2026-10-28 12:00:00

Cancelling a job from the catalog, at any step: its unfinished tasks become
`cancelled` (a new task status, terminal like succeeded and dead), its
unfinished parts `KILLED` (stopped by a person, as for jobs), and the job
`KILLED` with when and, optionally, why.

Releasing the GPU while jobs use or wait for it can hold them back:
gpu_sessions.holds_waiting_work marks such a release, and until the next
session only GPU tasks created after it may start an automatic rental.

Downgrade refuses while any cancelled task, killed part, cancelled job or
holding session exists, instead of rewriting what happened.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


OLD_TASK_STATUSES = ("queued", "leased", "succeeded", "dead")
TASK_STATUSES = ("queued", "leased", "succeeded", "dead", "cancelled")
OLD_PART_STATUSES = (
    "GENERATING", "ASSET_REVIEW", "PROCESSING", "QUARANTINED", "CATALOGED", "REJECTED", "FAILED",
)
PART_STATUSES = (*OLD_PART_STATUSES, "KILLED")

TZ = sa.DateTime(timezone=True)


def _one_of(column: str, values: Sequence[str]) -> str:
    return f"{column} IN ({', '.join(f"'{v}'" for v in values)})"


def upgrade() -> None:
    op.drop_constraint("ck_tasks_status", "tasks", type_="check")
    op.create_check_constraint("ck_tasks_status", "tasks", _one_of("status", TASK_STATUSES))
    op.drop_constraint("ck_tasks_finished_iff_terminal", "tasks", type_="check")
    op.create_check_constraint(
        "ck_tasks_finished_iff_terminal", "tasks",
        "(status IN ('succeeded', 'dead', 'cancelled')) = (finished_at IS NOT NULL)",
    )

    op.drop_constraint("ck_part_jobs_status", "part_jobs", type_="check")
    op.create_check_constraint("ck_part_jobs_status", "part_jobs", _one_of("status", PART_STATUSES))

    op.add_column("jobs", sa.Column("cancelled_at", TZ))
    # Optional: why it was cancelled, shown on the job page
    op.add_column("jobs", sa.Column("cancel_reason", sa.Text()))
    op.create_check_constraint(
        "ck_jobs_cancelled_is_killed", "jobs", "cancelled_at IS NULL OR status = 'KILLED'",
    )
    op.create_check_constraint(
        "ck_jobs_cancel_reason_needs_cancel", "jobs", "cancel_reason IS NULL OR cancelled_at IS NOT NULL",
    )

    # A release confirmed while GPU work was active: that work waits for a
    # manual rental or new work, instead of renting again at once
    op.add_column(
        "gpu_sessions",
        sa.Column("holds_waiting_work", sa.Boolean(), nullable=False, server_default=sa.false()),
    )


def downgrade() -> None:
    conn = op.get_bind()
    counts = conn.execute(sa.text(
        """
        SELECT (SELECT count(*) FROM tasks WHERE status = 'cancelled') AS tasks,
               (SELECT count(*) FROM part_jobs WHERE status = 'KILLED') AS parts,
               (SELECT count(*) FROM jobs WHERE cancelled_at IS NOT NULL) AS jobs,
               (SELECT count(*) FROM gpu_sessions WHERE holds_waiting_work) AS sessions
        """
    )).one()
    if any(counts):
        raise RuntimeError(
            f"cannot downgrade 0008: {counts.tasks} cancelled task(s), {counts.parts} killed part(s), "
            f"{counts.jobs} cancelled job(s) and {counts.sessions} holding session(s) exist"
        )
    op.drop_column("gpu_sessions", "holds_waiting_work")
    op.drop_constraint("ck_jobs_cancel_reason_needs_cancel", "jobs", type_="check")
    op.drop_constraint("ck_jobs_cancelled_is_killed", "jobs", type_="check")
    op.drop_column("jobs", "cancel_reason")
    op.drop_column("jobs", "cancelled_at")
    op.drop_constraint("ck_part_jobs_status", "part_jobs", type_="check")
    op.create_check_constraint("ck_part_jobs_status", "part_jobs", _one_of("status", OLD_PART_STATUSES))
    op.drop_constraint("ck_tasks_finished_iff_terminal", "tasks", type_="check")
    op.create_check_constraint(
        "ck_tasks_finished_iff_terminal", "tasks",
        "(status IN ('succeeded', 'dead')) = (finished_at IS NOT NULL)",
    )
    op.drop_constraint("ck_tasks_status", "tasks", type_="check")
    op.create_check_constraint("ck_tasks_status", "tasks", _one_of("status", OLD_TASK_STATUSES))
