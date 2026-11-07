"""batches

Revision ID: 0014
Revises: 0013
Create Date: 2026-11-07 18:00:00

Step 7 submits many prompts at once (decision 0013):

- batches: one row per submitted batch. idempotency_key makes a resubmit
  return the batch already made; each of its jobs has the key
  "<batch key>:<line>", so a line maps to one job for good. defaults holds
  the shared settings as submitted (provider, mode, profile, gate mode, size,
  generation); line_count is how many jobs it made.
- jobs.batch_id: the batch a job came from, NULL for a job submitted alone.

A batch's progress, cost and contract results are worked out from its jobs
when a page is shown, never stored.

Downgrade refuses while any job belongs to a batch.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision: str = "0014"
down_revision: str | None = "0013"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TZ = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        "batches",
        sa.Column("id", pg.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("idempotency_key", sa.Text(), nullable=False),
        sa.Column("name", sa.Text()),
        sa.Column("defaults", pg.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("line_count", sa.Integer(), nullable=False),
        sa.Column("created_at", TZ, nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("idempotency_key", name="uq_batches_idempotency_key"),
        sa.CheckConstraint("line_count > 0", name="ck_batches_line_count_positive"),
        sa.CheckConstraint("jsonb_typeof(defaults) = 'object'", name="ck_batches_defaults_object"),
    )
    op.add_column(
        "jobs",
        sa.Column("batch_id", pg.UUID(as_uuid=True), sa.ForeignKey("batches.id", name="fk_jobs_batch_id")),
    )
    op.create_index("ix_jobs_batch_id", "jobs", ["batch_id"])


def downgrade() -> None:
    conn = op.get_bind()
    jobs = conn.execute(sa.text("SELECT count(*) FROM jobs WHERE batch_id IS NOT NULL")).scalar_one()
    if jobs:
        raise RuntimeError(f"cannot downgrade 0014: {jobs} job(s) belong to a batch")
    op.drop_index("ix_jobs_batch_id", "jobs")
    op.drop_column("jobs", "batch_id")
    op.drop_table("batches")
