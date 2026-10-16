"""part raw up axis

Revision ID: 0003
Revises: 0002
Create Date: 2026-10-16 15:13:39.405301

part_jobs.raw_up_axis: where "up" points in the raw mesh, as a glTF axis
(+Y, -Z, ...). The provider reports it when it knows its own convention; when
it does not, the reviewer must choose it at the asset gate before accepting.
Normalize rotates from it, so it never has to guess.

The "known after review" rule is added NOT VALID: Postgres enforces it for
every row written from now on, but does not check rows already there. Parts
accepted before this migration have no up axis and are left as they are.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

AXES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")


def upgrade() -> None:
    op.add_column("part_jobs", sa.Column("raw_up_axis", sa.Text()))
    op.create_check_constraint(
        "ck_part_jobs_raw_up_axis",
        "part_jobs",
        "raw_up_axis IN (" + ", ".join(f"'{axis}'" for axis in AXES) + ")",
    )

    # Raw SQL: Alembic's create_check_constraint has no NOT VALID option
    op.execute(
        """
        ALTER TABLE part_jobs ADD CONSTRAINT ck_part_jobs_up_known_after_review
        CHECK (
            status NOT IN ('PROCESSING', 'QUARANTINED', 'CATALOGED')
            OR raw_up_axis IS NOT NULL
        ) NOT VALID
        """
    )

def downgrade() -> None:
    # Dropping the column drops both constraints on it.
    op.drop_column("part_jobs", "raw_up_axis")