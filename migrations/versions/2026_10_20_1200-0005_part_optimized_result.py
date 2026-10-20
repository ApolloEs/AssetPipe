"""part optimized result

Revision ID: 0005
Revises: 0004
Create Date: 2026-10-20 12:00:00

Where the optimize stage put gltfpack's output, relative to storage like every
stored path, so the catalog stage can find it. No size columns: the catalog
measures the files itself when it writes assets.bytes_before/after.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("part_jobs", sa.Column("optimized_glb_path", sa.Text()))
    # Optimize reads the normalized file, so it cannot have run without one.
    op.create_check_constraint(
        "ck_part_jobs_optimized_after_normalized",
        "part_jobs",
        "optimized_glb_path IS NULL OR normalized_glb_path IS NOT NULL",
    )


def downgrade() -> None:
    # Dropping the column drops the constraint on it.
    op.drop_column("part_jobs", "optimized_glb_path")
