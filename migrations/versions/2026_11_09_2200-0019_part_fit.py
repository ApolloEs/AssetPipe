"""part fit

Revision ID: 0019
Revises: 0018
Create Date: 2026-11-09 22:00:00

Step 10, chunk 3: how normalize fitted a grid kit's part to its box, which
contract clause K2 judges: the turn it squared the mesh by, whether it turned
it a quarter, the slivers it dropped, and how far each axis was stretched
beyond a uniform scale. NULL for anything else.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision: str = "0019"
down_revision: str | None = "0018"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("part_jobs", sa.Column("fit", pg.JSONB()))
    op.create_check_constraint("ck_part_jobs_fit_object", "part_jobs",
                               "fit IS NULL OR jsonb_typeof(fit) = 'object'")


def downgrade() -> None:
    op.drop_constraint("ck_part_jobs_fit_object", "part_jobs", type_="check")
    op.drop_column("part_jobs", "fit")
