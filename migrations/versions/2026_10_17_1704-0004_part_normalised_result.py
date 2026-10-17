"""part normalized result

Revision ID: 0004
Revises: 0003
Create Date: 2026-10-17 17:04:36.807451


What the normalize stage produced so the validate stage can find it. Paths are relative to storage,
like every stored path. The three are written together by one stage outcome and a constraint keeps it that way
"""
from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '0004'
down_revision: str | None = '0003'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("part_jobs", sa.Column("normalized_glb_path", sa.Text()))
    op.add_column("part_jobs", sa.Column("normalized_fbx_path", sa.Text()))
    op.add_column("part_jobs", sa.Column("normalized_tri_count", sa.Integer()))

    # All 3 or none: a GLB without its count would be a half-written result
    op.create_check_constraint(
        "ck_part_jobs_normalized_together",
        "part_jobs",
        "(normalized_glb_path IS NULL) = (normalized_fbx_path IS NULL) "
        "AND (normalized_glb_path IS NULL) = (normalized_tri_count IS NULL)",
    )
    op.create_check_constraint(
        "ck_part_jobs_normalized_tri_count_positive",
        "part_jobs",
        "normalized_tri_count IS NULL OR normalized_tri_count > 0",
    )
    


def downgrade() -> None:
    op.drop_column("part_jobs", "normalized_tri_count")
    op.drop_column("part_jobs", "normalized_fbx_path")
    op.drop_column("part_jobs", "normalized_glb_path")
