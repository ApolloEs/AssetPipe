"""front

Revision ID: 0015
Revises: 0014
Create Date: 2026-11-08 12:00:00

Step 8 says which side of an asset is its front (decision 0014):

- part_jobs.raw_front: which of the preview's four views (front, right, back,
  left, a quarter turn apart) shows the asset's front, as chosen at the asset
  gate. Normalize turns that side to face +Z, the profile's forward. NULL:
  not chosen yet, or chosen before this migration; normalize leaves it as
  generated. Set on accept, like raw_up_axis, and cleared with it.
- judgements.front: the asset judge's answer to the same question; NULL
  when it could not tell, and for concept judgements.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0015"
down_revision: str | None = "0014"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

FRONTS = ("front", "right", "back", "left")


def _one_of(column: str) -> str:
    return f"{column} IS NULL OR {column} IN (" + ", ".join(f"'{v}'" for v in FRONTS) + ")"


def upgrade() -> None:
    op.add_column("part_jobs", sa.Column("raw_front", sa.Text()))
    op.create_check_constraint("ck_part_jobs_raw_front", "part_jobs", _one_of("raw_front"))
    op.add_column("judgements", sa.Column("front", sa.Text()))
    op.create_check_constraint("ck_judgements_front", "judgements", _one_of("front"))
    op.create_check_constraint(
        "ck_judgements_front_is_asset_only", "judgements", "front IS NULL OR gate = 'asset'"
    )


def downgrade() -> None:
    op.drop_constraint("ck_judgements_front_is_asset_only", "judgements")
    op.drop_constraint("ck_judgements_front", "judgements")
    op.drop_column("judgements", "front")
    op.drop_constraint("ck_part_jobs_raw_front", "part_jobs")
    op.drop_column("part_jobs", "raw_front")
