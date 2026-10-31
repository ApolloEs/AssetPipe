"""lod chain

Revision ID: 0012
Revises: 0011
Create Date: 2026-10-31 20:00:00

Step 5 ships a chain of cheaper levels beside each asset (decision 0011):
LOD1, LOD2... as GLBs of their own, and one FBX holding every level as an LOD
group. LOD0 stays where it always was (normalized_glb_path, optimized_glb_path,
assets.glb_path), so every reader of "the asset" is unchanged. The new columns
list only the levels after it, in order:

- part_jobs.normalized_lods: what normalize made. [{level, share, target,
  triangles, texture_size, glb}].
- part_jobs.optimized_lods: what optimize made of them. [{level, glb}].
- assets.lods: what shipped. [{level, glb_path, triangles, bytes, texture_size}].

NULL means not recorded (made before this migration); [] means the profile
asked for one level, or the mesh was too small for any other.

- validation_results.lod: which level a clause judged. 0 is LOD0, and the
  clauses about the whole asset (D4, F1). One verdict per clause per level
  per run, so the unique key gains the level.

Downgrade deletes the rows for levels after LOD0 first: the old key allows
one row per clause per run.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision: str = "0012"
down_revision: str | None = "0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

LISTS = (("part_jobs", "normalized_lods"), ("part_jobs", "optimized_lods"), ("assets", "lods"))


def upgrade() -> None:
    for table, column in LISTS:
        op.add_column(table, sa.Column(column, pg.JSONB()))
        op.create_check_constraint(
            f"ck_{table}_{column}_array", table,
            f"{column} IS NULL OR jsonb_typeof({column}) = 'array'",
        )

    op.add_column(
        "validation_results",
        sa.Column("lod", sa.SmallInteger(), nullable=False, server_default=sa.text("0")),
    )
    op.create_check_constraint("ck_validation_results_lod", "validation_results", "lod >= 0")
    op.drop_constraint("uq_validation_results_task_id_clause", "validation_results", type_="unique")
    op.create_unique_constraint(
        "uq_validation_results_task_id_clause_lod", "validation_results", ["task_id", "clause", "lod"]
    )


def downgrade() -> None:
    op.execute("DELETE FROM validation_results WHERE lod > 0")
    op.drop_constraint("uq_validation_results_task_id_clause_lod", "validation_results", type_="unique")
    op.create_unique_constraint(
        "uq_validation_results_task_id_clause", "validation_results", ["task_id", "clause"]
    )
    op.drop_constraint("ck_validation_results_lod", "validation_results", type_="check")
    op.drop_column("validation_results", "lod")

    for table, column in reversed(LISTS):
        op.drop_constraint(f"ck_{table}_{column}_array", table, type_="check")
        op.drop_column(table, column)
