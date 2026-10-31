"""generation settings

Revision ID: 0011
Revises: 0010
Create Date: 2026-10-31 12:00:00

Step 4 lets each job choose how its mesh is made, so TRELLIS.2's resolution
(512, 1024 or 1024_cascade) can be compared and then defaulted per profile
(decision 0010). Before this, every first mesh used the worker's
TRELLIS_PIPELINE_TYPE, and jobs.provider_model_version named that default even
when an asset-gate regenerate had asked for another.

- jobs.generation: the request's own settings ({"pipeline_type": "1024"}), or
  NULL to take the confirmed profile's.
- part_jobs.mesh_generation: what the part's last mesh was made with, and what
  the generator reported about it: {pipeline_type, source (gate, job, profile
  or default), seed, target_triangles}, plus TRELLIS.2's sampled_faces,
  sample_seconds, export_seconds and peak_vram_gb. A regenerate overwrites it;
  the asset gate's decision keeps the earlier one in its subject.

No backfill: which setting older meshes used is not known for certain, so
their mesh_generation stays NULL ("not recorded").
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision: str = "0011"
down_revision: str | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("jobs", sa.Column("generation", pg.JSONB()))
    op.create_check_constraint(
        "ck_jobs_generation_object", "jobs",
        "generation IS NULL OR jsonb_typeof(generation) = 'object'",
    )
    op.add_column("part_jobs", sa.Column("mesh_generation", pg.JSONB()))
    op.create_check_constraint(
        "ck_part_jobs_mesh_generation_object", "part_jobs",
        "mesh_generation IS NULL OR jsonb_typeof(mesh_generation) = 'object'",
    )


def downgrade() -> None:
    op.drop_constraint("ck_part_jobs_mesh_generation_object", "part_jobs", type_="check")
    op.drop_column("part_jobs", "mesh_generation")
    op.drop_constraint("ck_jobs_generation_object", "jobs", type_="check")
    op.drop_column("jobs", "generation")
