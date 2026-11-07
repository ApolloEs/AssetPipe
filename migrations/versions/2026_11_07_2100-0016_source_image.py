"""source image

Revision ID: 0016
Revises: 0015
Create Date: 2026-11-07 21:00:00

Step 9 lets a job start from your own image instead of generated concepts
(decision 0015):

- jobs.source_image: the uploaded image and what you declared about it,
  {path, sha256, width, height, filename, origin, licence, attribution, url}.
  path is storage-relative (uploads/<sha[:2]>/<sha>.png); origin is own,
  licensed or unknown; licence an SPDX identifier, NOASSERTION when unknown,
  which F1 refuses. NULL: the job's concepts are generated, as before.
  The image is the job's first candidate at the concept gate; the asset keeps
  the generator's output_licence, and this licence is shown beside it.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision: str = "0016"
down_revision: str | None = "0015"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("jobs", sa.Column("source_image", pg.JSONB()))
    op.create_check_constraint(
        "ck_jobs_source_image_object", "jobs",
        "source_image IS NULL OR (jsonb_typeof(source_image) = 'object' "
        "AND source_image ? 'path' AND source_image ? 'licence')",
    )


def downgrade() -> None:
    op.drop_constraint("ck_jobs_source_image_object", "jobs")
    op.drop_column("jobs", "source_image")
