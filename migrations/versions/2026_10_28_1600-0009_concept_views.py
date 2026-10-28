"""concept views

Revision ID: 0009
Revises: 0008
Create Date: 2026-10-28 16:00:00

TRELLIS.2 builds a mesh from one image and guesses what it hides (a spider's
leg behind its body comes out missing). At the concept gate a reviewer can now
ask for other views of a candidate (back, side, top): a job-level `views` task
draws them with FLUX.2 [klein] from the candidate, and jobs.concept_views keeps
them beside the candidates, any of which can then be meshed.

concept_views: {candidate path: [{"view", "path", "seed"}]}, cleared with
concept_paths whenever a new concept round starts.

Downgrade refuses while any views task exists.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision: str = "0009"
down_revision: str | None = "0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


OLD_STAGES = ("concept", "classify", "mesh", "normalize", "validate", "optimize", "catalog")
STAGES = ("concept", "classify", "views", "mesh", "normalize", "validate", "optimize", "catalog")


def _one_of(column: str, values: Sequence[str]) -> str:
    return f"{column} IN ({', '.join(f"'{v}'" for v in values)})"


def upgrade() -> None:
    op.drop_constraint("ck_tasks_stage", "tasks", type_="check")
    op.create_check_constraint("ck_tasks_stage", "tasks", _one_of("stage", STAGES))
    # views works on the job's candidates, before any part exists
    op.drop_constraint("ck_tasks_job_level_stages", "tasks", type_="check")
    op.create_check_constraint(
        "ck_tasks_job_level_stages", "tasks",
        "(stage IN ('concept', 'classify', 'views')) = (part_job_id IS NULL)",
    )
    op.add_column("jobs", sa.Column("concept_views", pg.JSONB()))
    op.create_check_constraint(
        "ck_jobs_concept_views_object", "jobs",
        "concept_views IS NULL OR jsonb_typeof(concept_views) = 'object'",
    )


def downgrade() -> None:
    conn = op.get_bind()
    views = conn.execute(sa.text("SELECT count(*) FROM tasks WHERE stage = 'views'")).scalar_one()
    if views:
        raise RuntimeError(f"cannot downgrade 0009: {views} views task(s) exist")
    op.drop_constraint("ck_jobs_concept_views_object", "jobs", type_="check")
    op.drop_column("jobs", "concept_views")
    op.drop_constraint("ck_tasks_job_level_stages", "tasks", type_="check")
    op.create_check_constraint(
        "ck_tasks_job_level_stages", "tasks", "(stage IN ('concept', 'classify')) = (part_job_id IS NULL)",
    )
    op.drop_constraint("ck_tasks_stage", "tasks", type_="check")
    op.create_check_constraint("ck_tasks_stage", "tasks", _one_of("stage", OLD_STAGES))
