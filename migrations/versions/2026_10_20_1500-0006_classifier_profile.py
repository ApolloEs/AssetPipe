"""classifier profile

Revision ID: 0006
Revises: 0005
Create Date: 2026-10-20 15:00:00

The profile now works like the mode: requested at submit (optional), suggested
by the classifier, confirmed at the concept gate. jobs.profile keeps its name
but now means the confirmed one, so every stage after the gate reads it as before.
Old rows already hold a profile, and it is copied into requested_profile.

The classifier runs as a job-level `classify` task beside `concept`.

Downgrade only works while no classify task and no job without a profile
exist. Otherwise it raises instead of inventing a profile.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


OLD_STAGES = ("concept", "mesh", "normalize", "validate", "optimize", "catalog")
STAGES = ("concept", "classify", "mesh", "normalize", "validate", "optimize", "catalog")


def _one_of(column: str, values: Sequence[str]) -> str:
    return f"{column} IN ({', '.join(f"'{v}'" for v in values)})"


def upgrade() -> None:
    op.add_column("jobs", sa.Column("requested_profile", sa.Text()))
    op.add_column("jobs", sa.Column("suggested_profile", sa.Text()))
    # One short sentence shown to the reviewer beside the suggestion
    op.add_column("jobs", sa.Column("suggestion_reason", sa.Text()))
    op.execute("UPDATE jobs SET requested_profile = profile")

    # profile = the confirmed profile, empty until the concept gate decides
    op.alter_column("jobs", "profile", nullable=True)
    # Every stage past the gate reads it, so it must be there by then
    op.create_check_constraint(
        "ck_jobs_profile_after_gate",
        "jobs",
        "status NOT IN ('IN_PROGRESS', 'DONE') OR profile IS NOT NULL",
    )
    # Beside ck_jobs_suggestion_iff_ok: an ok run suggests both a mode and a profile
    op.create_check_constraint(
        "ck_jobs_profile_suggestion_iff_ok",
        "jobs",
        "(suggested_profile IS NOT NULL) = (classifier_status = 'ok')",
    )

    op.drop_constraint("ck_tasks_stage", "tasks", type_="check")
    op.create_check_constraint("ck_tasks_stage", "tasks", _one_of("stage", STAGES))
    # classify reads only the prompt, so like concept it belongs to the job, not a part
    op.drop_constraint("ck_tasks_concept_is_job_level", "tasks", type_="check")
    op.create_check_constraint(
        "ck_tasks_job_level_stages",
        "tasks",
        "(stage IN ('concept', 'classify')) = (part_job_id IS NULL)",
    )


def downgrade() -> None:
    conn = op.get_bind()
    classify_tasks = conn.execute(
        sa.text("SELECT count(*) FROM tasks WHERE stage = 'classify'")
    ).scalar_one()
    unprofiled_jobs = conn.execute(
        sa.text("SELECT count(*) FROM jobs WHERE profile IS NULL")
    ).scalar_one()
    if classify_tasks or unprofiled_jobs:
        raise RuntimeError(
            f"cannot downgrade 0006: {classify_tasks} classify task(s) and "
            f"{unprofiled_jobs} job(s) without a confirmed profile exist"
        )

    op.drop_constraint("ck_tasks_job_level_stages", "tasks", type_="check")
    op.create_check_constraint(
        "ck_tasks_concept_is_job_level",
        "tasks",
        "(stage = 'concept') = (part_job_id IS NULL)",
    )
    op.drop_constraint("ck_tasks_stage", "tasks", type_="check")
    op.create_check_constraint("ck_tasks_stage", "tasks", _one_of("stage", OLD_STAGES))

    op.drop_constraint("ck_jobs_profile_after_gate", "jobs", type_="check")
    op.alter_column("jobs", "profile", nullable=False)
    # Dropping the columns drops ck_jobs_profile_suggestion_iff_ok as well
    op.drop_column("jobs", "suggestion_reason")
    op.drop_column("jobs", "suggested_profile")
    op.drop_column("jobs", "requested_profile")
