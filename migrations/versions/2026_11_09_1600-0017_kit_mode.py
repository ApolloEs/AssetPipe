"""kit mode

Revision ID: 0017
Revises: 0016
Create Date: 2026-11-09 16:00:00

Step 10 makes a job with many parts real. A single stays a kit of one: its one
part leaves the new columns NULL, meaning "the job's".

- jobs.status gains PLANNING (the planner is drafting the parts), PLAN_REVIEW
  (the plan gate) and KIT_REVIEW (the whole-kit gate).
- part_jobs gets what a kit part has of its own: prompt, declared_size_meters,
  profile, seed, concept_paths, concept_views, and kit_part (its key, pivot and
  box from the plan). Its status gains CONCEPT_REVIEW.
  source_image_path may be NULL for a kit part, until its concept is accepted.
- tasks: kit_plan and kit_assemble work on the job; concept and views may now
  work on the job or on a part, like judge.
- gate_decisions: gates plan and kit, both job-level, each recording what it
  decided on. A concept decision may name a part; mode is confirmed only by the
  job's own concept accept.
- judgements: a concept judgement may name a part.
- kit_manifests: who drafted the plan, why a draft failed, and what the kit
  shipped. Created empty in 0001 for this.

Downgrade refuses while anything kit-shaped exists.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision: str = "0017"
down_revision: str | None = "0016"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TZ = sa.DateTime(timezone=True)

OLD_JOB_STATUSES = ("QUEUED", "CONCEPT_REVIEW", "IN_PROGRESS", "DONE", "KILLED", "FAILED")
JOB_STATUSES = ("QUEUED", "CONCEPT_REVIEW", "PLANNING", "PLAN_REVIEW", "IN_PROGRESS", "KIT_REVIEW",
                "DONE", "KILLED", "FAILED")
OLD_PART_STATUSES = ("GENERATING", "ASSET_REVIEW", "PROCESSING", "QUARANTINED", "CATALOGED", "REJECTED",
                     "FAILED", "KILLED")
PART_STATUSES = ("CONCEPT_REVIEW", *OLD_PART_STATUSES)
OLD_STAGES = ("concept", "classify", "views", "mesh", "preview", "judge", "normalize", "validate", "optimize",
              "catalog")
STAGES = (*OLD_STAGES, "kit_plan", "kit_assemble")
OLD_GATES = ("concept", "asset")
GATES = (*OLD_GATES, "plan", "kit")


def _one_of(column: str, values: Sequence[str]) -> str:
    return f"{column} IN ({', '.join(f"'{v}'" for v in values)})"


def _replace(name: str, table: str, condition: str, old: str | None = None) -> None:
    op.drop_constraint(old or name, table, type_="check")
    op.create_check_constraint(name, table, condition)


def upgrade() -> None:
    _replace("ck_jobs_status", "jobs", _one_of("status", JOB_STATUSES))

    op.add_column("part_jobs", sa.Column("prompt", sa.Text()))
    op.add_column("part_jobs", sa.Column("declared_size_meters", sa.Double()))
    op.add_column("part_jobs", sa.Column("profile", sa.Text()))
    op.add_column("part_jobs", sa.Column("seed", sa.BigInteger()))
    op.add_column("part_jobs", sa.Column("concept_paths", pg.JSONB()))
    op.add_column("part_jobs", sa.Column("concept_views", pg.JSONB()))
    op.add_column("part_jobs", sa.Column("kit_part", pg.JSONB()))
    op.alter_column("part_jobs", "source_image_path", existing_type=sa.Text(), nullable=True)
    _replace("ck_part_jobs_status", "part_jobs", _one_of("status", PART_STATUSES))
    op.create_check_constraint("ck_part_jobs_size_positive", "part_jobs",
                               "declared_size_meters IS NULL OR declared_size_meters > 0")
    op.create_check_constraint("ck_part_jobs_concept_paths_array", "part_jobs",
                               "concept_paths IS NULL OR jsonb_typeof(concept_paths) = 'array'")
    op.create_check_constraint("ck_part_jobs_concept_views_object", "part_jobs",
                               "concept_views IS NULL OR jsonb_typeof(concept_views) = 'object'")
    # A kit part always has its own facts; only a kit part may start without an image
    op.create_check_constraint(
        "ck_part_jobs_kit_part_complete", "part_jobs",
        "kit_part IS NULL OR (jsonb_typeof(kit_part) = 'object' AND prompt IS NOT NULL "
        "AND declared_size_meters IS NOT NULL AND profile IS NOT NULL AND seed IS NOT NULL)",
    )
    op.create_check_constraint("ck_part_jobs_image_unless_kit", "part_jobs",
                               "source_image_path IS NOT NULL OR kit_part IS NOT NULL")

    _replace("ck_tasks_stage", "tasks", _one_of("stage", STAGES))
    _replace(
        "ck_tasks_job_level_stages", "tasks",
        "stage IN ('judge', 'concept', 'views') "
        "OR (stage IN ('classify', 'kit_plan', 'kit_assemble')) = (part_job_id IS NULL)",
    )

    _replace("ck_gate_decisions_gate", "gate_decisions", _one_of("gate", GATES))
    _replace(
        "ck_gate_decisions_part_by_gate", "gate_decisions",
        "CASE gate WHEN 'asset' THEN part_job_id IS NOT NULL WHEN 'concept' THEN TRUE "
        "ELSE part_job_id IS NULL END",
        old="ck_gate_decisions_concept_is_job_level",
    )
    _replace(
        "ck_gate_decisions_mode_on_concept_accept", "gate_decisions",
        "(gate = 'concept' AND decision = 'accept' AND part_job_id IS NULL) = (confirmed_mode IS NOT NULL)",
    )
    _replace(
        "ck_gate_decisions_subject_shape", "gate_decisions",
        """
        (CASE gate
            WHEN 'concept' THEN
                (subject -> 'prompt') IS NOT NULL
                AND jsonb_typeof(subject -> 'candidates') = 'array'
                AND (subject -> 'chosen') IS NOT NULL
            WHEN 'asset' THEN
                jsonb_typeof(subject -> 'raw_mesh') = 'string'
            WHEN 'plan' THEN
                jsonb_typeof(subject -> 'plan') = 'object'
            WHEN 'kit' THEN
                jsonb_typeof(subject -> 'kit') = 'object'
        END) IS TRUE
        """,
    )

    _replace("ck_judgements_asset_names_part", "judgements", "gate = 'concept' OR part_job_id IS NOT NULL",
             old="ck_judgements_concept_is_job_level")

    op.add_column("kit_manifests", sa.Column("planner_version", sa.Text()))
    op.add_column("kit_manifests", sa.Column("plan_error", sa.Text()))
    op.add_column("kit_manifests", sa.Column("assembled_glb_path", sa.Text()))
    op.add_column("kit_manifests", sa.Column("thumbnail_path", sa.Text()))
    op.add_column("kit_manifests", sa.Column("manifest_path", sa.Text()))
    op.add_column("kit_manifests", sa.Column("updated_at", TZ, nullable=False, server_default=sa.func.now()))
    op.create_check_constraint("ck_kit_manifests_object", "kit_manifests", "jsonb_typeof(manifest) = 'object'")
    op.execute("CREATE TRIGGER trg_kit_manifests_updated_at BEFORE UPDATE ON kit_manifests "
               "FOR EACH ROW EXECUTE FUNCTION set_updated_at()")


def downgrade() -> None:
    conn = op.get_bind()
    in_use = conn.execute(
        sa.text(
            """
            SELECT (SELECT count(*) FROM jobs WHERE status IN ('PLANNING', 'PLAN_REVIEW', 'KIT_REVIEW'))
                 + (SELECT count(*) FROM part_jobs WHERE kit_part IS NOT NULL)
                 + (SELECT count(*) FROM tasks WHERE stage IN ('kit_plan', 'kit_assemble')
                        OR (stage IN ('concept', 'views') AND part_job_id IS NOT NULL))
                 + (SELECT count(*) FROM gate_decisions
                    WHERE gate IN ('plan', 'kit') OR (gate = 'concept' AND part_job_id IS NOT NULL))
                 + (SELECT count(*) FROM judgements WHERE gate = 'concept' AND part_job_id IS NOT NULL)
                 + (SELECT count(*) FROM kit_manifests)
            """
        )
    ).scalar_one()
    if in_use:
        raise RuntimeError(f"cannot downgrade 0017: {in_use} kit row(s) exist")

    op.execute("DROP TRIGGER trg_kit_manifests_updated_at ON kit_manifests")
    op.drop_constraint("ck_kit_manifests_object", "kit_manifests", type_="check")
    for column in ("updated_at", "manifest_path", "thumbnail_path", "assembled_glb_path", "plan_error",
                   "planner_version"):
        op.drop_column("kit_manifests", column)

    _replace("ck_judgements_concept_is_job_level", "judgements", "(gate = 'concept') = (part_job_id IS NULL)",
             old="ck_judgements_asset_names_part")

    _replace(
        "ck_gate_decisions_subject_shape", "gate_decisions",
        """
        (CASE gate
            WHEN 'concept' THEN
                (subject -> 'prompt') IS NOT NULL
                AND jsonb_typeof(subject -> 'candidates') = 'array'
                AND (subject -> 'chosen') IS NOT NULL
            WHEN 'asset' THEN
                jsonb_typeof(subject -> 'raw_mesh') = 'string'
        END) IS TRUE
        """,
    )
    _replace(
        "ck_gate_decisions_mode_on_concept_accept", "gate_decisions",
        "(gate = 'concept' AND decision = 'accept') = (confirmed_mode IS NOT NULL)",
    )
    _replace("ck_gate_decisions_concept_is_job_level", "gate_decisions", "(gate = 'concept') = (part_job_id IS NULL)",
             old="ck_gate_decisions_part_by_gate")
    _replace("ck_gate_decisions_gate", "gate_decisions", _one_of("gate", OLD_GATES))

    _replace(
        "ck_tasks_job_level_stages", "tasks",
        "stage = 'judge' OR (stage IN ('concept', 'classify', 'views')) = (part_job_id IS NULL)",
    )
    _replace("ck_tasks_stage", "tasks", _one_of("stage", OLD_STAGES))

    op.drop_constraint("ck_part_jobs_image_unless_kit", "part_jobs", type_="check")
    op.drop_constraint("ck_part_jobs_kit_part_complete", "part_jobs", type_="check")
    op.drop_constraint("ck_part_jobs_concept_views_object", "part_jobs", type_="check")
    op.drop_constraint("ck_part_jobs_concept_paths_array", "part_jobs", type_="check")
    op.drop_constraint("ck_part_jobs_size_positive", "part_jobs", type_="check")
    _replace("ck_part_jobs_status", "part_jobs", _one_of("status", OLD_PART_STATUSES))
    op.alter_column("part_jobs", "source_image_path", existing_type=sa.Text(), nullable=False)
    for column in ("kit_part", "concept_views", "concept_paths", "seed", "profile", "declared_size_meters", "prompt"):
        op.drop_column("part_jobs", column)

    _replace("ck_jobs_status", "jobs", _one_of("status", OLD_JOB_STATUSES))
