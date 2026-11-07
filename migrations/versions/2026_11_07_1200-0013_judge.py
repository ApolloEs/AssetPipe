"""judge

Revision ID: 0013
Revises: 0012
Create Date: 2026-11-07 12:00:00

Step 6 puts a model judge at both gates (decision 0012):

- jobs.gate_mode: manual (a person decides, as before), suggest (the judge
  pre-selects, a person confirms) or auto (the judge decides when confident
  and unflagged). Existing jobs are manual.
- part_jobs.preview_paths: four rendered views of the raw mesh (front, right,
  back, left), for the asset gate and its judge. Cleared with the raw mesh.
- tasks: two new stages. preview works on a part. judge works on the job at
  the concept gate and on a part at the asset gate, so it is the one stage
  allowed either way.
- judgements: one row per judge call. What it was shown is identified by
  round_key (the round's candidates, or the raw mesh), so a judgement is never
  applied to a later round. What it answered, what it cost, and what happened
  to it (outcome): suggested, waiting (waiting_reason says why: low
  confidence, a flag, the regenerate cap, a failed call), applied or
  timeout_applied (gate_decision_id is the decision it made), or stale.

Downgrade refuses while any preview or judge task exists.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision: str = "0013"
down_revision: str | None = "0012"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

TZ = sa.DateTime(timezone=True)
OLD_STAGES = ("concept", "classify", "views", "mesh", "normalize", "validate", "optimize", "catalog")
STAGES = ("concept", "classify", "views", "mesh", "preview", "judge", "normalize", "validate", "optimize",
          "catalog")
GATE_MODES = ("manual", "suggest", "auto")
JUDGE_DECISIONS = ("accept", "edit", "regenerate")
OUTCOMES = ("suggested", "waiting", "applied", "timeout_applied", "stale")


def _one_of(column: str, values: Sequence[str]) -> str:
    return f"{column} IN ({', '.join(f"'{v}'" for v in values)})"


def _fk(column: str, target: str, *, nullable: bool = False) -> sa.Column:
    return sa.Column(column, pg.UUID(as_uuid=True), sa.ForeignKey(target, name=f"fk_judgements_{column}"),
                     nullable=nullable)


def upgrade() -> None:
    op.drop_constraint("ck_tasks_stage", "tasks", type_="check")
    op.create_check_constraint("ck_tasks_stage", "tasks", _one_of("stage", STAGES))
    op.drop_constraint("ck_tasks_job_level_stages", "tasks", type_="check")
    op.create_check_constraint(
        "ck_tasks_job_level_stages", "tasks",
        "stage = 'judge' OR (stage IN ('concept', 'classify', 'views')) = (part_job_id IS NULL)",
    )

    op.add_column("jobs", sa.Column("gate_mode", sa.Text(), nullable=False, server_default="manual"))
    op.create_check_constraint("ck_jobs_gate_mode", "jobs", _one_of("gate_mode", GATE_MODES))

    op.add_column("part_jobs", sa.Column("preview_paths", pg.JSONB()))
    op.create_check_constraint(
        "ck_part_jobs_preview_paths_array", "part_jobs",
        "preview_paths IS NULL OR jsonb_typeof(preview_paths) = 'array'",
    )

    op.create_table(
        "judgements",
        sa.Column("id", pg.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        _fk("job_id", "jobs.id"),
        _fk("part_job_id", "part_jobs.id", nullable=True),
        _fk("task_id", "tasks.id", nullable=True),
        sa.Column("gate", sa.Text(), nullable=False),
        sa.Column("version", sa.Text(), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("round_key", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("error", sa.Text()),
        sa.Column("decision", sa.Text()),
        sa.Column("chosen", sa.Text()),
        sa.Column("instruction", sa.Text()),
        sa.Column("scores", pg.JSONB()),
        sa.Column("confidence", sa.Float()),
        sa.Column("flags", pg.JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("reason", sa.Text()),
        sa.Column("outcome", sa.Text(), nullable=False),
        sa.Column("waiting_reason", sa.Text()),
        _fk("gate_decision_id", "gate_decisions.id", nullable=True),
        sa.Column("input_tokens", sa.Integer()),
        sa.Column("output_tokens", sa.Integer()),
        sa.Column("cost_usd", sa.Numeric()),
        sa.Column("created_at", TZ, nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", TZ, nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("gate IN ('concept', 'asset')", name="ck_judgements_gate"),
        sa.CheckConstraint("(gate = 'concept') = (part_job_id IS NULL)", name="ck_judgements_concept_is_job_level"),
        sa.CheckConstraint("status IN ('ok', 'failed')", name="ck_judgements_status"),
        sa.CheckConstraint("(status = 'ok') = (decision IS NOT NULL)", name="ck_judgements_ok_has_decision"),
        sa.CheckConstraint("(status = 'failed') = (error IS NOT NULL)", name="ck_judgements_failed_has_error"),
        sa.CheckConstraint(_one_of("decision", JUDGE_DECISIONS), name="ck_judgements_decision"),
        sa.CheckConstraint("confidence IS NULL OR confidence BETWEEN 0 AND 1", name="ck_judgements_confidence"),
        sa.CheckConstraint("jsonb_typeof(flags) = 'array'", name="ck_judgements_flags_array"),
        sa.CheckConstraint(_one_of("outcome", OUTCOMES), name="ck_judgements_outcome"),
        sa.CheckConstraint(
            "(outcome IN ('applied', 'timeout_applied')) = (gate_decision_id IS NOT NULL)",
            name="ck_judgements_applied_has_decision",
        ),
        sa.CheckConstraint("(outcome = 'waiting') = (waiting_reason IS NOT NULL)",
                           name="ck_judgements_waiting_has_reason"),
        sa.CheckConstraint("cost_usd IS NULL OR cost_usd >= 0", name="ck_judgements_cost_non_negative"),
    )
    op.create_index("ix_judgements_job_id", "judgements", ["job_id"])
    op.create_index("ix_judgements_part_job_id", "judgements", ["part_job_id"])


def downgrade() -> None:
    conn = op.get_bind()
    tasks = conn.execute(sa.text("SELECT count(*) FROM tasks WHERE stage IN ('preview', 'judge')")).scalar_one()
    if tasks:
        raise RuntimeError(f"cannot downgrade 0013: {tasks} preview or judge task(s) exist")
    op.drop_index("ix_judgements_part_job_id", "judgements")
    op.drop_index("ix_judgements_job_id", "judgements")
    op.drop_table("judgements")
    op.drop_constraint("ck_part_jobs_preview_paths_array", "part_jobs", type_="check")
    op.drop_column("part_jobs", "preview_paths")
    op.drop_constraint("ck_jobs_gate_mode", "jobs", type_="check")
    op.drop_column("jobs", "gate_mode")
    op.drop_constraint("ck_tasks_job_level_stages", "tasks", type_="check")
    op.create_check_constraint(
        "ck_tasks_job_level_stages", "tasks",
        "(stage IN ('concept', 'classify', 'views')) = (part_job_id IS NULL)",
    )
    op.drop_constraint("ck_tasks_stage", "tasks", type_="check")
    op.create_check_constraint("ck_tasks_stage", "tasks", _one_of("stage", OLD_STAGES))
