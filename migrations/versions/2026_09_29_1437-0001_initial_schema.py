"""initial schema

Revision ID: 0001
Revises: 
Create Date: 2026-09-29 14:37:01.199710

Phase 1 schema, See the assetpipe schema page for the diagram

Conventions: 
- Allowed values are text + named CHECK constraingts, NEVER postgres ENUMs
    so a later migration can drop and re-add a constraint by name
- No ON DELETE CASCADE: jobs and their history are never deleted
    and the default RESTRICT turns an accidental delete into an error
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


# Allowed values, in one place so the CHECKs below are readable
MODES = ("single", "kit")
JOB_STATUSES = ("QUEUED", "CONCEPT_REVIEW", "IN_PROGRESS", "DONE", "KILLED", "FAILED")
PART_STATUSES = (
    "GENERATING", "ASSET_REVIEW", "PROCESSING", "QUARANTINED", "CATALOGED", "REJECTED", "FAILED",
)
CLASSIFIER_STATUSES = ("not_run", "ok", "failed")
STAGES = ("concept", "mesh", "normalize", "validate", "optimize", "catalog")
TASK_STATUSES = ("queued", "leased", "succeeded", "dead")
WORKER_STATUSES = ("active", "stopped")
GATES = ("concept", "asset")
DECISIONS = ("accept", "reject", "regenerate", "kill")
SEVERITIES = ("hard", "warning")
COST_KINDS = ("gpu_seconds", "image_generation", "api_call")

TZ = sa.DateTime(timezone=True)


def _one_of(column: str, values: Sequence[str]) -> str:
    """SQL for `column IN ('a', 'b')`
    
    A NULL column passes: CHECK only rejects rows where the condition is false,
    and `NULL IN (...)` is NULL, not false.
    """
    return f"{column} IN ({', '.join(f"'{v}'" for v in values)})"

def _uuid_pk() -> sa.Column:
    return sa.Column(
        "id", pg.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()"),
    )

def _fk(column: str, target: str, table: str, *, nullable: bool = False) -> sa.Column:
    """A uuid fk named fk_<table>_<column>"""
    return sa.Column(
        column, pg.UUID(as_uuid=True),
        sa.ForeignKey(target, name=f"fk_{table}_{column}"),
        nullable = nullable,
    )

def _created_at() -> sa.Column:
    return sa.Column("created_at", TZ, nullable=False, server_default=sa.func.now())

def _updated_at() -> sa.Column:
    return sa.Column("updated_at", TZ, nullable=False, server_default=sa.func.now())


def upgrade() -> None:
    _create_updated_at_function()
    _create_queue_and_jobs()
    _create_records_and_kit()

def _create_updated_at_function() -> None:
    # One shared trigger function, each table with updated_at attaches it
    op.execute(
        """
        CREATE FUNCTION set_updated_at() RETURNS TRIGGER
        LANGUAGE plpgsql AS $$
        BEGIN
            NEW.updated_at := now();
            RETURN NEW;
        END;
        $$
        """
    )

def _attach_updated_at(table: str) -> None:
    op.execute(
        f"CREATE TRIGGER trg_{table}_updated_at BEFORE UPDATE ON {table} "
        f"FOR EACH ROW EXECUTE FUNCTION set_updated_at()"
    )

def _create_queue_and_jobs() -> None:
    op.create_table(
        "workers",
        sa.Column("id", sa.Text(), primary_key=True),
        sa.Column("hostname", sa.Text(), nullable=False),
        sa.Column("pid", sa.Integer(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False, server_default="active"),
        sa.Column("started_at", TZ, nullable=False, server_default=sa.func.now()),
        sa.Column("last_seen_at", TZ, nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(_one_of("status", WORKER_STATUSES), name="ck_workers_status"),
    )

    op.create_table(
        "jobs",
        _uuid_pk(),
        sa.Column("idempotency_key", sa.Text(), nullable=False),
        sa.Column("prompt", sa.Text(), nullable=False),
        sa.Column("profile", sa.Text(), nullable=False),
        sa.Column("declared_size_meters", sa.Double(), nullable=False),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("provider_model_version", sa.Text()),
        sa.Column("seed", sa.BigInteger(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False, server_default="QUEUED"),
        sa.Column("requested_mode", sa.Text(), nullable=False),
        sa.Column("classifier_status", sa.Text(), nullable=False, server_default="not_run"),
        sa.Column("suggested_mode", sa.Text()),
        sa.Column("classifier_version", sa.Text()),
        sa.Column("confirmed_mode", sa.Text()),
        sa.Column("promoted_to_kit_at", TZ),
        sa.Column("concept_paths", pg.JSONB()),
        sa.Column("selected_concept_path", sa.Text()),
        _created_at(),
        _updated_at(),
        sa.UniqueConstraint("idempotency_key", name="uq_jobs_idempotency_key"),
        sa.CheckConstraint("declared_size_meters > 0", name="ck_jobs_declared_size_positive"),
        sa.CheckConstraint(_one_of("status", JOB_STATUSES), name="ck_jobs_status"),
        sa.CheckConstraint(
            _one_of("requested_mode", (*MODES, "unspecified")), name="ck_jobs_requested_mode"
        ),
        sa.CheckConstraint(_one_of("suggested_mode", MODES), name="ck_jobs_suggested_mode"),
        sa.CheckConstraint(_one_of("confirmed_mode", MODES), name="ck_jobs_confirmed_mode"),
        sa.CheckConstraint(
            _one_of("classifier_status", CLASSIFIER_STATUSES), name="ck_jobs_classifier_status"
        ),
        # A suggestion always records which classifier made it
        sa.CheckConstraint(
            "suggested_mode IS NULL OR classifier_version IS NOT NULL",
            name="ck_jobs_suggestion_versioned",
        ),
        # ... And exists exactly when the classifier ran successfully
        sa.CheckConstraint(
            "(suggested_mode IS NOT NULL) = (classifier_status = 'ok')",
            name="ck_jobs_suggestion_iff_ok",
        ),
        # Only a confirmed single can be promoted to a kit
        sa.CheckConstraint(
            "promoted_to_kit_at IS NULL OR confirmed_mode = 'single'",
            name="ck_jobs_promotion_from_single",
        ),
    )
    _attach_updated_at("jobs")

    op.create_table(
        "part_jobs",
        _uuid_pk(),
        _fk("job_id", "jobs.id", "part_jobs"),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("status", sa.Text(), nullable=False, server_default="GENERATING"),
        sa.Column("source_image_path", sa.Text(), nullable=False),
        sa.Column("raw_mesh_path", sa.Text()),
        sa.Column("raw_tri_count", sa.Integer()),
        _created_at(),
        _updated_at(),
        # Also serves as the index for "parts of this job" lookups
        sa.UniqueConstraint("job_id", "ordinal", name="uq_part_jobs_job_id_ordinal"),
        sa.CheckConstraint(_one_of("status", PART_STATUSES), name="ck_part_jobs_status"),
    )
    _attach_updated_at("part_jobs")

    op.create_table(
        "tasks",
        _uuid_pk(),
        _fk("job_id", "jobs.id", "tasks"),
        _fk("part_job_id", "part_jobs.id", "tasks", nullable=True),
        sa.Column("stage", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False, server_default="queued"),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("max_attempts", sa.Integer(), nullable=False, server_default=sa.text("3")),
        sa.Column("run_after", TZ, nullable=False, server_default=sa.func.now()),
        # Lease Columns, written by queue only
        sa.Column(
            "lease_owner", sa.Text(), sa.ForeignKey("workers.id", name="fk_tasks_lease_owner"),
        ),
        sa.Column("lease_token", sa.BigInteger(), nullable=False, server_default=sa.text("0")),
        sa.Column("lease_expires_at", TZ),
        sa.Column("last_heartbeat_at", TZ),
        sa.Column("last_error", sa.Text()),
        _created_at(),
        sa.Column("finished_at", TZ),
        sa.CheckConstraint(_one_of("stage", STAGES), name="ck_tasks_stage"),
        sa.CheckConstraint(_one_of("status", TASK_STATUSES), name="ck_tasks_status"),
        sa.CheckConstraint(
            "attempts >= 0 AND max_attempts >= 1", 
            name="ck_tasks_attempts_valid",
        ),
        sa.CheckConstraint(
            "(stage = 'concept') = (part_job_id IS NULL)",
            name="ck_tasks_concept_is_job_level",
        ),
        sa.CheckConstraint(
            "(status = 'leased') = (lease_owner IS NOT NULL AND lease_expires_at IS NOT NULL)",
            name="ck_tasks_lease_iff_leased",
        ),
        sa.CheckConstraint(
            "(status IN ('succeeded', 'dead')) = (finished_at IS NOT NULL)",
            name="ck_tasks_finished_iff_terminal",
        ),
    )

    # The claim query reads only queued rows, the sweeper reads only leased ones
    # Partial indexes hold just those rows so they stay small forever
    op.create_index(
        "ix_tasks_claimable", "tasks", ["run_after"],
        postgresql_where=sa.text("status = 'queued'"),
    )
    op.create_index(
        "ix_tasks_lease_expiry", "tasks", ["lease_expires_at"],
        postgresql_where=sa.text("status = 'leased'"),
    )
    # Postgres doesnt index fks automatically
    op.create_index("ix_tasks_job_id", "tasks", ["job_id"])
    op.create_index("ix_tasks_part_job_id", "tasks", ["part_job_id"])

def _create_records_and_kit() -> None:
    op.create_table(
        "gate_decisions",
        _uuid_pk(),
        _fk("job_id", "jobs.id", "gate_decisions"),
        _fk("part_job_id", "part_jobs.id", "gate_decisions", nullable=True),
        sa.Column("gate", sa.Text(), nullable=False),
        sa.Column("decision", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text()),
        sa.Column("confirmed_mode", sa.Text()),
        sa.Column("decided_by", sa.Text(), nullable=False),
        sa.Column("decided_at", TZ, nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(_one_of("gate", GATES), name="ck_gate_decisions_gate"),
        sa.CheckConstraint(_one_of("decision", DECISIONS), name="ck_gate_decisions_decision"),
        sa.CheckConstraint(
            _one_of("confirmed_mode", MODES), name="ck_gate_decisions_confirmed_mode"
        ),
        sa.CheckConstraint(
            "(gate = 'concept') = (part_job_id IS NULL)",
            name="ck_gate_decisions_concept_is_job_level"
        ),
        # Explicit IS NOT NULL: btrim(NULL) '' is NULL, which CHECK would let through
        sa.CheckConstraint(
            "decision = 'accept' OR (reason IS NOT NULL AND btrim(reason) <> '')",
            name="ck_gate_decisions_reason_required",
        ),
        # Mode is confirmed exactly once with the concept-gate accept
        sa.CheckConstraint(
            "(gate = 'concept' AND decision = 'accept') = (confirmed_mode IS NOT NULL)",
            name="ck_gate_decisions_mode_on_concept_accept",
        )
    )
    op.create_index("ix_gate_decisions_job_id", "gate_decisions", ["job_id"])
    op.create_index("ix_gate_decisions_part_job_id", "gate_decisions", ["part_job_id"])

    op.create_table(
        "validation_results",
        _uuid_pk(),
        _fk("part_job_id", "part_jobs.id", "validation_results"),
        _fk("task_id", "tasks.id", "validation_results"),
        sa.Column("clause", sa.Text(), nullable=False),
        sa.Column("severity", sa.Text(), nullable=False),
        sa.Column("passed", sa.Boolean(), nullable=False),
        sa.Column("detail", pg.JSONB()),
        sa.Column("profile", sa.Text(), nullable=False),
        sa.Column("contract_version", sa.Text(), nullable=False),
        _created_at(),
        # One verdict per clause per run, also indexes lookups by task
        sa.UniqueConstraint("task_id", "clause", name="uq_validation_results_task_id_clause"),
        sa.CheckConstraint(
            _one_of("severity", SEVERITIES), name="ck_validation_results_severity"
        ),
    )
    op.create_index(
        "ix_validation_results_part_job_id", "validation_results", ["part_job_id"]
    )

    op.create_table(
        "cost_events",
        _uuid_pk(),
        _fk("job_id", "jobs.id", "cost_events"),
        _fk("part_job_id", "part_jobs.id", "cost_events", nullable=True),
        _fk("task_id", "tasks.id", "cost_events", nullable=True),
        sa.Column("provider", sa.Text(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("quantity", sa.Numeric(), nullable=False),
        sa.Column("cost_usd", sa.Numeric()),
        _created_at(),
        sa.CheckConstraint(_one_of("kind", COST_KINDS), name="ck_cost_events_kind"),
        sa.CheckConstraint("quantity >= 0", name="ck_cost_events_quantity_non_negative"),
        sa.CheckConstraint(
            "cost_usd IS NULL OR cost_usd >= 0", name="ck_cost_events_cost_non_negative"
        ),
    )
    op.create_index("ix_cost_events_job_id", "cost_events", ["job_id"])

    op.create_table(
        "assets",
        _uuid_pk(),
        _fk("part_job_id", "part_jobs.id", "assets"),
        sa.Column("glb_path", sa.Text(), nullable=False),
        sa.Column("fbx_path", sa.Text()),
        sa.Column("thumbnail_path", sa.Text()),
        sa.Column("tris_before", sa.Integer(), nullable=False),
        sa.Column("tris_after", sa.Integer(), nullable=False),
        sa.Column("bytes_before", sa.BigInteger(), nullable=False),
        sa.Column("bytes_after", sa.BigInteger(), nullable=False),
        sa.Column("output_licence", sa.Text(), nullable=False),
        _created_at(),
        sa.UniqueConstraint("part_job_id", name="uq_assets_part_job_id"),
        sa.CheckConstraint(
            "tris_before >= 0 AND tris_after >= 0 AND bytes_before >= 0 AND bytes_after >= 0",
            name="ck_assets_counts_non_negative",
        ),
    )

    # Kit mode (phase 3). Created now so it never has to be retrofitted
    # Nothing reads or write it yet
    op.create_table(
        "kit_manifests",
        _uuid_pk(),
        _fk("job_id", "jobs.id", "kit_manifests"),
        sa.Column("manifest", pg.JSONB(), nullable=False),
        _created_at(),
        sa.UniqueConstraint("job_id", name="uq_kit_manifests_job_id")
    )

def downgrade() -> None:
    # Reverse of upgrade(): every table is dropped before the tables it references
    # Dropping a table also drops its indexes, constraints and triggers
    # So only the tables and the function need naming
    for table in (
        "kit_manifests", "assets", "cost_events", "validation_results",
        "gate_decisions", "tasks", "part_jobs", "jobs", "workers"
    ):
        op.drop_table(table)

    # LAST: the triggers on jobs and part_jobs depended on it
    op.execute("DROP FUNCTION set_updated_at()")