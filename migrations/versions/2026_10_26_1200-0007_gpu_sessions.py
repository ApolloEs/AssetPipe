"""gpu sessions

Revision ID: 0007
Revises: 0006
Create Date: 2026-10-26 12:00:00

One row per GPU rental, written by the gpu-manager (decision 0007): what it
rented, from which offer, at what price, why, and how it ended. Step 3 adds
costs per asset on top of it.

state follows the rental: renting (asking vast.ai for the offer) -> booting
(a contract exists; the host starts, downloads the weights, loads the models)
-> ready -> releasing (destroyed, waiting to see it gone from the account)
-> ended. failed is an end too, from any state before ended.

At most one session is open (not ended or failed) at a time: the manager rents
one GPU, and a second open row would mean it lost track of one.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision: str = "0007"
down_revision: str | None = "0006"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


STATES = ("renting", "booting", "ready", "releasing", "ended", "failed")
OPEN_STATES = ("renting", "booting", "ready", "releasing")
# auto: the policy (demand reached GPU_BATCH_START); run_now and choose: the
# dashboard's buttons; adopted: found running on the account at startup
STARTED_BY = ("auto", "run_now", "choose", "adopted")

TZ = sa.DateTime(timezone=True)


def _one_of(column: str, values: Sequence[str]) -> str:
    return f"{column} IN ({', '.join(f"'{v}'" for v in values)})"


def upgrade() -> None:
    op.create_table(
        "gpu_sessions",
        sa.Column(
            "id", pg.UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("state", sa.Text(), nullable=False, server_default="renting"),
        sa.Column("started_by", sa.Text(), nullable=False),
        # vast.ai's ids: the offer asked for, and the instance (contract) it became
        sa.Column("offer_id", sa.BigInteger()),
        sa.Column("instance_id", sa.BigInteger()),
        sa.Column("gpu_name", sa.Text()),
        sa.Column("dph", sa.Numeric()),  # $/h as rented, GPU and disk
        sa.Column("host", sa.Text()),
        sa.Column("port", sa.Integer()),
        # What it is doing now, or why it ended: shown on the dashboard
        sa.Column("detail", sa.Text()),
        sa.Column("end_reason", sa.Text()),
        # Fast-path measures: create calls made, and how many found the offer gone
        sa.Column("create_attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("offers_gone", sa.Integer(), nullable=False, server_default="0"),
        # vast.ai credit when the session started and ended (step 3 checks costs against it)
        sa.Column("credit_before", sa.Numeric()),
        sa.Column("credit_after", sa.Numeric()),
        sa.Column("requested_at", TZ, nullable=False, server_default=sa.func.now()),
        sa.Column("contract_at", TZ),
        sa.Column("ready_at", TZ),
        # Last time a GPU task was queued or running: the idle clock starts here
        sa.Column("last_busy_at", TZ),
        sa.Column("ended_at", TZ),
        sa.Column("created_at", TZ, nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", TZ, nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint(_one_of("state", STATES), name="ck_gpu_sessions_state"),
        sa.CheckConstraint(_one_of("started_by", STARTED_BY), name="ck_gpu_sessions_started_by"),
        sa.CheckConstraint(
            "(state IN ('ended', 'failed')) = (ended_at IS NOT NULL)",
            name="ck_gpu_sessions_ended_iff_closed",
        ),
        sa.CheckConstraint(
            "state IN ('renting', 'failed') OR instance_id IS NOT NULL",
            name="ck_gpu_sessions_instance_once_contracted",
        ),
        sa.CheckConstraint(
            "create_attempts >= 0 AND offers_gone >= 0 AND offers_gone <= create_attempts",
            name="ck_gpu_sessions_attempts",
        ),
    )
    op.execute(
        "CREATE TRIGGER trg_gpu_sessions_updated_at BEFORE UPDATE ON gpu_sessions "
        "FOR EACH ROW EXECUTE FUNCTION set_updated_at()"
    )
    op.create_index(
        "uq_gpu_sessions_one_open",
        "gpu_sessions",
        [sa.text("(true)")],
        unique=True,
        postgresql_where=sa.text(_one_of("state", OPEN_STATES)),
    )
    op.create_index("ix_gpu_sessions_requested_at", "gpu_sessions", ["requested_at"])


def downgrade() -> None:
    conn = op.get_bind()
    sessions = conn.execute(sa.text("SELECT count(*) FROM gpu_sessions")).scalar_one()
    if sessions:
        raise RuntimeError(f"cannot downgrade 0007: {sessions} GPU session(s) are recorded")
    op.drop_table("gpu_sessions")
