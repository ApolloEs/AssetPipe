"""cost detail

Revision ID: 0010
Revises: 0009
Create Date: 2026-10-29 12:00:00

Step 3 puts dollars on every cost event when it is written, so an asset's cost
can be shown. Two columns make a dollar figure checkable afterwards:

- gpu_session_id: the rental a GPU event ran on. Its $/h priced the event, and
  the session's own charge (vast.ai's credit before and after) is what the
  session's overhead (boot, idle, data, storage) is worked out from, shared
  among the jobs it served by their GPU-seconds when a page is shown.
- detail: what the price was made of. {"dph": ...} for GPU time; the tokens,
  the model and its rates for an API call.

Backfill: a GPU provider's mesh GPU-seconds written while a session was open
(contract to end) ran on it, so they get that session and their dollars; the
fixture's are free. Concept GPU time was never recorded before this, so older
jobs stay partial. The GPU providers are spelled out, as a migration must not
follow later code.

Downgrade drops both columns. The backfilled cost_usd stays: it is true either way.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision: str = "0010"
down_revision: str | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "cost_events",
        sa.Column(
            "gpu_session_id", pg.UUID(as_uuid=True),
            sa.ForeignKey("gpu_sessions.id", name="fk_cost_events_gpu_session_id"),
        ),
    )
    op.add_column("cost_events", sa.Column("detail", pg.JSONB()))
    op.create_check_constraint(
        "ck_cost_events_detail_object", "cost_events",
        "detail IS NULL OR jsonb_typeof(detail) = 'object'",
    )
    op.create_index("ix_cost_events_gpu_session_id", "cost_events", ["gpu_session_id"])
    op.execute(
        """
        UPDATE cost_events c SET
            gpu_session_id = s.id,
            cost_usd = c.quantity * s.dph / 3600,
            detail = jsonb_build_object('dph', s.dph)
        FROM gpu_sessions s
        WHERE c.kind = 'gpu_seconds' AND c.provider = ANY(ARRAY['trellis2'])
          AND c.gpu_session_id IS NULL
          AND s.contract_at IS NOT NULL AND s.dph IS NOT NULL
          AND c.created_at >= s.contract_at
          AND c.created_at <= coalesce(s.ended_at, now())
        """
    )
    # A provider that runs here (the fixture) costs nothing: known, not unpriced
    op.execute(
        "UPDATE cost_events SET cost_usd = 0 "
        "WHERE kind = 'gpu_seconds' AND cost_usd IS NULL AND NOT provider = ANY(ARRAY['trellis2'])"
    )


def downgrade() -> None:
    op.drop_index("ix_cost_events_gpu_session_id", "cost_events")
    op.drop_constraint("ck_cost_events_detail_object", "cost_events", type_="check")
    op.drop_column("cost_events", "detail")
    op.drop_column("cost_events", "gpu_session_id")
