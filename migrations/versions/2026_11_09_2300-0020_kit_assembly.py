"""kit assembly

Revision ID: 0020
Revises: 0019
Create Date: 2026-11-09 23:00:00

Step 10, chunk 4: the kit gate. kit_manifests already holds the assembled
kit.glb, its turntable and kit.json (0017). It now also keeps how the parts
were laid out (placed by the plan, or lined up), and the kit's own contract
clauses with the contract version that judged them: K4 (matching texel
density) and K5 (every planned part shipped). All three are NULL until the
kit is assembled, and set together.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision: str = "0020"
down_revision: str | None = "0019"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("kit_manifests", sa.Column("layout", sa.Text()))
    op.add_column("kit_manifests", sa.Column("checks", pg.JSONB()))
    op.add_column("kit_manifests", sa.Column("contract_version", sa.Text()))
    op.create_check_constraint("ck_kit_manifests_layout", "kit_manifests",
                               "layout IS NULL OR layout IN ('placed', 'line')")
    op.create_check_constraint("ck_kit_manifests_checks_array", "kit_manifests",
                               "checks IS NULL OR jsonb_typeof(checks) = 'array'")
    op.create_check_constraint(
        "ck_kit_manifests_assembled_together", "kit_manifests",
        "(assembled_glb_path IS NULL) = (layout IS NULL) AND (layout IS NULL) = (checks IS NULL) "
        "AND (checks IS NULL) = (contract_version IS NULL)",
    )


def downgrade() -> None:
    op.drop_constraint("ck_kit_manifests_assembled_together", "kit_manifests", type_="check")
    op.drop_constraint("ck_kit_manifests_checks_array", "kit_manifests", type_="check")
    op.drop_constraint("ck_kit_manifests_layout", "kit_manifests", type_="check")
    for column in ("contract_version", "checks", "layout"):
        op.drop_column("kit_manifests", column)
