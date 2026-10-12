"""gate decision subject

Revision ID: 0002
Revises: 0001
Create Date: 2026-10-12 13:42:58.219715

gate_decisions.subject records what the reviewer was shown when deciding the prompt and candidates set
at the concept gate & the raw mesh at the assets gate. Without it a regenerate erases the records of what was turned down

NOT NULL with no default-> adding it fails if gate_decisions already has rows, deliberate.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql as pg

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

def upgrade() -> None:
    op.add_column("gate_decisions", sa.Column("subject", pg.JSONB(), nullable=False))

    op.create_check_constraint(
        "ck_gate_decisions_subject_object",
        "gate_decisions",
        "jsonb_typeof(subject) = 'object'",
    )
    
    # What each gate must record -> returns NULL for a missing key
    # "IS NOT NULL" means the key is present (a JSON null still counts)
    op.create_check_constraint(
        "ck_gate_decisions_subject_shape",
        "gate_decisions",
        # IS TRUE: a missing key makes the comparison null, which CHECK would let through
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

    # A concept gate accept names Exactly One chosen image
    op.create_check_constraint(
        "ck_gate_decisions_concept_chosen",
        "gate_decisions",
        "gate <> 'concept' OR "
        "((decision = 'accept') = (jsonb_typeof(subject -> 'chosen') = 'string'))",
    )

def downgrade() -> None:
    # Dropping the column drops the three constraints as well
    op.drop_column("gate_decisions", "subject") 
    
