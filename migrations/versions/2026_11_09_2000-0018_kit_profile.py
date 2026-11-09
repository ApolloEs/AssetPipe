"""kit profile

Revision ID: 0018
Revises: 0017
Create Date: 2026-11-09 20:00:00

Step 10, chunk 2: a kit's parts start when its plan is accepted, and each
part has its own profile. The job's is only a default, and may be empty, so
ck_jobs_profile_after_gate (0006) no longer applies to a kit: its parts carry
theirs (ck_part_jobs_kit_part_complete, 0017).

Downgrade refuses while a kit in progress has no profile of its own.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0018"
down_revision: str | None = "0017"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_constraint("ck_jobs_profile_after_gate", "jobs", type_="check")
    op.create_check_constraint(
        "ck_jobs_profile_after_gate", "jobs",
        "status NOT IN ('IN_PROGRESS', 'DONE') OR profile IS NOT NULL OR confirmed_mode = 'kit'",
    )


def downgrade() -> None:
    unprofiled = op.get_bind().execute(sa.text(
        "SELECT count(*) FROM jobs WHERE status IN ('IN_PROGRESS', 'DONE') AND profile IS NULL"
    )).scalar_one()
    if unprofiled:
        raise RuntimeError(f"cannot downgrade 0018: {unprofiled} kit(s) in progress have no job profile")
    op.drop_constraint("ck_jobs_profile_after_gate", "jobs", type_="check")
    op.create_check_constraint(
        "ck_jobs_profile_after_gate", "jobs", "status NOT IN ('IN_PROGRESS', 'DONE') OR profile IS NOT NULL",
    )
