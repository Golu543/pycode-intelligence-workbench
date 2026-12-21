"""add complete analysis snapshot to analysis_results

Revision ID: e210a6b9c4d1
Revises: 9a4e7c2b1d08
Create Date: 2026-12-16
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "e210a6b9c4d1"
down_revision: Union[str, Sequence[str], None] = "9a4e7c2b1d08"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add nullable storage for the complete versioned analysis snapshot."""
    op.add_column(
        "analysis_results",
        sa.Column("analysis_snapshot", sa.JSON(), nullable=True),
    )


def downgrade() -> None:
    """Remove complete analysis snapshot storage."""
    op.drop_column("analysis_results", "analysis_snapshot")
