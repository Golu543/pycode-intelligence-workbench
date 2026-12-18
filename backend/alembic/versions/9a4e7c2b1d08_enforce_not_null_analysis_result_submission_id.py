"""enforce not null on analysis_results.submission_id

Every analysis result must reference an existing ``code_submissions`` row so
SQL ownership checks through ``CodeSubmission.user_id`` remain complete and
consistent between the ORM model and database schema.

Before altering ``analysis_results.submission_id`` to ``NOT NULL``, this
migration checks for:

* Rows with ``submission_id IS NULL``.
* Rows with a dangling ``submission_id`` pointing to a missing submission.

If any invalid rows exist, the migration aborts with an error reporting the
disjoint counts, the total affected count, and the SQL query to inspect them.
Affected records are never deleted, reassigned, or repaired automatically; they
must be resolved through an explicit, approved recovery process.

Revision ID: 9a4e7c2b1d08
Revises: 5f3c9a1d7e42
Create Date: 2026-12-17 09:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '9a4e7c2b1d08'
down_revision: Union[str, Sequence[str], None] = '5f3c9a1d7e42'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


_INSPECT_INVALID_RESULTS_SQL = (
    "SELECT ar.id, ar.submission_id, ar.created_at\n"
    "FROM analysis_results ar\n"
    "LEFT JOIN code_submissions cs ON cs.id = ar.submission_id\n"
    "WHERE ar.submission_id IS NULL OR cs.id IS NULL;"
)


def upgrade() -> None:
    """Enforce NOT NULL on analysis_results.submission_id after integrity checks."""
    conn = op.get_bind()

    null_count = conn.execute(
        sa.text("SELECT COUNT(*) FROM analysis_results WHERE submission_id IS NULL")
    ).scalar_one()

    dangling_count = conn.execute(
        sa.text(
            "SELECT COUNT(*) FROM analysis_results ar "
            "WHERE ar.submission_id IS NOT NULL "
            "AND NOT EXISTS ("
            "SELECT 1 FROM code_submissions cs WHERE cs.id = ar.submission_id"
            ")"
        )
    ).scalar_one()

    # The two predicates above are mutually exclusive, so summing does not double-count.
    total_invalid = null_count + dangling_count

    if total_invalid > 0:
        raise RuntimeError(
            "Cannot enforce NOT NULL on analysis_results.submission_id: "
            f"found {total_invalid} invalid record(s) "
            f"({null_count} with submission_id IS NULL, "
            f"{dangling_count} with submission_id referencing a missing code_submissions row). "
            "No records were deleted, reassigned, or repaired automatically. "
            "These records must be resolved through an explicit, approved recovery process "
            "before re-running this migration.\n"
            "Inspect affected records with:\n"
            f"{_INSPECT_INVALID_RESULTS_SQL}"
        )

    with op.batch_alter_table('analysis_results') as batch_op:
        batch_op.alter_column(
            'submission_id',
            existing_type=sa.String(length=36),
            nullable=False,
        )


def downgrade() -> None:
    """Restore nullable submission_id on analysis_results."""
    with op.batch_alter_table('analysis_results') as batch_op:
        batch_op.alter_column(
            'submission_id',
            existing_type=sa.String(length=36),
            nullable=True,
        )
