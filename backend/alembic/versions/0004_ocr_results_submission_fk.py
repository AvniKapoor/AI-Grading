"""repoint ocr_results submission fk

Revision ID: 0004_ocr_results_submission_fk
Revises: 0003_submission_status_enum
Create Date: 2026-06-27
"""

from alembic import op
import sqlalchemy as sa

revision = "0004_ocr_results_submission_fk"
down_revision = "0003_submission_status_enum"
branch_labels = None
depends_on = None


def _bind():
    return op.get_bind()


def _table_exists(table_name: str) -> bool:
    return sa.inspect(_bind()).has_table(table_name)


def _fk_target(table_name: str, constraint_name: str) -> str | None:
    row = _bind().execute(
        sa.text(
            """
            SELECT ccu.table_name
            FROM information_schema.table_constraints tc
            JOIN information_schema.constraint_column_usage ccu
              ON tc.constraint_name = ccu.constraint_name
             AND tc.table_schema = ccu.table_schema
            WHERE tc.constraint_type = 'FOREIGN KEY'
              AND tc.table_name = :table_name
              AND tc.constraint_name = :constraint_name
            """
        ),
        {"table_name": table_name, "constraint_name": constraint_name},
    ).first()
    return row[0] if row else None


def upgrade() -> None:
    if not _table_exists("ocr_results"):
        return
    if _fk_target("ocr_results", "ocr_results_submission_id_fkey") == "student_submissions":
        return
    op.drop_constraint("ocr_results_submission_id_fkey", "ocr_results", type_="foreignkey")
    op.create_foreign_key(
        "ocr_results_submission_id_fkey",
        "ocr_results",
        "student_submissions",
        ["submission_id"],
        ["id"],
        ondelete="CASCADE",
    )


def downgrade() -> None:
    if not _table_exists("ocr_results"):
        return
    if not _table_exists("submissions"):
        return
    op.drop_constraint("ocr_results_submission_id_fkey", "ocr_results", type_="foreignkey")
    op.create_foreign_key(
        "ocr_results_submission_id_fkey",
        "ocr_results",
        "submissions",
        ["submission_id"],
        ["id"],
        ondelete="CASCADE",
    )
