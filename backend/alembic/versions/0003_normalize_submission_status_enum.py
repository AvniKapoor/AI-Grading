"""normalize legacy submission status enum

Revision ID: 0003_submission_status_enum
Revises: 0002_relax_legacy_columns
Create Date: 2026-06-27
"""

from alembic import op
import sqlalchemy as sa

revision = "0003_submission_status_enum"
down_revision = "0002_relax_legacy_columns"
branch_labels = None
depends_on = None


TARGET_VALUES = (
    "uploaded",
    "ocr_complete",
    "answers_matched",
    "graded",
    "teacher_review",
    "approved",
)


def _bind():
    return op.get_bind()


def _enum_labels(enum_name: str) -> list[str]:
    rows = _bind().execute(
        sa.text(
            """
            SELECT enumlabel
            FROM pg_enum e
            JOIN pg_type t ON t.oid = e.enumtypid
            WHERE t.typname = :enum_name
            ORDER BY enumsortorder
            """
        ),
        {"enum_name": enum_name},
    )
    return [row[0] for row in rows]


def _table_exists(table_name: str) -> bool:
    return sa.inspect(_bind()).has_table(table_name)


def upgrade() -> None:
    current = _enum_labels("submissionstatus")
    if current == list(TARGET_VALUES):
        return

    op.execute("ALTER TYPE submissionstatus RENAME TO submissionstatus_old")
    op.execute(
        "CREATE TYPE submissionstatus AS ENUM "
        "('uploaded', 'ocr_complete', 'answers_matched', 'graded', 'teacher_review', 'approved')"
    )
    op.execute("ALTER TABLE student_submissions ALTER COLUMN status DROP DEFAULT")
    op.execute(
        """
        ALTER TABLE student_submissions
        ALTER COLUMN status TYPE submissionstatus
        USING (
            CASE status::text
                WHEN 'uploaded' THEN 'uploaded'
                WHEN 'ocr_processing' THEN 'ocr_complete'
                WHEN 'ocr_review_required' THEN 'ocr_complete'
                WHEN 'ocr_reviewed' THEN 'ocr_complete'
                WHEN 'answer_mapping_ready' THEN 'answers_matched'
                WHEN 'ai_evaluated' THEN 'graded'
                WHEN 'teacher_review_required' THEN 'teacher_review'
                WHEN 'approved' THEN 'approved'
                WHEN 'published' THEN 'approved'
                ELSE 'uploaded'
            END
        )::submissionstatus
        """
    )
    if _table_exists("submissions"):
        op.execute("ALTER TABLE submissions ALTER COLUMN status DROP DEFAULT")
        op.execute(
            """
            ALTER TABLE submissions
            ALTER COLUMN status TYPE submissionstatus
            USING (
                CASE status::text
                    WHEN 'uploaded' THEN 'uploaded'
                    WHEN 'ocr_processing' THEN 'ocr_complete'
                    WHEN 'ocr_review_required' THEN 'ocr_complete'
                    WHEN 'ocr_reviewed' THEN 'ocr_complete'
                    WHEN 'answer_mapping_ready' THEN 'answers_matched'
                    WHEN 'ai_evaluated' THEN 'graded'
                    WHEN 'teacher_review_required' THEN 'teacher_review'
                    WHEN 'approved' THEN 'approved'
                    WHEN 'published' THEN 'approved'
                    ELSE 'uploaded'
                END
            )::submissionstatus
            """
        )
        op.execute("ALTER TABLE submissions ALTER COLUMN status SET DEFAULT 'uploaded'::submissionstatus")
    op.execute("ALTER TABLE student_submissions ALTER COLUMN status SET DEFAULT 'uploaded'::submissionstatus")
    op.execute("DROP TYPE submissionstatus_old")


def downgrade() -> None:
    op.execute("ALTER TYPE submissionstatus RENAME TO submissionstatus_new")
    op.execute(
        "CREATE TYPE submissionstatus AS ENUM "
        "('uploaded', 'ocr_processing', 'ocr_review_required', 'ocr_reviewed', "
        "'answer_mapping_ready', 'ai_evaluated', 'teacher_review_required', 'approved', 'published')"
    )
    op.execute("ALTER TABLE student_submissions ALTER COLUMN status DROP DEFAULT")
    op.execute(
        """
        ALTER TABLE student_submissions
        ALTER COLUMN status TYPE submissionstatus
        USING (
            CASE status::text
                WHEN 'uploaded' THEN 'uploaded'
                WHEN 'ocr_complete' THEN 'ocr_reviewed'
                WHEN 'answers_matched' THEN 'answer_mapping_ready'
                WHEN 'graded' THEN 'ai_evaluated'
                WHEN 'teacher_review' THEN 'teacher_review_required'
                WHEN 'approved' THEN 'approved'
                ELSE 'uploaded'
            END
        )::submissionstatus
        """
    )
    if _table_exists("submissions"):
        op.execute("ALTER TABLE submissions ALTER COLUMN status DROP DEFAULT")
        op.execute(
            """
            ALTER TABLE submissions
            ALTER COLUMN status TYPE submissionstatus
            USING (
                CASE status::text
                    WHEN 'uploaded' THEN 'uploaded'
                    WHEN 'ocr_complete' THEN 'ocr_reviewed'
                    WHEN 'answers_matched' THEN 'answer_mapping_ready'
                    WHEN 'graded' THEN 'ai_evaluated'
                    WHEN 'teacher_review' THEN 'teacher_review_required'
                    WHEN 'approved' THEN 'approved'
                    ELSE 'uploaded'
                END
            )::submissionstatus
            """
        )
        op.execute("ALTER TABLE submissions ALTER COLUMN status SET DEFAULT 'uploaded'::submissionstatus")
    op.execute("ALTER TABLE student_submissions ALTER COLUMN status SET DEFAULT 'uploaded'::submissionstatus")
    op.execute("DROP TYPE submissionstatus_new")
