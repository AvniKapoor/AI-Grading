"""multilingual language fields

Revision ID: 0009_multilingual_language_fields
Revises: 0008_pipeline_monitoring
Create Date: 2026-06-29
"""

from alembic import op
import sqlalchemy as sa

revision = "0009_multilingual_language_fields"
down_revision = "0008_pipeline_monitoring"
branch_labels = None
depends_on = None


def _bind():
    return op.get_bind()


def _column_names(table_name: str) -> set[str]:
    inspector = sa.inspect(_bind())
    return {column["name"] for column in inspector.get_columns(table_name)}


def upgrade() -> None:
    assessment_columns = _column_names("assessments")
    if "language" not in assessment_columns:
        op.add_column("assessments", sa.Column("language", sa.String(length=10), nullable=False, server_default="en"))
    if "detected_language" not in assessment_columns:
        op.add_column("assessments", sa.Column("detected_language", sa.String(length=10), nullable=True))

    submission_columns = _column_names("student_submissions")
    if "language" not in submission_columns:
        op.add_column("student_submissions", sa.Column("language", sa.String(length=10), nullable=False, server_default="en"))
    if "detected_language" not in submission_columns:
        op.add_column("student_submissions", sa.Column("detected_language", sa.String(length=10), nullable=True))


def downgrade() -> None:
    submission_columns = _column_names("student_submissions")
    if "detected_language" in submission_columns:
        op.drop_column("student_submissions", "detected_language")
    if "language" in submission_columns:
        op.drop_column("student_submissions", "language")

    assessment_columns = _column_names("assessments")
    if "detected_language" in assessment_columns:
        op.drop_column("assessments", "detected_language")
    if "language" in assessment_columns:
        op.drop_column("assessments", "language")

