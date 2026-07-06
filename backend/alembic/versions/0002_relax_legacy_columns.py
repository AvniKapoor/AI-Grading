"""relax legacy columns left by MVP schema

Revision ID: 0002_relax_legacy_columns
Revises: 0001_initial_schema
Create Date: 2026-06-27
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0002_relax_legacy_columns"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def _bind():
    return op.get_bind()


def _columns(table: str) -> dict[str, dict]:
    inspector = sa.inspect(_bind())
    if not inspector.has_table(table):
        return {}
    return {column["name"]: column for column in inspector.get_columns(table)}


def _relax(table: str, column: str, type_: sa.types.TypeEngine, default: str | None = None) -> None:
    cols = _columns(table)
    if column not in cols:
        return
    if default is not None:
        op.execute(sa.text(f"ALTER TABLE {table} ALTER COLUMN {column} SET DEFAULT {default}"))
    if not cols[column].get("nullable", True):
        op.alter_column(table, column, existing_type=type_, nullable=True)


def upgrade() -> None:
    _relax("assessments", "title", sa.String(length=255), "''")
    _relax("assessments", "source_type", sa.Enum(name="sourcetype"), "'uploaded'")
    _relax("assessments", "uploaded_file_path", sa.String(length=500), "''")

    _relax("questions", "question_number", sa.String(length=50), "''")
    _relax("questions", "question_text", sa.Text(), "''")
    _relax("questions", "maximum_marks", sa.Float(), "1")

    _relax("rubrics", "rubric_text", sa.Text(), "''")
    _relax("rubrics", "criteria_json", postgresql.JSONB(), "'{}'::jsonb")

    _relax("ocr_results", "submission_id", sa.Integer())
    _relax("ocr_results", "raw_layout_json", postgresql.JSONB(), "'{}'::jsonb")
    _relax("ocr_results", "detected_blocks_json", postgresql.JSONB(), "'[]'::jsonb")
    _relax("ocr_results", "raw_text", sa.Text(), "''")
    _relax("ocr_results", "normalized_text", sa.Text(), "''")
    _relax("ocr_results", "bounding_boxes_json", postgresql.JSONB(), "'[]'::jsonb")
    _relax("ocr_results", "reading_order_json", postgresql.JSONB(), "'[]'::jsonb")
    _relax("ocr_results", "review_required", sa.Boolean(), "false")
    _relax("ocr_results", "teacher_reviewed", sa.Boolean(), "false")


def downgrade() -> None:
    pass
