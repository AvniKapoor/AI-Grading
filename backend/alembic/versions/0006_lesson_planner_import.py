"""lesson planner import

Revision ID: 0006_lesson_planner_import
Revises: 0005_answer_mapping_metadata
Create Date: 2026-06-29
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0006_lesson_planner_import"
down_revision = "0005_answer_mapping_metadata"
branch_labels = None
depends_on = None

jsonb = postgresql.JSONB(astext_type=sa.Text())


def _bind():
    return op.get_bind()


def _table_exists(name: str) -> bool:
    return sa.inspect(_bind()).has_table(name)


def _columns(name: str) -> set[str]:
    if not _table_exists(name):
        return set()
    return {column["name"] for column in sa.inspect(_bind()).get_columns(name)}


def _add_column(table: str, column: sa.Column) -> None:
    if column.name not in _columns(table):
        op.add_column(table, column)


def upgrade() -> None:
    _add_column("assessments", sa.Column("source_type", sa.String(length=40), nullable=False, server_default="ocr"))
    _add_column("assessments", sa.Column("board", sa.String(length=80), nullable=True))
    _add_column("assessments", sa.Column("class_name", sa.String(length=80), nullable=True))
    _add_column("assessments", sa.Column("unit_id", sa.String(length=120), nullable=True))
    _add_column("assessments", sa.Column("unit_title", sa.String(length=255), nullable=True))
    _add_column("assessments", sa.Column("chapter", jsonb, nullable=False, server_default=sa.text("'[]'::jsonb")))

    if not _table_exists("assessment_sections"):
        op.create_table(
            "assessment_sections",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("assessment_id", sa.Integer(), sa.ForeignKey("assessments.id", ondelete="CASCADE"), nullable=False),
            sa.Column("name", sa.String(length=40), nullable=False),
            sa.Column("title", sa.String(length=255), nullable=True),
            sa.Column("question_type", sa.String(length=120), nullable=True),
            sa.Column("order_index", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("metadata_json", jsonb, nullable=False, server_default=sa.text("'{}'::jsonb")),
            sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
        )
    op.execute("CREATE INDEX IF NOT EXISTS ix_assessment_sections_assessment_id ON assessment_sections (assessment_id)")

    _add_column("questions", sa.Column("section_id", sa.Integer(), nullable=True))
    _add_column("questions", sa.Column("options_json", jsonb, nullable=False, server_default=sa.text("'{}'::jsonb")))
    _add_column("questions", sa.Column("correct_option", sa.String(length=20), nullable=True))
    _add_column("questions", sa.Column("case_study", sa.Text(), nullable=True))
    op.execute("CREATE INDEX IF NOT EXISTS ix_questions_section_id ON questions (section_id)")
    if _table_exists("assessment_sections"):
        op.create_foreign_key(
            "fk_questions_section_id_assessment_sections",
            "questions",
            "assessment_sections",
            ["section_id"],
            ["id"],
            ondelete="SET NULL",
        )


def downgrade() -> None:
    columns = _columns("questions")
    if "section_id" in columns:
        op.drop_constraint("fk_questions_section_id_assessment_sections", "questions", type_="foreignkey")
        op.drop_index("ix_questions_section_id", table_name="questions")
        op.drop_column("questions", "section_id")
    for column in ["case_study", "correct_option", "options_json"]:
        if column in _columns("questions"):
            op.drop_column("questions", column)

    if _table_exists("assessment_sections"):
        op.drop_index("ix_assessment_sections_assessment_id", table_name="assessment_sections")
        op.drop_table("assessment_sections")

    for column in ["chapter", "unit_title", "unit_id", "class_name", "board", "source_type"]:
        if column in _columns("assessments"):
            op.drop_column("assessments", column)
