"""add raw answer text

Revision ID: 0010_answer_raw_text
Revises: 0009_multilingual_language_fields
Create Date: 2026-06-30
"""
from alembic import op
import sqlalchemy as sa

revision = "0010_answer_raw_text"
down_revision = "0009_multilingual_language_fields"
branch_labels = None
depends_on = None


def _columns(table: str) -> set[str]:
    bind = op.get_bind()
    if not sa.inspect(bind).has_table(table):
        return set()
    return {column["name"] for column in sa.inspect(bind).get_columns(table)}


def upgrade() -> None:
    columns = _columns("answers")
    if "raw_answer_text" not in columns:
        op.add_column("answers", sa.Column("raw_answer_text", sa.Text(), nullable=False, server_default=""))


def downgrade() -> None:
    columns = _columns("answers")
    if "raw_answer_text" in columns:
        op.drop_column("answers", "raw_answer_text")
