"""answer mapping metadata

Revision ID: 0005_answer_mapping_metadata
Revises: 0004_ocr_results_submission_fk
Create Date: 2026-06-27
"""
from alembic import op
import sqlalchemy as sa

revision = "0005_answer_mapping_metadata"
down_revision = "0004_ocr_results_submission_fk"
branch_labels = None
depends_on = None


def _columns(table: str) -> set[str]:
    bind = op.get_bind()
    if not sa.inspect(bind).has_table(table):
        return set()
    return {column["name"] for column in sa.inspect(bind).get_columns(table)}


def upgrade() -> None:
    columns = _columns("answers")
    if "match_tier" not in columns:
        op.add_column("answers", sa.Column("match_tier", sa.String(length=40), nullable=False, server_default="missing"))
    if "mapping_reason" not in columns:
        op.add_column("answers", sa.Column("mapping_reason", sa.Text(), nullable=False, server_default=""))


def downgrade() -> None:
    columns = _columns("answers")
    if "mapping_reason" in columns:
        op.drop_column("answers", "mapping_reason")
    if "match_tier" in columns:
        op.drop_column("answers", "match_tier")
