"""align source type enum with lesson planner import

Revision ID: 0007_source_type_enum_alignment
Revises: 0006_lesson_planner_import
Create Date: 2026-06-29
"""
from alembic import op
import sqlalchemy as sa

revision = "0007_source_type_enum_alignment"
down_revision = "0006_lesson_planner_import"
branch_labels = None
depends_on = None


def _bind():
    return op.get_bind()


def _has_enum_type(name: str) -> bool:
    return bool(
        _bind().execute(
            sa.text("SELECT 1 FROM pg_type WHERE typname = :name"),
            {"name": name},
        ).scalar()
    )


def _enum_labels(name: str) -> set[str]:
    rows = _bind().execute(
        sa.text(
            """
            SELECT enumlabel
            FROM pg_enum
            JOIN pg_type ON pg_type.oid = pg_enum.enumtypid
            WHERE pg_type.typname = :name
            """
        ),
        {"name": name},
    ).fetchall()
    return {row[0] for row in rows}


def _add_enum_value(enum_name: str, value: str) -> None:
    if value not in _enum_labels(enum_name):
        op.execute(sa.text(f"ALTER TYPE {enum_name} ADD VALUE '{value}'"))


def upgrade() -> None:
    if not _has_enum_type("sourcetype"):
        return
    _add_enum_value("sourcetype", "ocr")
    _add_enum_value("sourcetype", "lesson_planner")


def downgrade() -> None:
    pass
