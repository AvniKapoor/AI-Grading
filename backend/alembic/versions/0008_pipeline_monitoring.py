"""pipeline monitoring tables

Revision ID: 0008_pipeline_monitoring
Revises: 0007_source_type_enum_alignment
Create Date: 2026-06-29
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0008_pipeline_monitoring"
down_revision = "0007_source_type_enum_alignment"
branch_labels = None
depends_on = None

jsonb = postgresql.JSONB(astext_type=sa.Text())


def _bind():
    return op.get_bind()


def _table_exists(name: str) -> bool:
    return sa.inspect(_bind()).has_table(name)


def upgrade() -> None:
    if not _table_exists("pipeline_runs"):
        op.create_table(
            "pipeline_runs",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("submission_id", sa.Integer(), sa.ForeignKey("student_submissions.id", ondelete="CASCADE"), nullable=False),
            sa.Column("assessment_id", sa.Integer(), sa.ForeignKey("assessments.id", ondelete="CASCADE"), nullable=False),
            sa.Column("status", sa.String(length=40), nullable=False, server_default="in_progress"),
            sa.Column("started_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
            sa.Column("finished_at", sa.DateTime(), nullable=True),
            sa.Column("total_duration_ms", sa.Integer(), nullable=True),
            sa.Column("overall_confidence", sa.Float(), nullable=True),
            sa.Column("ocr_model", sa.String(length=120), nullable=True),
            sa.Column("llm_model", sa.String(length=120), nullable=True),
            sa.Column("error_message", sa.Text(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
            sa.Column("updated_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
        )
    op.execute("CREATE INDEX IF NOT EXISTS ix_pipeline_runs_submission_id ON pipeline_runs (submission_id)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_pipeline_runs_assessment_id ON pipeline_runs (assessment_id)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_pipeline_runs_started_at ON pipeline_runs (started_at)")

    if not _table_exists("pipeline_stage_logs"):
        op.create_table(
            "pipeline_stage_logs",
            sa.Column("id", sa.Integer(), primary_key=True),
            sa.Column("pipeline_run_id", sa.Integer(), sa.ForeignKey("pipeline_runs.id", ondelete="CASCADE"), nullable=False),
            sa.Column("stage", sa.String(length=80), nullable=False),
            sa.Column("model", sa.String(length=120), nullable=True),
            sa.Column("status", sa.String(length=40), nullable=False, server_default="in_progress"),
            sa.Column("started_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
            sa.Column("finished_at", sa.DateTime(), nullable=True),
            sa.Column("duration_ms", sa.Integer(), nullable=True),
            sa.Column("confidence", sa.Float(), nullable=True),
            sa.Column("metadata_json", jsonb, nullable=False, server_default=sa.text("'{}'::jsonb")),
            sa.Column("error_message", sa.Text(), nullable=True),
            sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
            sa.Column("updated_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
        )
    op.execute("CREATE INDEX IF NOT EXISTS ix_pipeline_stage_logs_pipeline_run_id ON pipeline_stage_logs (pipeline_run_id)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_pipeline_stage_logs_stage ON pipeline_stage_logs (stage)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_pipeline_stage_logs_started_at ON pipeline_stage_logs (started_at)")


def downgrade() -> None:
    if _table_exists("pipeline_stage_logs"):
        op.drop_index("ix_pipeline_stage_logs_started_at", table_name="pipeline_stage_logs")
        op.drop_index("ix_pipeline_stage_logs_stage", table_name="pipeline_stage_logs")
        op.drop_index("ix_pipeline_stage_logs_pipeline_run_id", table_name="pipeline_stage_logs")
        op.drop_table("pipeline_stage_logs")
    if _table_exists("pipeline_runs"):
        op.drop_index("ix_pipeline_runs_started_at", table_name="pipeline_runs")
        op.drop_index("ix_pipeline_runs_assessment_id", table_name="pipeline_runs")
        op.drop_index("ix_pipeline_runs_submission_id", table_name="pipeline_runs")
        op.drop_table("pipeline_runs")
