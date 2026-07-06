"""initial schema

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-06-27
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0001_initial_schema"
down_revision = None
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


def _create_enum(name: str, *values: str) -> postgresql.ENUM:
    enum = postgresql.ENUM(*values, name=name)
    enum.create(_bind(), checkfirst=True)
    return postgresql.ENUM(*values, name=name, create_type=False)


def _create_table_if_missing(name: str, *columns: sa.Column) -> None:
    if not _table_exists(name):
        op.create_table(name, *columns)


def upgrade() -> None:
    user_role = _create_enum("userrole", "teacher", "student", "admin")
    assessment_status = _create_enum("assessmentstatus", "uploaded", "ocr_complete", "extracted", "rubrics_ready")
    submission_status = _create_enum(
        "submissionstatus", "uploaded", "ocr_complete", "answers_matched", "graded", "teacher_review", "approved"
    )

    _create_table_if_missing(
        "users",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("role", user_role, nullable=False, server_default="teacher"),
        sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
    )
    _add_column("users", sa.Column("role", user_role, nullable=False, server_default="teacher"))
    op.execute("CREATE UNIQUE INDEX IF NOT EXISTS ix_users_email ON users (email)")

    _create_table_if_missing(
        "assessments",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("assessment_title", sa.String(length=255)),
        sa.Column("subject", sa.String(length=120)),
        sa.Column("grade", sa.String(length=80)),
        sa.Column("total_marks", sa.Float()),
        sa.Column("instructions", sa.Text()),
        sa.Column("original_file_path", sa.String(length=500), nullable=False, server_default=""),
        sa.Column("original_filename", sa.String(length=255), nullable=False, server_default=""),
        sa.Column("content_type", sa.String(length=120)),
        sa.Column("status", assessment_status, nullable=False, server_default="uploaded"),
        sa.Column("extracted_text", sa.Text(), nullable=False, server_default=""),
        sa.Column("extracted_json", jsonb, nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("created_by", sa.Integer(), sa.ForeignKey("users.id")),
        sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
    )
    _add_column("assessments", sa.Column("assessment_title", sa.String(length=255)))
    _add_column("assessments", sa.Column("total_marks", sa.Float()))
    _add_column("assessments", sa.Column("instructions", sa.Text()))
    _add_column("assessments", sa.Column("original_file_path", sa.String(length=500), nullable=False, server_default=""))
    _add_column("assessments", sa.Column("original_filename", sa.String(length=255), nullable=False, server_default=""))
    _add_column("assessments", sa.Column("content_type", sa.String(length=120)))
    _add_column("assessments", sa.Column("status", assessment_status, nullable=False, server_default="uploaded"))
    _add_column("assessments", sa.Column("extracted_json", jsonb, nullable=False, server_default=sa.text("'{}'::jsonb")))
    _add_column("assessments", sa.Column("updated_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")))
    if "title" in _columns("assessments"):
        op.execute("UPDATE assessments SET assessment_title = COALESCE(assessment_title, title)")
    if "uploaded_file_path" in _columns("assessments"):
        op.execute(
            "UPDATE assessments SET original_file_path = COALESCE(NULLIF(original_file_path, ''), uploaded_file_path), "
            "original_filename = COALESCE(NULLIF(original_filename, ''), regexp_replace(uploaded_file_path, '^.*/', ''))"
        )

    _create_table_if_missing(
        "questions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("assessment_id", sa.Integer(), sa.ForeignKey("assessments.id", ondelete="CASCADE"), nullable=False),
        sa.Column("parent_question_id", sa.Integer(), sa.ForeignKey("questions.id", ondelete="CASCADE")),
        sa.Column("number", sa.String(length=50), nullable=False, server_default=""),
        sa.Column("text", sa.Text(), nullable=False, server_default=""),
        sa.Column("marks", sa.Float(), nullable=False, server_default="1"),
        sa.Column("question_type", sa.String(length=80), nullable=False, server_default="unknown"),
        sa.Column("order_index", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
    )
    _add_column("questions", sa.Column("parent_question_id", sa.Integer()))
    _add_column("questions", sa.Column("number", sa.String(length=50), nullable=False, server_default=""))
    _add_column("questions", sa.Column("text", sa.Text(), nullable=False, server_default=""))
    _add_column("questions", sa.Column("marks", sa.Float(), nullable=False, server_default="1"))
    _add_column("questions", sa.Column("question_type", sa.String(length=80), nullable=False, server_default="unknown"))
    _add_column("questions", sa.Column("order_index", sa.Integer(), nullable=False, server_default="0"))
    if "question_number" in _columns("questions"):
        op.execute("UPDATE questions SET number = COALESCE(NULLIF(number, ''), question_number)")
    if "question_text" in _columns("questions"):
        op.execute('UPDATE questions SET "text" = COALESCE(NULLIF("text", \'\'), question_text)')
    if "maximum_marks" in _columns("questions"):
        op.execute("UPDATE questions SET marks = COALESCE(maximum_marks, marks)")
    op.execute("UPDATE questions SET order_index = id WHERE order_index = 0")
    op.execute("CREATE INDEX IF NOT EXISTS ix_questions_assessment_id ON questions (assessment_id)")

    _create_table_if_missing(
        "rubrics",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("question_id", sa.Integer(), sa.ForeignKey("questions.id", ondelete="CASCADE"), nullable=False, unique=True),
        sa.Column("learning_objective", sa.Text(), nullable=False, server_default=""),
        sa.Column("keywords", jsonb, nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("expected_concepts", jsonb, nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("marking_criteria", jsonb, nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("partial_marking", jsonb, nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("model_answer", sa.Text(), nullable=False, server_default=""),
        sa.Column("total_marks", sa.Float(), nullable=False, server_default="1"),
        sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
    )
    for column in [
        sa.Column("learning_objective", sa.Text(), nullable=False, server_default=""),
        sa.Column("keywords", jsonb, nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("expected_concepts", jsonb, nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("marking_criteria", jsonb, nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("partial_marking", jsonb, nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("model_answer", sa.Text(), nullable=False, server_default=""),
        sa.Column("updated_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
    ]:
        _add_column("rubrics", column)
    if "rubric_text" in _columns("rubrics"):
        op.execute("UPDATE rubrics SET learning_objective = COALESCE(NULLIF(learning_objective, ''), rubric_text)")
    if "criteria_json" in _columns("rubrics"):
        op.execute(
            "UPDATE rubrics SET marking_criteria = CASE "
            "WHEN jsonb_typeof(criteria_json) = 'object' AND criteria_json ? 'criteria' THEN criteria_json->'criteria' "
            "WHEN jsonb_typeof(criteria_json) = 'array' THEN criteria_json ELSE marking_criteria END"
        )

    _create_table_if_missing(
        "student_submissions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("assessment_id", sa.Integer(), sa.ForeignKey("assessments.id", ondelete="CASCADE"), nullable=False),
        sa.Column("student_name", sa.String(length=255), nullable=False),
        sa.Column("student_identifier", sa.String(length=120)),
        sa.Column("original_file_path", sa.String(length=500), nullable=False, server_default=""),
        sa.Column("original_filename", sa.String(length=255), nullable=False, server_default=""),
        sa.Column("content_type", sa.String(length=120)),
        sa.Column("status", submission_status, nullable=False, server_default="uploaded"),
        sa.Column("extracted_text", sa.Text(), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
    )
    if _table_exists("submissions"):
        op.execute(
            "INSERT INTO student_submissions "
            "(id, assessment_id, student_name, student_identifier, original_file_path, original_filename, content_type, status, extracted_text, created_at, updated_at) "
            "SELECT s.id, s.assessment_id, s.student_name, s.student_id, "
            "COALESCE(sp.original_file_path, ''), COALESCE(regexp_replace(sp.original_file_path, '^.*/', ''), ''), "
            "NULL, 'uploaded'::submissionstatus, '', s.created_at, s.created_at "
            "FROM submissions s LEFT JOIN LATERAL ("
            "  SELECT original_file_path FROM submission_pages WHERE submission_id = s.id ORDER BY page_number LIMIT 1"
            ") sp ON true "
            "WHERE NOT EXISTS (SELECT 1 FROM student_submissions ss WHERE ss.id = s.id)"
        )

    _create_table_if_missing(
        "ocr_results",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("assessment_id", sa.Integer(), sa.ForeignKey("assessments.id", ondelete="CASCADE")),
        sa.Column("submission_id", sa.Integer(), sa.ForeignKey("student_submissions.id", ondelete="CASCADE")),
        sa.Column("source_kind", sa.String(length=40), nullable=False, server_default="submission"),
        sa.Column("page_number", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False, server_default=""),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="0"),
        sa.Column("orientation_degrees", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("layout_json", jsonb, nullable=False, server_default=sa.text("'{}'::jsonb")),
        sa.Column("tables_json", jsonb, nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
    )
    _add_column("ocr_results", sa.Column("assessment_id", sa.Integer()))
    _add_column("ocr_results", sa.Column("source_kind", sa.String(length=40), nullable=False, server_default="submission"))
    _add_column("ocr_results", sa.Column("text", sa.Text(), nullable=False, server_default=""))
    _add_column("ocr_results", sa.Column("orientation_degrees", sa.Integer(), nullable=False, server_default="0"))
    _add_column("ocr_results", sa.Column("layout_json", jsonb, nullable=False, server_default=sa.text("'{}'::jsonb")))
    _add_column("ocr_results", sa.Column("tables_json", jsonb, nullable=False, server_default=sa.text("'[]'::jsonb")))
    if "normalized_text" in _columns("ocr_results"):
        op.execute("UPDATE ocr_results SET text = COALESCE(NULLIF(text, ''), normalized_text)")
    if "raw_layout_json" in _columns("ocr_results"):
        op.execute("UPDATE ocr_results SET layout_json = COALESCE(NULLIF(layout_json, '{}'::jsonb), raw_layout_json)")

    _create_table_if_missing(
        "answers",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("submission_id", sa.Integer(), sa.ForeignKey("student_submissions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("question_id", sa.Integer(), sa.ForeignKey("questions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("answer_text", sa.Text(), nullable=False, server_default=""),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="0"),
        sa.Column("page_numbers", jsonb, nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
    )
    if _table_exists("answer_mappings"):
        op.execute(
            "INSERT INTO answers (submission_id, question_id, answer_text, confidence, page_numbers, created_at) "
            "SELECT submission_id, question_id, mapped_answer_text, 0, '[]'::jsonb, now() "
            "FROM answer_mappings am WHERE EXISTS (SELECT 1 FROM student_submissions ss WHERE ss.id = am.submission_id) "
            "AND NOT EXISTS (SELECT 1 FROM answers a WHERE a.submission_id = am.submission_id AND a.question_id = am.question_id)"
        )

    _create_table_if_missing(
        "grades",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("submission_id", sa.Integer(), sa.ForeignKey("student_submissions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("question_id", sa.Integer(), sa.ForeignKey("questions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("answer_id", sa.Integer(), sa.ForeignKey("answers.id", ondelete="CASCADE"), nullable=False, unique=True),
        sa.Column("awarded_marks", sa.Float(), nullable=False, server_default="0"),
        sa.Column("max_marks", sa.Float(), nullable=False, server_default="0"),
        sa.Column("criterion_scores", jsonb, nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("strengths", jsonb, nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("weaknesses", jsonb, nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("suggestions", jsonb, nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("confidence_score", sa.Float(), nullable=False, server_default="0"),
        sa.Column("teacher_override_marks", sa.Float()),
        sa.Column("teacher_comments", sa.Text()),
        sa.Column("approved", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
    )
    if _table_exists("evaluations"):
        op.execute(
            "INSERT INTO grades (submission_id, question_id, answer_id, awarded_marks, max_marks, criterion_scores, strengths, weaknesses, suggestions, confidence_score, teacher_override_marks, teacher_comments, approved, created_at, updated_at) "
            "SELECT e.submission_id, e.question_id, a.id, e.score, e.max_score, '[]'::jsonb, '[]'::jsonb, '[]'::jsonb, "
            "jsonb_build_array(e.feedback), 0.5, e.teacher_score, e.teacher_comment, e.approved, now(), now() "
            "FROM evaluations e JOIN answers a ON a.submission_id = e.submission_id AND a.question_id = e.question_id "
            "WHERE NOT EXISTS (SELECT 1 FROM grades g WHERE g.answer_id = a.id)"
        )

    _create_table_if_missing(
        "feedback",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("submission_id", sa.Integer(), sa.ForeignKey("student_submissions.id", ondelete="CASCADE"), nullable=False),
        sa.Column("teacher_id", sa.Integer(), sa.ForeignKey("users.id")),
        sa.Column("comments", sa.Text(), nullable=False, server_default=""),
        sa.Column("approved_final_grade", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("created_at", sa.DateTime(), nullable=False, server_default=sa.text("now()")),
    )


def downgrade() -> None:
    for table in ["feedback", "grades", "answers", "student_submissions"]:
        if _table_exists(table):
            op.drop_table(table)
    for enum_name in ["submissionstatus", "assessmentstatus", "userrole"]:
        sa.Enum(name=enum_name).drop(_bind(), checkfirst=True)
