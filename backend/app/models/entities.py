from datetime import datetime
from enum import Enum
from typing import Any

from sqlalchemy import Boolean, DateTime, Enum as SqlEnum, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

JsonType = JSONB().with_variant(JSON(), "sqlite")


class UserRole(str, Enum):
    teacher = "teacher"
    student = "student"
    admin = "admin"


class AssessmentStatus(str, Enum):
    uploaded = "uploaded"
    ocr_complete = "ocr_complete"
    extracted = "extracted"
    rubrics_ready = "rubrics_ready"


class AssessmentSourceType(str, Enum):
    uploaded = "uploaded"
    ocr = "ocr"
    lesson_planner = "lesson_planner"


class SubmissionStatus(str, Enum):
    uploaded = "uploaded"
    ocr_complete = "ocr_complete"
    answers_matched = "answers_matched"
    graded = "graded"
    teacher_review = "teacher_review"
    approved = "approved"


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(255))
    role: Mapped[UserRole] = mapped_column(SqlEnum(UserRole), default=UserRole.teacher)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    assessments: Mapped[list["Assessment"]] = relationship(back_populates="creator")


class Assessment(Base):
    __tablename__ = "assessments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    assessment_title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    subject: Mapped[str | None] = mapped_column(String(120), nullable=True)
    grade: Mapped[str | None] = mapped_column(String(80), nullable=True)
    language: Mapped[str] = mapped_column(String(10), default="en")
    detected_language: Mapped[str | None] = mapped_column(String(10), nullable=True)
    source_type: Mapped[AssessmentSourceType] = mapped_column(
        SqlEnum(AssessmentSourceType, name="sourcetype"),
        default=AssessmentSourceType.uploaded,
    )
    board: Mapped[str | None] = mapped_column(String(80), nullable=True)
    class_name: Mapped[str | None] = mapped_column(String(80), nullable=True)
    unit_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    unit_title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    chapter: Mapped[list[str]] = mapped_column(JsonType, default=list)
    total_marks: Mapped[float | None] = mapped_column(Float, nullable=True)
    instructions: Mapped[str | None] = mapped_column(Text, nullable=True)
    original_file_path: Mapped[str] = mapped_column(String(500))
    original_filename: Mapped[str] = mapped_column(String(255))
    content_type: Mapped[str | None] = mapped_column(String(120), nullable=True)
    status: Mapped[AssessmentStatus] = mapped_column(SqlEnum(AssessmentStatus), default=AssessmentStatus.uploaded)
    extracted_text: Mapped[str] = mapped_column(Text, default="")
    extracted_json: Mapped[dict[str, Any]] = mapped_column(JsonType, default=dict)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    creator: Mapped[User | None] = relationship(back_populates="assessments")
    sections: Mapped[list["AssessmentSection"]] = relationship(back_populates="assessment", cascade="all, delete-orphan")
    questions: Mapped[list["Question"]] = relationship(back_populates="assessment", cascade="all, delete-orphan")
    ocr_results: Mapped[list["OCRResult"]] = relationship(back_populates="assessment", cascade="all, delete-orphan")
    submissions: Mapped[list["StudentSubmission"]] = relationship(back_populates="assessment", cascade="all, delete-orphan")


class AssessmentSection(Base):
    __tablename__ = "assessment_sections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    assessment_id: Mapped[int] = mapped_column(ForeignKey("assessments.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(40))
    title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    question_type: Mapped[str | None] = mapped_column(String(120), nullable=True)
    order_index: Mapped[int] = mapped_column(Integer, default=0)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JsonType, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    assessment: Mapped[Assessment] = relationship(back_populates="sections")
    questions: Mapped[list["Question"]] = relationship(back_populates="section")


class Question(Base):
    __tablename__ = "questions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    assessment_id: Mapped[int] = mapped_column(ForeignKey("assessments.id", ondelete="CASCADE"), index=True)
    section_id: Mapped[int | None] = mapped_column(ForeignKey("assessment_sections.id", ondelete="SET NULL"), nullable=True, index=True)
    parent_question_id: Mapped[int | None] = mapped_column(ForeignKey("questions.id", ondelete="CASCADE"), nullable=True)
    number: Mapped[str] = mapped_column(String(50))
    text: Mapped[str] = mapped_column(Text)
    marks: Mapped[float] = mapped_column(Float, default=1)
    question_type: Mapped[str] = mapped_column(String(80), default="unknown")
    options_json: Mapped[dict[str, str]] = mapped_column(JsonType, default=dict)
    correct_option: Mapped[str | None] = mapped_column(String(20), nullable=True)
    case_study: Mapped[str | None] = mapped_column(Text, nullable=True)
    order_index: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    assessment: Mapped[Assessment] = relationship(back_populates="questions")
    section: Mapped[AssessmentSection | None] = relationship(back_populates="questions")
    parent: Mapped["Question | None"] = relationship(remote_side=[id])
    rubric: Mapped["Rubric | None"] = relationship(back_populates="question", cascade="all, delete-orphan")
    answers: Mapped[list["Answer"]] = relationship(back_populates="question")
    grades: Mapped[list["Grade"]] = relationship(back_populates="question")


class Rubric(Base):
    __tablename__ = "rubrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    question_id: Mapped[int] = mapped_column(ForeignKey("questions.id", ondelete="CASCADE"), unique=True, index=True)
    learning_objective: Mapped[str] = mapped_column(Text, default="")
    keywords: Mapped[list[str]] = mapped_column(JsonType, default=list)
    expected_concepts: Mapped[list[str]] = mapped_column(JsonType, default=list)
    marking_criteria: Mapped[list[dict[str, Any]]] = mapped_column(JsonType, default=list)
    partial_marking: Mapped[list[dict[str, Any]]] = mapped_column(JsonType, default=list)
    model_answer: Mapped[str] = mapped_column(Text, default="")
    total_marks: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    question: Mapped[Question] = relationship(back_populates="rubric")


class StudentSubmission(Base):
    __tablename__ = "student_submissions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    assessment_id: Mapped[int] = mapped_column(ForeignKey("assessments.id", ondelete="CASCADE"), index=True)
    student_name: Mapped[str] = mapped_column(String(255))
    student_identifier: Mapped[str | None] = mapped_column(String(120), nullable=True)
    language: Mapped[str] = mapped_column(String(10), default="en")
    detected_language: Mapped[str | None] = mapped_column(String(10), nullable=True)
    original_file_path: Mapped[str] = mapped_column(String(500))
    original_filename: Mapped[str] = mapped_column(String(255))
    content_type: Mapped[str | None] = mapped_column(String(120), nullable=True)
    status: Mapped[SubmissionStatus] = mapped_column(SqlEnum(SubmissionStatus), default=SubmissionStatus.uploaded)
    extracted_text: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    assessment: Mapped[Assessment] = relationship(back_populates="submissions")
    ocr_results: Mapped[list["OCRResult"]] = relationship(back_populates="submission", cascade="all, delete-orphan")
    answers: Mapped[list["Answer"]] = relationship(back_populates="submission", cascade="all, delete-orphan")
    grades: Mapped[list["Grade"]] = relationship(back_populates="submission", cascade="all, delete-orphan")
    pipeline_runs: Mapped[list["PipelineRun"]] = relationship(back_populates="submission", cascade="all, delete-orphan")


class Answer(Base):
    __tablename__ = "answers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    submission_id: Mapped[int] = mapped_column(ForeignKey("student_submissions.id", ondelete="CASCADE"), index=True)
    question_id: Mapped[int] = mapped_column(ForeignKey("questions.id", ondelete="CASCADE"), index=True)
    raw_answer_text: Mapped[str] = mapped_column(Text, default="")
    answer_text: Mapped[str] = mapped_column(Text, default="")
    confidence: Mapped[float] = mapped_column(Float, default=0)
    page_numbers: Mapped[list[int]] = mapped_column(JsonType, default=list)
    match_tier: Mapped[str] = mapped_column(String(40), default="missing")
    mapping_reason: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    submission: Mapped[StudentSubmission] = relationship(back_populates="answers")
    question: Mapped[Question] = relationship(back_populates="answers")
    grade: Mapped["Grade | None"] = relationship(back_populates="answer", cascade="all, delete-orphan")


class Grade(Base):
    __tablename__ = "grades"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    submission_id: Mapped[int] = mapped_column(ForeignKey("student_submissions.id", ondelete="CASCADE"), index=True)
    question_id: Mapped[int] = mapped_column(ForeignKey("questions.id", ondelete="CASCADE"), index=True)
    answer_id: Mapped[int] = mapped_column(ForeignKey("answers.id", ondelete="CASCADE"), unique=True, index=True)
    awarded_marks: Mapped[float] = mapped_column(Float)
    max_marks: Mapped[float] = mapped_column(Float)
    criterion_scores: Mapped[list[dict[str, Any]]] = mapped_column(JsonType, default=list)
    strengths: Mapped[list[str]] = mapped_column(JsonType, default=list)
    weaknesses: Mapped[list[str]] = mapped_column(JsonType, default=list)
    suggestions: Mapped[list[str]] = mapped_column(JsonType, default=list)
    confidence_score: Mapped[float] = mapped_column(Float, default=0)
    teacher_override_marks: Mapped[float | None] = mapped_column(Float, nullable=True)
    teacher_comments: Mapped[str | None] = mapped_column(Text, nullable=True)
    approved: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    submission: Mapped[StudentSubmission] = relationship(back_populates="grades")
    question: Mapped[Question] = relationship(back_populates="grades")
    answer: Mapped[Answer] = relationship(back_populates="grade")


class Feedback(Base):
    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    submission_id: Mapped[int] = mapped_column(ForeignKey("student_submissions.id", ondelete="CASCADE"), index=True)
    teacher_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    comments: Mapped[str] = mapped_column(Text, default="")
    approved_final_grade: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class OCRResult(Base):
    __tablename__ = "ocr_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    assessment_id: Mapped[int | None] = mapped_column(ForeignKey("assessments.id", ondelete="CASCADE"), nullable=True, index=True)
    submission_id: Mapped[int | None] = mapped_column(ForeignKey("student_submissions.id", ondelete="CASCADE"), nullable=True, index=True)
    source_kind: Mapped[str] = mapped_column(String(40))
    page_number: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text, default="")
    confidence: Mapped[float] = mapped_column(Float, default=0)
    orientation_degrees: Mapped[int] = mapped_column(Integer, default=0)
    layout_json: Mapped[dict[str, Any]] = mapped_column(JsonType, default=dict)
    tables_json: Mapped[list[dict[str, Any]]] = mapped_column(JsonType, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    assessment: Mapped[Assessment | None] = relationship(back_populates="ocr_results")
    submission: Mapped[StudentSubmission | None] = relationship(back_populates="ocr_results")


class PipelineRun(Base):
    __tablename__ = "pipeline_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    submission_id: Mapped[int] = mapped_column(ForeignKey("student_submissions.id", ondelete="CASCADE"), index=True)
    assessment_id: Mapped[int] = mapped_column(ForeignKey("assessments.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(40), default="in_progress")
    started_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    total_duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    overall_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    ocr_model: Mapped[str | None] = mapped_column(String(120), nullable=True)
    llm_model: Mapped[str | None] = mapped_column(String(120), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    submission: Mapped[StudentSubmission] = relationship(back_populates="pipeline_runs")
    assessment: Mapped[Assessment] = relationship()
    stage_logs: Mapped[list["PipelineStageLog"]] = relationship(back_populates="pipeline_run", cascade="all, delete-orphan")


class PipelineStageLog(Base):
    __tablename__ = "pipeline_stage_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    pipeline_run_id: Mapped[int] = mapped_column(ForeignKey("pipeline_runs.id", ondelete="CASCADE"), index=True)
    stage: Mapped[str] = mapped_column(String(80), index=True)
    model: Mapped[str | None] = mapped_column(String(120), nullable=True)
    status: Mapped[str] = mapped_column(String(40), default="in_progress")
    started_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JsonType, default=dict)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    pipeline_run: Mapped[PipelineRun] = relationship(back_populates="stage_logs")
