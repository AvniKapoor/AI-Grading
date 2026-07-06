from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class OCRResultOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    page_number: int
    text: str
    confidence: float
    orientation_degrees: int
    layout_json: dict[str, Any]
    tables_json: list[dict[str, Any]]


class QuestionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    assessment_id: int
    section_id: int | None = None
    parent_question_id: int | None
    number: str
    text: str
    marks: float
    question_type: str
    options_json: dict[str, str] = {}
    correct_option: str | None = None
    case_study: str | None = None
    order_index: int


class QuestionUpdate(BaseModel):
    number: str = Field(min_length=1)
    text: str = Field(min_length=1)
    marks: float = Field(gt=0)
    question_type: str = "unknown"
    section_id: int | None = None
    parent_question_id: int | None = None
    options_json: dict[str, str] = {}
    correct_option: str | None = None
    case_study: str | None = None
    order_index: int = 0


class QuestionsUpdate(BaseModel):
    questions: list[QuestionUpdate]


class RubricOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    question_id: int
    learning_objective: str
    keywords: list[str]
    expected_concepts: list[str]
    marking_criteria: list[dict[str, Any]]
    partial_marking: list[dict[str, Any]]
    model_answer: str
    total_marks: float


class RubricUpdate(BaseModel):
    learning_objective: str = ""
    keywords: list[str] = []
    expected_concepts: list[str] = []
    marking_criteria: list[dict[str, Any]] = []
    partial_marking: list[dict[str, Any]] = []
    model_answer: str = ""
    total_marks: float = Field(gt=0)


class AssessmentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    assessment_title: str | None
    subject: str | None
    grade: str | None
    language: str = "en"
    detected_language: str | None = None
    source_type: str = "ocr"
    board: str | None = None
    class_name: str | None = None
    unit_id: str | None = None
    unit_title: str | None = None
    chapter: list[str] = []
    total_marks: float | None
    instructions: str | None
    original_file_path: str
    original_filename: str
    status: str
    extracted_text: str
    extracted_json: dict[str, Any]
    created_at: datetime
    questions: list[QuestionOut] = []
    ocr_results: list[OCRResultOut] = []


class AssessmentUploadOut(BaseModel):
    assessment: AssessmentOut


class RubricGenerationOut(BaseModel):
    assessment_id: int
    rubrics: list[RubricOut]


class LessonPlannerPreviewIn(BaseModel):
    raw_json: str | None = None
    payload: Any | None = None
    language: str | None = None


class AssessmentBundlePreviewIn(BaseModel):
    raw_json: str | None = None
    payload: Any | None = None
    language: str | None = None


class LessonPlannerQuestionPreview(BaseModel):
    question_id: str
    number: str
    text: str
    marks: float
    question_type: str
    options: dict[str, str] = {}
    correct_option: str | None = None
    model_answer: str = ""
    case_study: str | None = None


class LessonPlannerSectionPreview(BaseModel):
    name: str
    title: str | None = None
    question_type: str | None = None
    total_questions: int
    total_marks: float
    questions: list[LessonPlannerQuestionPreview]


class LessonPlannerSummary(BaseModel):
    total_questions: int
    mcqs: int
    short_answers: int
    long_answers: int
    total_marks: float


class LessonPlannerMetadata(BaseModel):
    board: str | None = None
    class_name: str | None = None
    unit_id: str | None = None
    unit_title: str | None = None
    chapter: list[str] = []
    assessment_title: str | None = None
    language: str = "en"


class LessonPlannerPreviewOut(BaseModel):
    metadata: LessonPlannerMetadata
    sections: list[LessonPlannerSectionPreview]
    summary: LessonPlannerSummary


class AssessmentBundleQuestionPreview(BaseModel):
    question_id: str
    section: str
    text: str
    marks: float
    question_type: str
    options: dict[str, str] = {}
    correct_option: str | None = None
    model_answer: str = ""
    case_study: str | None = None
    learning_outcomes: list[str] = []
    topic_coverage: list[str] = []
    difficulty: str = ""
    bloom_level: str = ""
    rubric: dict[str, Any]
    order_index: int


class AssessmentBundleSectionPreview(BaseModel):
    name: str
    title: str | None = None
    question_type: str | None = None
    total_questions: int
    total_marks: float
    questions: list[AssessmentBundleQuestionPreview]


class AssessmentBundlePreviewOut(BaseModel):
    metadata: dict[str, Any]
    sections: list[AssessmentBundleSectionPreview]
    questions: list[AssessmentBundleQuestionPreview]
    answer_key: list[dict[str, Any]]
    rubrics: list[dict[str, Any]]
    general_marking_guidance: list[str] = []
    summary: dict[str, Any]
    errors: list[str] = []


class SubmissionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    assessment_id: int
    student_name: str
    student_identifier: str | None
    language: str = "en"
    detected_language: str | None = None
    original_file_path: str
    original_filename: str
    status: str
    extracted_text: str
    created_at: datetime


class AnswerOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    submission_id: int
    question_id: int
    display_number: str | None = None
    raw_answer_text: str = ""
    answer_text: str
    confidence: float
    page_numbers: list[int]
    match_tier: str = "missing"
    mapping_reason: str = ""
    review_evidence: dict[str, Any] | None = None
    question: QuestionOut | None = None


class SubmissionExtractionAnswerOut(BaseModel):
    id: int
    submission_id: int
    question_id: int
    question_number: str
    display_number: str | None = None
    question_text: str
    raw_answer_text: str = ""
    answer_text: str
    confidence: float | None = None
    mapping_confidence: float
    page_numbers: list[int] = []
    page_references: list[int]
    match_tier: str = "missing"
    mapping_reason: str = ""


class SubmissionExtractionOut(BaseModel):
    submission_id: int
    status: str
    answers: list[SubmissionExtractionAnswerOut]


class SubmissionOCRDebugPageOut(BaseModel):
    page: int
    ocr_text: str
    cleaned_text: str = ""
    text_length: int
    average_confidence: float
    preprocessing: str
    rotation: int = 0
    selected_variant: str | None = None
    detected_anchors: list[str] = []
    original_image_url: str | None = None
    processed_image_url: str | None = None
    original_image_path: str | None = None
    processed_image_path: str | None = None
    variants: list[dict[str, Any]] = []
    answer_blocks: list[dict[str, Any]] = []
    raw_answer_blocks: list[dict[str, Any]] = []
    cleanup_corrections: list[dict[str, Any]] = []
    merged_anchors: list[dict[str, Any]] = []
    repaired_anchors: list[dict[str, Any]] = []
    rejected_anchors: list[dict[str, Any]] = []
    reconstructed_lines: list[dict[str, Any]] = []
    layout_blocks: list[dict[str, Any]] = []
    layout_page: dict[str, Any] = {}
    projected_raw_text: str | None = None
    projected_cleaned_text: str | None = None
    layout_metrics: dict[str, Any] = {}
    merged_blocks: list[dict[str, Any]] = []
    region_runs: list[dict[str, Any]] = []
    merge_diagnostics: dict[str, Any] = {}
    region_coverage: dict[str, Any] = {}
    vision_assist_used: bool = False
    vision_regions: list[dict[str, Any]] = []
    vision_merge_diagnostics: dict[str, Any] = {}
    timing_breakdown: dict[str, Any] = {}
    candidate_run_count: int = 0
    fallback_used: bool = False
    diagram_regions: list[dict[str, Any]] = []
    cleanup_mode: str = "page_minimal"


class SubmissionOCRDebugOut(BaseModel):
    submission_id: int
    pages: list[SubmissionOCRDebugPageOut]


class SubmissionOCRExtractionOut(BaseModel):
    submission_id: int
    status: str
    page_count: int
    ocr_confidence: float
    duration_ms: int
    pages: list[SubmissionOCRDebugPageOut]


class OcrLabPageOut(SubmissionOCRDebugPageOut):
    selected_language: str | None = None
    selected_subject: str | None = None
    detected_language: str | None = None
    structured_json: dict[str, Any] = {}
    questions: list[dict[str, Any]] = []
    answers: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    equations: list[dict[str, Any]] = []
    chemical_equations: list[dict[str, Any]] = []
    scientific_notation: list[dict[str, Any]] = []
    diagrams: list[dict[str, Any]] = []
    crop_regions: list[dict[str, Any]] = []
    ocr_engine: str | None = None


class OcrLabRunOut(BaseModel):
    run_id: str
    filename: str
    status: str
    language: str
    selected_subject: str | None = None
    detected_language: str | None = None
    page_count: int = 0
    ocr_confidence: float | None = None
    duration_ms: int
    error: str | None = None
    pages: list[OcrLabPageOut] = []


class OcrLabBatchOut(BaseModel):
    status: str
    language: str
    selected_subject: str | None = None
    run_count: int
    success_count: int
    failure_count: int
    runs: list[OcrLabRunOut]


class GradeOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    submission_id: int
    question_id: int
    answer_id: int
    awarded_marks: float
    max_marks: float
    criterion_scores: list[dict[str, Any]]
    strengths: list[str]
    weaknesses: list[str]
    suggestions: list[str]
    confidence_score: float
    teacher_override_marks: float | None
    teacher_comments: str | None
    approved: bool


class SubmissionDetailOut(SubmissionOut):
    answers: list[AnswerOut] = []
    grades: list[GradeOut] = []
    ocr_results: list[OCRResultOut] = []


class GradeOverrideIn(BaseModel):
    teacher_override_marks: float = Field(ge=0)
    teacher_comments: str | None = None
    approved: bool = True


class SubmissionReviewIn(BaseModel):
    grade_id: int
    teacher_override_marks: float = Field(ge=0)
    teacher_comments: str | None = None
    approved: bool = True


class FeedbackIn(BaseModel):
    comments: str = ""


class FeedbackOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    submission_id: int
    comments: str
    approved_final_grade: bool
    created_at: datetime


class PipelineStageLogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    stage: str
    model: str | None = None
    status: str
    started_at: datetime
    finished_at: datetime | None = None
    duration_ms: int | None = None
    confidence: float | None = None
    metadata_json: dict[str, Any] = {}
    error_message: str | None = None


class PipelineRunListOut(BaseModel):
    id: int
    submission_id: int
    assessment_id: int
    submission_name: str
    assessment_title: str
    status: str
    started_at: datetime
    finished_at: datetime | None = None
    total_duration_ms: int | None = None
    overall_confidence: float | None = None
    ocr_time_ms: int | None = None
    mapping_time_ms: int | None = None
    grading_time_ms: int | None = None


class PipelineRunDetailOut(BaseModel):
    id: int
    submission_id: int
    assessment_id: int
    submission_name: str
    assessment_title: str
    status: str
    started_at: datetime
    finished_at: datetime | None = None
    total_duration_ms: int | None = None
    overall_confidence: float | None = None
    ocr_model: str | None = None
    llm_model: str | None = None
    error_message: str | None = None
    stage_logs: list[PipelineStageLogOut] = []


class PerformanceSubmissionOut(BaseModel):
    id: int
    pipeline_run_id: int
    submission_id: int
    assessment_id: int
    submission_name: str
    assessment_title: str
    status: str
    total_duration_ms: int | None = None
    started_at: datetime
    error_message: str | None = None


class PerformanceAnalyticsOut(BaseModel):
    average_ocr_time_ms: float | None = None
    average_mapping_time_ms: float | None = None
    average_grading_time_ms: float | None = None
    average_pipeline_time_ms: float | None = None
    success_rate: float | None = None
    failure_rate: float | None = None
    ocr_confidence: float | None = None
    mapping_confidence: float | None = None
    grading_confidence: float | None = None
    slowest_submissions: list[PerformanceSubmissionOut] = []
    fastest_submissions: list[PerformanceSubmissionOut] = []
    recent_failures: list[PerformanceSubmissionOut] = []


class LogFileSummaryOut(BaseModel):
    name: str
    size_bytes: int
    modified_at: datetime


class LogFileDetailOut(LogFileSummaryOut):
    content: str
    download_url: str
