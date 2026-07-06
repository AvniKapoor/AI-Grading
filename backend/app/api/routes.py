import logging
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.database import get_db
from app.models import Answer, Assessment, Feedback, Grade, OCRResult, Question, Rubric, StudentSubmission, SubmissionStatus
from app.ocr.diagnostics import reset_request_context, set_request_context
from app.ocr import extract_answer_blocks
from app.schemas import (
    AssessmentOut,
    AssessmentBundlePreviewIn,
    AssessmentBundlePreviewOut,
    AssessmentUploadOut,
    FeedbackIn,
    FeedbackOut,
    GradeOut,
    GradeOverrideIn,
    LessonPlannerPreviewIn,
    LessonPlannerPreviewOut,
    LogFileDetailOut,
    LogFileSummaryOut,
    OcrLabBatchOut,
    PerformanceAnalyticsOut,
    PipelineRunDetailOut,
    PipelineRunListOut,
    QuestionOut,
    QuestionsUpdate,
    RubricGenerationOut,
    RubricOut,
    RubricUpdate,
    SubmissionDetailOut,
    SubmissionExtractionOut,
    SubmissionOCRExtractionOut,
    SubmissionOCRDebugOut,
    SubmissionOut,
    SubmissionReviewIn,
)
from app.services.assessment_bundle_service import AssessmentBundleService
from app.services.lesson_planner_service import LessonPlannerService
from app.services.ocr_lab_service import OCRLabService
from app.services.platform import AssessmentService, ExtractionError, SubmissionService

router = APIRouter()
logger = logging.getLogger(__name__)


async def assessment_or_404(db: AsyncSession, assessment_id: int) -> Assessment:
    assessment = await db.get(Assessment, assessment_id)
    if assessment is None:
        raise HTTPException(status_code=404, detail="Assessment not found")
    return assessment


async def assessment_detail_or_404(db: AsyncSession, assessment_id: int) -> Assessment:
    assessment = (
        await db.scalars(
            select(Assessment)
            .options(selectinload(Assessment.questions), selectinload(Assessment.ocr_results))
            .where(Assessment.id == assessment_id)
        )
    ).first()
    if assessment is None:
        raise HTTPException(status_code=404, detail="Assessment not found")
    return assessment


async def submission_or_404(db: AsyncSession, submission_id: int) -> StudentSubmission:
    submission = await db.get(StudentSubmission, submission_id)
    if submission is None:
        raise HTTPException(status_code=404, detail="Submission not found")
    return submission


@router.post("/assessment/upload", response_model=AssessmentUploadOut)
async def upload_assessment(
    file: UploadFile = File(...),
    title: str | None = Form(None),
    subject: str | None = Form(None),
    grade: str | None = Form(None),
    language: str | None = Form(None),
    db: AsyncSession = Depends(get_db),
):
    try:
        assessment = await AssessmentService().upload(db, file, title, subject, grade, language)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"assessment": await assessment_detail_or_404(db, assessment.id)}


@router.post("/assessment/extract", response_model=AssessmentOut)
async def extract_assessment(assessment_id: int = Form(...), db: AsyncSession = Depends(get_db)):
    assessment = await assessment_or_404(db, assessment_id)
    try:
        extracted = await AssessmentService().extract(db, assessment)
        return await assessment_detail_or_404(db, extracted.id)
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/assessment/generate-rubrics", response_model=RubricGenerationOut)
async def generate_assessment_rubrics(assessment_id: int = Form(...), db: AsyncSession = Depends(get_db)):
    assessment = await assessment_or_404(db, assessment_id)
    try:
        rubrics = await AssessmentService().generate_rubrics(db, assessment)
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"assessment_id": assessment.id, "rubrics": rubrics}


@router.post("/lesson-planner/preview", response_model=LessonPlannerPreviewOut)
async def preview_lesson_planner(payload: LessonPlannerPreviewIn):
    try:
        return LessonPlannerService().preview(payload.raw_json, payload.payload, payload.language)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/lesson-planner/import", response_model=AssessmentOut)
async def import_lesson_planner(payload: LessonPlannerPreviewIn, db: AsyncSession = Depends(get_db)):
    try:
        assessment = await LessonPlannerService().import_assessment(db, payload.raw_json, payload.payload, payload.language)
        return await assessment_detail_or_404(db, assessment.id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/assessment-bundle/preview", response_model=AssessmentBundlePreviewOut)
async def preview_assessment_bundle(payload: AssessmentBundlePreviewIn):
    try:
        return AssessmentBundleService().preview(payload.raw_json, payload.payload, payload.language)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/assessment-bundle/import", response_model=AssessmentOut)
async def import_assessment_bundle(payload: AssessmentBundlePreviewIn, db: AsyncSession = Depends(get_db)):
    try:
        assessment = await AssessmentBundleService().import_assessment(db, payload.raw_json, payload.payload, payload.language)
        return await assessment_detail_or_404(db, assessment.id)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/assessments", response_model=list[AssessmentOut])
async def list_assessments(db: AsyncSession = Depends(get_db)):
    return (
        await db.scalars(
            select(Assessment)
            .options(selectinload(Assessment.questions), selectinload(Assessment.ocr_results))
            .order_by(Assessment.created_at.desc())
        )
    ).all()


@router.get("/assessment/{assessment_id}", response_model=AssessmentOut)
async def get_assessment(assessment_id: int, db: AsyncSession = Depends(get_db)):
    assessment = (
        await db.scalars(
            select(Assessment)
            .options(selectinload(Assessment.questions), selectinload(Assessment.ocr_results))
            .where(Assessment.id == assessment_id)
        )
    ).first()
    if assessment is None:
        raise HTTPException(status_code=404, detail="Assessment not found")
    return assessment


@router.get("/assessment/{assessment_id}/full-review")
async def get_assessment_full_review(assessment_id: int, db: AsyncSession = Depends(get_db)):
    assessment = (
        await db.scalars(
            select(Assessment)
            .options(selectinload(Assessment.questions).selectinload(Question.rubric), selectinload(Assessment.ocr_results))
            .where(Assessment.id == assessment_id)
        )
    ).first()
    if assessment is None:
        raise HTTPException(status_code=404, detail="Assessment not found")
    questions = sorted(assessment.questions, key=lambda row: row.order_index)
    return {
        "assessment": assessment,
        "questions": questions,
        "rubrics": [question.rubric for question in questions if question.rubric is not None],
    }


@router.put("/assessment/{assessment_id}/questions", response_model=list[QuestionOut])
async def update_questions(assessment_id: int, payload: QuestionsUpdate, db: AsyncSession = Depends(get_db)):
    await assessment_or_404(db, assessment_id)
    await db.execute(delete(Question).where(Question.assessment_id == assessment_id))
    questions: list[Question] = []
    for index, item in enumerate(payload.questions, start=1):
        data = item.model_dump()
        data["order_index"] = data["order_index"] or index
        question = Question(assessment_id=assessment_id, **data)
        db.add(question)
        questions.append(question)
    await db.commit()
    return questions


@router.get("/assessment/{assessment_id}/rubrics", response_model=list[RubricOut])
async def list_rubrics(assessment_id: int, db: AsyncSession = Depends(get_db)):
    await assessment_or_404(db, assessment_id)
    return (
        await db.scalars(
            select(Rubric).join(Question).where(Question.assessment_id == assessment_id).order_by(Question.order_index)
        )
    ).all()


@router.put("/rubric/{rubric_id}", response_model=RubricOut)
async def update_rubric(rubric_id: int, payload: RubricUpdate, db: AsyncSession = Depends(get_db)):
    rubric = await db.get(Rubric, rubric_id)
    if rubric is None:
        raise HTTPException(status_code=404, detail="Rubric not found")
    for key, value in payload.model_dump().items():
        setattr(rubric, key, value)
    await db.commit()
    await db.refresh(rubric)
    return rubric


@router.post("/submission/upload", response_model=SubmissionOut)
async def upload_submission(
    assessment_id: int = Form(...),
    student_name: str = Form(...),
    student_identifier: str | None = Form(None),
    language: str | None = Form(None),
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    logger.info("submission.upload.route_started", extra={"assessment_id": assessment_id, "student_name": student_name})
    assessment = await assessment_or_404(db, assessment_id)
    try:
        payload = await SubmissionService().upload(db, assessment, student_name, student_identifier, file, language)
        logger.info("submission.upload.route_completed", extra={"submission_id": payload["id"], "assessment_id": payload["assessment_id"]})
        return payload
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("submission.upload.route_failed", extra={"assessment_id": assessment_id, "student_name": student_name})
        raise HTTPException(status_code=500, detail=str(exc) or "Internal Server Error") from exc


@router.post("/ocr-lab/extract", response_model=OcrLabBatchOut)
async def extract_ocr_lab(
    files: list[UploadFile] | None = File(None),
    file: UploadFile | None = File(None),
    language: str | None = Form(None),
    subject: str | None = Form(None),
):
    correlation_id = uuid4().hex[:8]
    tokens = set_request_context(correlation_id, "ocr_lab")
    uploads = [upload for upload in (files or []) if upload and (upload.filename or "").strip()]
    if file is not None and (file.filename or "").strip():
        uploads.append(file)
    if not uploads:
        reset_request_context(tokens)
        raise HTTPException(status_code=400, detail='At least one file is required in "files" or "file".')
    logger.info(
        "ocr.request_received correlation_id=%s request_type=%s file_count=%s language=%s",
        correlation_id,
        "ocr_lab",
        len(uploads),
        language,
    )
    try:
        response = await OCRLabService().extract_batch(uploads, language, subject)
        logger.info("ocr.response_generated correlation_id=%s request_type=%s", correlation_id, "ocr_lab")
        return response
    finally:
        reset_request_context(tokens)


@router.get("/ocr-lab/image/{run_id}")
async def get_ocr_lab_image(run_id: str, page: int = Query(..., ge=1), kind: str = Query("processed")):
    try:
        path = OCRLabService().resolve_image(run_id, page, kind)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(path)


@router.post("/submission/{submission_id:int}/extract-answers", response_model=SubmissionExtractionOut)
async def extract_submission_answers(submission_id: int, db: AsyncSession = Depends(get_db)):
    correlation_id = uuid4().hex[:8]
    tokens = set_request_context(correlation_id, "submission_extract_answers")
    logger.info(
        "ocr.request_received correlation_id=%s request_type=%s submission_id=%s",
        correlation_id,
        "submission_extract_answers",
        submission_id,
    )
    submission = await submission_or_404(db, submission_id)
    try:
        response = await SubmissionService().extract_answers(db, submission)
        logger.info("ocr.response_generated correlation_id=%s request_type=%s submission_id=%s", correlation_id, "submission_extract_answers", submission_id)
        return response
    except ExtractionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("extract_answers failed correlation_id=%s request_type=%s submission_id=%s", correlation_id, "submission_extract_answers", submission_id)
        raise HTTPException(status_code=500, detail=str(exc) or "Internal Server Error") from exc
    finally:
        reset_request_context(tokens)


@router.post("/submission/{submission_id:int}/extract", response_model=SubmissionOCRExtractionOut)
async def extract_submission_ocr(submission_id: int, db: AsyncSession = Depends(get_db)):
    correlation_id = uuid4().hex[:8]
    tokens = set_request_context(correlation_id, "submission_extract")
    logger.info(
        "ocr.request_received correlation_id=%s request_type=%s submission_id=%s",
        correlation_id,
        "submission_extract",
        submission_id,
    )
    submission = await submission_or_404(db, submission_id)
    try:
        response = await SubmissionService().extract_ocr(db, submission)
        logger.info("ocr.response_generated correlation_id=%s request_type=%s submission_id=%s", correlation_id, "submission_extract", submission_id)
        return response
    except ExtractionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("extract_ocr failed correlation_id=%s request_type=%s submission_id=%s", correlation_id, "submission_extract", submission_id)
        raise HTTPException(status_code=500, detail=str(exc) or "Internal Server Error") from exc
    finally:
        reset_request_context(tokens)


@router.post("/submission/{submission_id:int}/map", response_model=SubmissionExtractionOut)
async def map_submission_answers(submission_id: int, db: AsyncSession = Depends(get_db)):
    submission = await submission_or_404(db, submission_id)
    try:
        return await SubmissionService().map_answers(db, submission)
    except ExtractionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("map_answers failed")
        raise HTTPException(status_code=500, detail=str(exc) or "Internal Server Error") from exc


@router.get("/submission/{submission_id:int}/ocr-debug", response_model=SubmissionOCRDebugOut)
async def submission_ocr_debug(submission_id: int, db: AsyncSession = Depends(get_db)):
    await submission_or_404(db, submission_id)
    rows = (
        await db.scalars(
            select(OCRResult)
            .where(OCRResult.submission_id == submission_id)
            .order_by(OCRResult.page_number)
        )
    ).all()
    return {
        "submission_id": submission_id,
        "pages": [
            {
                "page": row.page_number,
                "ocr_text": (row.layout_json or {}).get("raw_text") or row.text,
                "cleaned_text": (row.layout_json or {}).get("cleaned_text") or row.text,
                "text_length": int((row.layout_json or {}).get("text_length") or len(row.text or "")),
                "average_confidence": row.confidence,
                "preprocessing": str((row.layout_json or {}).get("preprocessing") or "unknown"),
                "rotation": int((row.layout_json or {}).get("rotation") or getattr(row, "orientation_degrees", 0) or 0),
                "selected_variant": str((row.layout_json or {}).get("selected_variant") or (row.layout_json or {}).get("preprocessing") or "unknown"),
                "detected_anchors": (row.layout_json or {}).get("detected_anchors") or [anchor.get("display_number") for anchor in ((row.layout_json or {}).get("anchors") or []) if isinstance(anchor, dict)],
                "original_image_path": (row.layout_json or {}).get("source_image_path"),
                "processed_image_path": (row.layout_json or {}).get("processed_image_path"),
                "original_image_url": f"/api/submission/{submission_id}/ocr-debug-image?page={row.page_number}&kind=source",
                "processed_image_url": f"/api/submission/{submission_id}/ocr-debug-image?page={row.page_number}&kind=processed",
                "variants": (row.layout_json or {}).get("ocr_runs") or [],
                "answer_blocks": (row.layout_json or {}).get("answer_blocks") or [],
                "raw_answer_blocks": (row.layout_json or {}).get("raw_answer_blocks") or [],
                "cleanup_corrections": (row.layout_json or {}).get("cleanup_corrections") or [],
                "merged_anchors": (row.layout_json or {}).get("merged_anchors") or [],
                "repaired_anchors": (row.layout_json or {}).get("repaired_anchors") or [],
                "rejected_anchors": (row.layout_json or {}).get("rejected_anchors") or [],
                "timing_breakdown": (row.layout_json or {}).get("timing_breakdown") or {},
                "candidate_run_count": int((row.layout_json or {}).get("candidate_run_count") or 0),
                "fallback_used": bool((row.layout_json or {}).get("fallback_used") or False),
                "diagram_regions": (row.layout_json or {}).get("diagram_regions") or [],
                "reconstructed_lines": (row.layout_json or {}).get("reconstructed_lines") or [],
                "layout_blocks": (row.layout_json or {}).get("layout_blocks") or [],
                "layout_page": (row.layout_json or {}).get("layout_page") or {},
                "projected_raw_text": (row.layout_json or {}).get("projected_raw_text"),
                "projected_cleaned_text": (row.layout_json or {}).get("projected_cleaned_text"),
                "layout_metrics": (row.layout_json or {}).get("layout_metrics") or {},
                "merged_blocks": (row.layout_json or {}).get("merged_blocks") or [],
                "region_runs": (row.layout_json or {}).get("region_runs") or [],
                "merge_diagnostics": (row.layout_json or {}).get("merge_diagnostics") or {},
                "region_coverage": (row.layout_json or {}).get("region_coverage") or {},
                "cleanup_mode": str((row.layout_json or {}).get("cleanup_mode") or "page_minimal"),
            }
            for row in rows
        ],
    }


@router.get("/submission/{submission_id:int}/ocr-debug-image")
async def submission_ocr_debug_image(submission_id: int, page: int, kind: str = "processed", db: AsyncSession = Depends(get_db)):
    await submission_or_404(db, submission_id)
    row = await db.scalar(
        select(OCRResult)
        .where(OCRResult.submission_id == submission_id, OCRResult.page_number == page)
        .order_by(OCRResult.id.desc())
    )
    if row is None:
        raise HTTPException(status_code=404, detail="OCR page not found")
    layout = row.layout_json or {}
    target = layout.get("processed_image_path") if kind == "processed" else layout.get("source_image_path")
    if not isinstance(target, str) or not target.strip():
        raise HTTPException(status_code=404, detail="OCR debug image not found")
    path = Path(target)
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail="OCR debug image not found")
    return FileResponse(path)


@router.post("/submission/grade", response_model=list[GradeOut])
async def grade_submission(
    submission_id: int = Form(...),
    model: str | None = Form(None),
    db: AsyncSession = Depends(get_db),
):
    submission = await submission_or_404(db, submission_id)
    try:
        return await SubmissionService.with_model(model).grade(db, submission)
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/submission/{submission_id:int}/grade", response_model=list[GradeOut])
async def grade_submission_by_id(
    submission_id: int,
    model: str | None = Form(None),
    db: AsyncSession = Depends(get_db),
):
    submission = await submission_or_404(db, submission_id)
    try:
        return await SubmissionService.with_model(model).grade(db, submission)
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/submission/{submission_id:int}", response_model=SubmissionDetailOut)
async def get_submission(submission_id: int, db: AsyncSession = Depends(get_db)):
    submission = (
        await db.scalars(
            select(StudentSubmission)
            .options(
                selectinload(StudentSubmission.assessment).selectinload(Assessment.questions),
                selectinload(StudentSubmission.answers).selectinload(Answer.question),
                selectinload(StudentSubmission.grades),
                selectinload(StudentSubmission.ocr_results),
            )
            .where(StudentSubmission.id == submission_id)
        )
    ).first()
    if submission is None:
        raise HTTPException(status_code=404, detail="Submission not found")
    return SubmissionService().serialize_submission_detail(submission)


@router.put("/grade/{grade_id}/override", response_model=GradeOut)
async def override_grade(grade_id: int, payload: GradeOverrideIn, db: AsyncSession = Depends(get_db)):
    grade = await db.get(Grade, grade_id)
    if grade is None:
        raise HTTPException(status_code=404, detail="Grade not found")
    if payload.teacher_override_marks > grade.max_marks:
        raise HTTPException(status_code=422, detail="Override marks cannot exceed max marks")
    grade.teacher_override_marks = payload.teacher_override_marks
    grade.teacher_comments = payload.teacher_comments
    grade.approved = payload.approved
    await db.commit()
    await db.refresh(grade)
    return grade


@router.put("/submission/{submission_id:int}/review", response_model=GradeOut)
async def review_submission_grade(submission_id: int, payload: SubmissionReviewIn, db: AsyncSession = Depends(get_db)):
    submission = await submission_or_404(db, submission_id)
    grade = await db.get(Grade, payload.grade_id)
    if grade is None or grade.submission_id != submission.id:
        raise HTTPException(status_code=404, detail="Grade not found for submission")
    if payload.teacher_override_marks > grade.max_marks:
        raise HTTPException(status_code=422, detail="Override marks cannot exceed max marks")
    grade.teacher_override_marks = payload.teacher_override_marks
    grade.teacher_comments = payload.teacher_comments
    grade.approved = payload.approved
    if submission.status != SubmissionStatus.approved:
        submission.status = SubmissionStatus.teacher_review
    await db.commit()
    await db.refresh(grade)
    return grade


@router.post("/submission/{submission_id:int}/approve", response_model=FeedbackOut)
async def approve_submission(submission_id: int, payload: FeedbackIn | None = None, db: AsyncSession = Depends(get_db)):
    submission = await submission_or_404(db, submission_id)
    try:
        return await SubmissionService().approve(db, submission, payload.comments if payload else "")
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/analytics")
async def analytics(db: AsyncSession = Depends(get_db)):
    return await SubmissionService().analytics(db)


@router.get("/pipeline-runs", response_model=list[PipelineRunListOut])
async def list_pipeline_runs(db: AsyncSession = Depends(get_db)):
    return await SubmissionService().list_pipeline_runs(db)


@router.get("/pipeline-runs/{pipeline_run_id}", response_model=PipelineRunDetailOut)
async def get_pipeline_run(pipeline_run_id: int, db: AsyncSession = Depends(get_db)):
    row = await SubmissionService().get_pipeline_run(db, pipeline_run_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Pipeline run not found")
    return row


@router.get("/submission/{submission_id:int}/pipeline", response_model=PipelineRunDetailOut)
async def get_submission_pipeline(submission_id: int, db: AsyncSession = Depends(get_db)):
    await submission_or_404(db, submission_id)
    row = await SubmissionService().get_submission_pipeline(db, submission_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Pipeline run not found")
    return row


@router.get("/analytics/performance", response_model=PerformanceAnalyticsOut)
async def performance_analytics(db: AsyncSession = Depends(get_db)):
    return await SubmissionService().performance_analytics(db)


@router.get("/logs", response_model=list[LogFileSummaryOut])
async def list_logs():
    return SubmissionService().list_log_files()


@router.get("/logs/{name}", response_model=LogFileDetailOut)
async def get_log_file(name: str, download: bool = Query(False)):
    try:
        if download:
            allowed = {"app.log", "ocr.log", "mapping.log", "grading.log", "llm.log", "errors.log", "pipeline.jsonl"}
            if name not in allowed:
                raise HTTPException(status_code=400, detail="Unsupported log file")
            path = SubmissionService().settings.report_dir / "logs" / name
            if not path.exists() or not path.is_file():
                raise HTTPException(status_code=404, detail=f"Log file not found: {name}")
            return FileResponse(path, media_type="text/plain", filename=name)
        return SubmissionService().read_log_file(name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Log file not found: {exc.args[0]}") from exc


@router.get("/feedback", response_model=list[FeedbackOut])
async def list_feedback(db: AsyncSession = Depends(get_db)):
    return (await db.scalars(select(Feedback).order_by(Feedback.created_at.desc()))).all()
