import difflib
import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from types import SimpleNamespace
from uuid import uuid4

import cv2
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.llm import LLMClient
from app.llm.prompts import (
    ANSWER_SEMANTIC_MAPPING_SYSTEM,
    ANSWER_SEMANTIC_MAPPING_USER,
    GRADING_SYSTEM,
    GRADING_USER,
    QUESTION_EXTRACTION_SYSTEM,
    QUESTION_EXTRACTION_USER,
    RUBRIC_SYSTEM,
    RUBRIC_USER,
)
from app.grading.matcher import match_answer_blocks
from app.ocr import extract_answer_blocks
from app.ocr.diagnostics import get_correlation_id, get_request_type
from app.models import (
    Answer,
    Assessment,
    AssessmentStatus,
    Feedback,
    Grade,
    OCRResult,
    PipelineRun,
    PipelineStageLog,
    Question,
    Rubric,
    StudentSubmission,
    SubmissionStatus,
)
from app.ocr import OCRPage, PaddleOCRService
from app.services.monitoring_service import PipelineMonitor
from app.utils.files import save_upload
from app.utils.language import detect_language_from_text, normalize_language

logger = logging.getLogger(__name__)

COMMON_VALID_WORDS = {
    "all", "and", "the", "for", "with", "from", "into", "cell", "cells", "plant", "animal", "water",
    "when", "that", "this", "have", "has", "been", "were", "they", "their", "there", "about", "only",
}

INNER_ANSWER_ANCHOR = re.compile(
    r"(?im)(?:^|\n)\s*(?P<anchor>(?:Q(?:uestion)?\.?\s*\d+|Question\s*\d+|(?:MCQ|VSA|SA|LA)\s*[-–]\s*\d+|\d+\s*[\)\].:\-]))\s*(?P<rest>.*)$"
)


@dataclass
class ExtractionError(RuntimeError):
    status_code: int
    phase: str
    detail: str

    def __str__(self) -> str:
        return f"{self.phase}: {self.detail}"


class AssessmentService:
    def __init__(self, settings: Settings | None = None, ocr: PaddleOCRService | None = None, llm: LLMClient | None = None) -> None:
        self.settings = settings or get_settings()
        self.ocr = ocr or PaddleOCRService(self.settings)
        self.llm = llm or LLMClient(self.settings)

    async def upload(
        self,
        db: AsyncSession,
        upload,
        title: str | None = None,
        subject: str | None = None,
        grade: str | None = None,
        language: str | None = None,
    ) -> Assessment:
        path = save_upload(upload, self.settings.upload_dir, self.settings.max_upload_bytes)
        assessment = Assessment(
            assessment_title=title,
            subject=subject,
            grade=grade,
            language=normalize_language(language),
            original_file_path=str(path),
            original_filename=upload.filename or Path(path).name,
            content_type=upload.content_type,
        )
        db.add(assessment)
        await db.commit()
        await db.refresh(assessment)
        return assessment

    async def extract(self, db: AsyncSession, assessment: Assessment) -> Assessment:
        ocr_result = await self.ocr.extract(
            Path(assessment.original_file_path),
            source_kind="assessment",
            language=assessment.language,
        )
        if not ocr_result.full_text.strip():
            raise RuntimeError("Assessment OCR text is empty. Upload a clearer document and try again.")
        await db.execute(delete(OCRResult).where(OCRResult.assessment_id == assessment.id))
        await self._persist_ocr(db, assessment.id, None, "assessment", ocr_result.pages)
        payload = await self.llm.json(
            QUESTION_EXTRACTION_SYSTEM,
            QUESTION_EXTRACTION_USER.format(text=ocr_result.full_text, language=assessment.language),
        )
        questions = payload.get("questions") or []
        if not isinstance(questions, list):
            raise RuntimeError("Question extraction JSON must include a questions array.")
        await db.execute(delete(Question).where(Question.assessment_id == assessment.id))
        await db.flush()
        parents: dict[str, Question] = {}
        extracted_count = 0
        for index, item in enumerate(questions, start=1):
            if not isinstance(item, dict):
                continue
            number = str(item.get("number") or "").strip()
            text = str(item.get("text") or "").strip()
            if not number or not text:
                continue
            parent_number = str(item.get("parent_number") or "").strip() or None
            question = Question(
                assessment_id=assessment.id,
                parent_question_id=parents[parent_number].id if parent_number and parent_number in parents else None,
                number=number,
                text=text,
                marks=max(0.0, float(item.get("marks") or 0)),
                question_type=str(item.get("type") or "unknown"),
                order_index=index,
            )
            if question.marks <= 0:
                question.marks = 1.0
            db.add(question)
            await db.flush()
            parents[number] = question
            extracted_count += 1
        if extracted_count == 0:
            raise RuntimeError("No questions were extracted from OCR text.")
        assessment.assessment_title = payload.get("assessment_title") or assessment.assessment_title
        assessment.subject = payload.get("subject") or assessment.subject
        assessment.grade = payload.get("grade") or assessment.grade
        assessment.total_marks = float(payload["total_marks"]) if payload.get("total_marks") is not None else None
        instructions = payload.get("instructions")
        assessment.instructions = "\n".join(instructions) if isinstance(instructions, list) else instructions
        assessment.extracted_text = ocr_result.full_text
        assessment.detected_language = detect_language_from_text(ocr_result.full_text, assessment.language)
        assessment.extracted_json = payload
        assessment.status = AssessmentStatus.extracted
        await db.commit()
        await db.refresh(assessment)
        return assessment

    async def generate_rubrics(self, db: AsyncSession, assessment: Assessment) -> list[Rubric]:
        questions = (await db.scalars(select(Question).where(Question.assessment_id == assessment.id).order_by(Question.order_index))).all()
        if not questions:
            raise RuntimeError("Teacher-reviewed questions are required before rubric generation.")
        await db.execute(delete(Rubric).where(Rubric.question_id.in_([question.id for question in questions])))
        rubrics: list[Rubric] = []
        for question in questions:
            data = await self.llm.json(
                RUBRIC_SYSTEM,
                RUBRIC_USER.format(
                    number=question.number,
                    text=question.text,
                    question_type=question.question_type,
                    marks=question.marks,
                    language=assessment.detected_language or assessment.language,
                ),
            )
            criteria = data.get("marking_criteria") if isinstance(data.get("marking_criteria"), list) else []
            rubric = Rubric(
                question_id=question.id,
                learning_objective=str(data.get("learning_objective") or ""),
                keywords=data.get("keywords") if isinstance(data.get("keywords"), list) else [],
                expected_concepts=data.get("expected_concepts") if isinstance(data.get("expected_concepts"), list) else [],
                marking_criteria=criteria,
                partial_marking=data.get("partial_marking") if isinstance(data.get("partial_marking"), list) else [],
                model_answer=str(data.get("model_answer") or ""),
                total_marks=question.marks,
            )
            db.add(rubric)
            rubrics.append(rubric)
        assessment.status = AssessmentStatus.rubrics_ready
        await db.commit()
        return rubrics

    async def _persist_ocr(self, db: AsyncSession, assessment_id: int | None, submission_id: int | None, source_kind: str, pages: list[OCRPage]) -> None:
        helper = SubmissionService(self.settings, self.ocr, self.llm)
        raw_extracted_blocks = extract_answer_blocks(
            helper._structured_pages_payload(pages, use_cleaned=False),
            submission_id=submission_id or 0,
            anchors_override=[anchor for page in pages for anchor in (page.anchors or [])],
        ).to_dict()["answer_blocks"]
        vocabulary = set()
        extracted_blocks = helper._cleanup_answer_blocks(raw_extracted_blocks, vocabulary, sum(page.confidence for page in pages) / len(pages) if pages else 0.0)
        page_lookup = {page.page: page for page in pages}
        raw_lookup = {(str(block.get("display_number") or ""), int(block.get("start_page") or 0)): block for block in raw_extracted_blocks if isinstance(block, dict)}

        def enrich_block(block: dict[str, Any]) -> dict[str, Any]:
            primary_page = int(block.get("primary_page_number") or block.get("start_page") or 0)
            page = page_lookup.get(primary_page)
            page_blocks = [
                {
                    "reading_order": ocr_block.reading_order,
                    "bbox": ocr_block.bbox,
                }
                for ocr_block in (page.blocks if page else [])
            ]
            bounding_box = SubmissionService(self.settings, self.ocr, self.llm)._bbox_from_line_range(block.get("line_range"), page_blocks)
            raw_block = raw_lookup.get((str(block.get("display_number") or ""), int(block.get("start_page") or 0)), {})
            return {
                **block,
                "raw_text": str(raw_block.get("raw_text") or raw_block.get("answer_text") or block.get("raw_text") or ""),
                "cleaned_text": str(block.get("cleaned_text") or block.get("answer_text") or ""),
                "bounding_box": bounding_box,
                "cleanup_corrections": block.get("cleanup_corrections") if isinstance(block.get("cleanup_corrections"), list) else (page.cleanup_corrections if page else []),
                "cleanup_confidence": float(block.get("cleanup_confidence") or 0.0),
                "processed_image_path": page.processed_image_path if page else None,
                "source_image_path": page.source_image_path if page else None,
            }

        extracted_blocks = [enrich_block(block) for block in extracted_blocks if isinstance(block, dict)]
        raw_extracted_blocks = [enrich_block(block) for block in raw_extracted_blocks if isinstance(block, dict)]
        for page in pages:
            selected_run = next((run for run in page.ocr_runs if run.get("selected_variant")), page.ocr_runs[0] if page.ocr_runs else {})
            db.add(
                OCRResult(
                    assessment_id=assessment_id,
                    submission_id=submission_id,
                    source_kind=source_kind,
                    page_number=page.page,
                    text=page.text,
                    confidence=page.confidence,
                    orientation_degrees=page.orientation_degrees,
                    layout_json={
                        "preprocessing": page.preprocessing,
                        "selected_variant": page.preprocessing,
                        "rotation": int(selected_run.get("rotation") or page.orientation_degrees or 0),
                        "deskew_angle": float(selected_run.get("deskew_angle") or 0.0),
                        "resize_factor": float(selected_run.get("resize_factor") or 1.0),
                        "crop_box": selected_run.get("crop_box") or [],
                        "detected_anchors": [str(anchor.get("display_number") or "") for anchor in (page.anchors or []) if str(anchor.get("display_number") or "")],
                        "anchors": page.anchors,
                        "selected_variant_anchors": page.selected_variant_anchors,
                        "merged_anchors": page.merged_anchors,
                        "repaired_anchors": page.repaired_anchors,
                        "rejected_anchors": page.rejected_anchors,
                        "structured_ocr": page.structured_ocr,
                        "raw_text": page.raw_text or page.text,
                        "cleaned_text": page.cleaned_text or page.text,
                        "cleanup_corrections": page.cleanup_corrections,
                        "selected_language": page.selected_language,
                        "detected_language": page.detected_language,
                        "source_image_path": page.source_image_path,
                        "processed_image_path": page.processed_image_path,
                        "text_length": page.text_length,
                        "timing_breakdown": page.timing_breakdown,
                        "candidate_run_count": page.candidate_run_count,
                        "fallback_used": page.fallback_used,
                        "diagram_regions": page.diagram_regions,
                        "reconstructed_lines": page.reconstructed_lines,
                        "layout_blocks": page.layout_blocks,
                        "layout_page": page.layout_page,
                        "projected_raw_text": page.projected_raw_text,
                        "projected_cleaned_text": page.projected_cleaned_text,
                        "layout_metrics": page.layout_metrics,
                        "vision_assist_used": page.vision_assist_used,
                        "vision_regions": page.vision_regions,
                        "vision_merge_diagnostics": page.vision_merge_diagnostics,
                        "cleanup_mode": page.cleanup_mode,
                        "ocr_runs": page.ocr_runs,
                        "answer_blocks": [block for block in extracted_blocks if page.page in (block.get("page_numbers") or [])],
                        "raw_answer_blocks": [block for block in raw_extracted_blocks if page.page in (block.get("page_numbers") or [])],
                        "blocks": [
                            {
                                "text": block.text,
                                "confidence": block.confidence,
                                "bbox": block.bbox,
                                "reading_order": block.reading_order,
                            }
                            for block in page.blocks
                        ],
                    },
                    tables_json=page.tables,
                )
            )


class SubmissionService:
    GRADING_MODELS = {"qwen2.5:3b", "qwen2.5:7b-instruct", "gemma3:4b", "llama3:8b", "qwen3:latest"}

    def __init__(self, settings: Settings | None = None, ocr: PaddleOCRService | None = None, llm: LLMClient | None = None) -> None:
        self.settings = settings or get_settings()
        self.ocr = ocr or PaddleOCRService(self.settings)
        self.llm = llm or LLMClient(self.settings)
        self.monitor = PipelineMonitor(self.settings)

    @classmethod
    def with_model(cls, model: str | None = None) -> "SubmissionService":
        service = cls()
        selected = str(model or "").strip()
        if selected:
            if selected not in cls.GRADING_MODELS:
                raise RuntimeError(f"Unsupported grading model: {selected}")
            service.settings = service.settings.model_copy(update={"ollama_model": selected})
            service.llm = LLMClient(service.settings)
            service.monitor = PipelineMonitor(service.settings)
        return service

    async def upload(
        self,
        db: AsyncSession,
        assessment: Assessment,
        student_name: str,
        student_identifier: str | None,
        upload,
        language: str | None = None,
    ) -> dict[str, Any]:
        logger.info(
            "submission.upload.route_started",
            extra={"assessment_id": assessment.id, "student_name": student_name},
        )
        self._write_file_log(
            "app",
            {
                "event": "submission_upload_route_started",
                "assessment_id": assessment.id,
                "student_name": student_name,
                "error": None,
            },
        )
        path = save_upload(upload, self.settings.upload_dir, self.settings.max_upload_bytes)
        original_filename = upload.filename or Path(path).name
        content_type = upload.content_type or ""
        logger.info(
            "submission.upload.file_saved",
            extra={"assessment_id": assessment.id, "path": str(path), "filename": original_filename},
        )
        self._write_file_log(
            "app",
            {
                "event": "submission_upload_file_saved",
                "assessment_id": assessment.id,
                "path": str(path),
                "filename": original_filename,
                "error": None,
            },
        )
        resolved_student_identifier = self._default_student_identifier(student_name, student_identifier)
        submission = StudentSubmission(
            assessment_id=assessment.id,
            student_name=student_name,
            student_identifier=resolved_student_identifier,
            language=normalize_language(language, normalize_language(assessment.language)),
            original_file_path=str(path),
            original_filename=original_filename,
            content_type=content_type,
        )
        try:
            logger.info(
                "submission.upload.db_insert_started",
                extra={"assessment_id": assessment.id, "student_name": student_name},
            )
            self._write_file_log(
                "app",
                {
                    "event": "submission_upload_db_insert_started",
                    "assessment_id": assessment.id,
                    "student_name": student_name,
                    "error": None,
                },
            )
            db.add(submission)
            await db.flush()
            response = {
                "id": submission.id,
                "assessment_id": submission.assessment_id,
                "student_name": submission.student_name,
                "student_identifier": submission.student_identifier,
                "language": submission.language,
                "detected_language": submission.detected_language,
                "original_file_path": submission.original_file_path,
                "original_filename": original_filename,
                "status": submission.status.value if isinstance(submission.status, SubmissionStatus) else SubmissionStatus.uploaded.value,
                "extracted_text": submission.extracted_text,
                "created_at": submission.created_at,
            }
            submission_id = int(submission.id)
            assessment_id = int(submission.assessment_id)
            await db.commit()
            logger.info(
                "submission.upload.db_insert_committed",
                extra={"submission_id": submission_id, "assessment_id": assessment_id},
            )
            self._write_file_log(
                "app",
                {
                    "event": "submission_upload_db_insert_committed",
                    "submission_id": submission_id,
                    "assessment_id": assessment_id,
                    "error": None,
                },
            )
            persisted = await db.get(StudentSubmission, submission_id) if hasattr(db, "get") else submission
            if persisted is None:
                logger.error(
                    "submission.upload.readback_missing",
                    extra={"submission_id": submission_id, "assessment_id": assessment_id},
                )
                raise RuntimeError("Saved submission could not be verified.")
            self._write_file_log(
                "app",
                {
                    "event": "submission_upload_readback_verified",
                    "submission_id": submission_id,
                    "assessment_id": assessment_id,
                    "error": None,
                },
            )
        except Exception as exc:
            await db.rollback()
            logger.exception(
                "submission.upload.failed",
                extra={"assessment_id": assessment.id, "student_name": student_name},
            )
            self._write_file_log(
                "app",
                {
                    "event": "submission_upload_failed",
                    "assessment_id": assessment.id,
                    "student_name": student_name,
                    "error": str(exc),
                },
            )
            raise RuntimeError("Unable to save student submission.") from exc
        try:
            pipeline = await self.monitor.get_or_create_pipeline(db, submission_id, assessment_id)
            async with self.monitor.stage(
                db,
                pipeline.id if pipeline else None,
                "upload",
                metadata={"filename": original_filename, "content_type": content_type},
            ) as stage:
                await stage.complete(status="completed")
            await db.commit()
            self._write_file_log(
                "app",
                {
                    "event": "submission_upload_pipeline_logged",
                    "submission_id": submission_id,
                    "assessment_id": assessment_id,
                    "error": None,
                },
            )
        except Exception as exc:
            await db.rollback()
            logger.exception(
                "submission.upload.pipeline_logging_failed",
                extra={"submission_id": submission_id, "assessment_id": assessment_id},
            )
            self._write_file_log(
                "app",
                {
                    "event": "submission_upload_pipeline_logging_failed",
                    "submission_id": submission_id,
                    "assessment_id": assessment_id,
                    "error": str(exc),
                },
            )
        logger.info(
            "submission.upload.route_completed",
            extra={"submission_id": response["id"], "assessment_id": response["assessment_id"]},
        )
        self._write_file_log(
            "app",
            {
                "event": "submission_upload_route_completed",
                "submission_id": response["id"],
                "assessment_id": response["assessment_id"],
                "error": None,
            },
        )
        return response

    def _default_student_identifier(self, student_name: str, student_identifier: str | None) -> str:
        value = str(student_identifier or "").strip()
        if value:
            return value
        slug = re.sub(r"[^a-z0-9]+", "-", student_name.strip().lower()).strip("-")
        return slug or "student"

    async def extract_answers(self, db: AsyncSession, submission: StudentSubmission) -> dict[str, Any]:
        await self.extract_ocr(db, submission)
        refreshed = await db.get(StudentSubmission, submission.id) if hasattr(db, "get") else submission
        return await self.map_answers(db, refreshed)

    async def extract_ocr(self, db: AsyncSession, submission: StudentSubmission) -> dict[str, Any]:
        submission_id = submission.id
        assessment_id = submission.assessment_id
        correlation_id = get_correlation_id() or uuid4().hex[:8]
        request_type = get_request_type() or "submission_extract"
        start = time.perf_counter()
        pipeline = await self.monitor.get_or_create_pipeline(db, submission_id, assessment_id)
        pipeline_id = pipeline.id if pipeline else None
        logger.info(
            "submission.extract.started correlation_id=%s request_type=%s submission_id=%s assessment_id=%s",
            correlation_id,
            request_type,
            submission_id,
            assessment_id,
        )
        try:
            file_path = self._validate_submission_file(submission, correlation_id)
            logger.info(
                "submission.extract.file_resolved correlation_id=%s request_type=%s submission_id=%s file_path=%s",
                correlation_id,
                request_type,
                submission_id,
                file_path,
            )

            try:
                logger.info(
                    "submission.extract.ocr_start correlation_id=%s request_type=%s submission_id=%s language=%s",
                    correlation_id,
                    request_type,
                    submission_id,
                    submission.language,
                )
                ocr_result = await self.ocr.extract(
                    file_path,
                    source_kind="submission",
                    submission_id=submission_id,
                    language=submission.language,
                )
                logger.info(
                    "submission.extract.ocr_finish correlation_id=%s request_type=%s submission_id=%s page_count=%s duration_ms=%s",
                    correlation_id,
                    request_type,
                    submission_id,
                    len(ocr_result.pages),
                    self._elapsed_ms(start),
                )
            except ExtractionError:
                raise
            except Exception as exc:
                raise self._phase_error(500, "Running OCR", "OCR failed for the uploaded answer sheet.", submission_id, correlation_id, exc) from exc
            if not ocr_result.full_text.strip():
                raise self._phase_error(422, "Running OCR", "OCR text is empty for this submission.", submission_id, correlation_id)

            questions = (
                await db.scalars(select(Question).where(Question.assessment_id == assessment_id).order_by(Question.order_index))
            ).all()
            rubrics = (await db.scalars(select(Rubric).join(Question).where(Question.assessment_id == assessment_id))).all() if questions else []
            self._reconcile_submission_anchors(ocr_result.pages, questions)
            vocabulary = self._assessment_vocabulary(questions, rubrics)
            for page in ocr_result.pages:
                raw_text = page.raw_text or page.text
                page.raw_text = raw_text
                page.cleaned_text = raw_text
                page.text = raw_text
                page.text_length = len(raw_text)

            preprocessing_metadata = {
                "page_count": len(ocr_result.pages),
                "variants": [
                    {
                        "page": page.page,
                        "selected_preprocessing": page.preprocessing,
                        "duration_ms": page.preprocessing_duration_ms,
                        "ocr_runs": page.ocr_runs,
                    }
                    for page in ocr_result.pages
                ],
            }
            raw_answer_block_result = extract_answer_blocks(
                self._structured_pages_payload(ocr_result.pages, use_cleaned=False),
                submission_id=submission_id,
                anchors_override=[anchor for page in ocr_result.pages for anchor in (page.anchors or [])],
            )
            raw_answer_blocks = self._trim_contaminated_answer_blocks(
                [block for block in raw_answer_block_result.to_dict()["answer_blocks"]]
            )
            answer_blocks = self._cleanup_answer_blocks(raw_answer_blocks, vocabulary, ocr_result.average_confidence)
            for page in ocr_result.pages:
                page.cleanup_corrections = [
                    correction
                    for block in answer_blocks
                    for correction in (block.get("cleanup_corrections") or [])
                    if page.page in (block.get("page_numbers") or [])
                ]
            async with self.monitor.stage(db, pipeline_id, "image_preprocessing", model="paddleocr", metadata=preprocessing_metadata) as stage:
                await stage.complete(
                    confidence=ocr_result.average_confidence,
                    metadata={
                        "page_count": len(ocr_result.pages),
                        "selected_variants": [page.preprocessing for page in ocr_result.pages],
                        "total_duration_ms": sum(page.preprocessing_duration_ms for page in ocr_result.pages),
                    },
                    model="paddleocr",
                )
            async with self.monitor.stage(
                db,
                pipeline_id,
                "ocr",
                model="paddleocr",
                metadata={"page_count": len(ocr_result.pages)},
            ) as stage:
                await stage.complete(
                    confidence=ocr_result.average_confidence,
                    metadata={
                        "page_count": len(ocr_result.pages),
                        "text_length": len(ocr_result.full_text),
                        "ocr_confidence": ocr_result.average_confidence,
                        "total_duration_ms": sum(page.ocr_duration_ms for page in ocr_result.pages),
                    },
                    model="paddleocr",
                )
            async with self.monitor.stage(db, pipeline_id, "ocr_post_processing", model="paddleocr") as stage:
                await stage.complete(
                    confidence=ocr_result.average_confidence,
                    metadata={
                        "page_count": len(ocr_result.pages),
                        "text_length": len(ocr_result.full_text),
                        "total_duration_ms": sum(page.postprocess_duration_ms for page in ocr_result.pages),
                    },
                    model="paddleocr",
                )

            try:
                async with self.monitor.stage(db, pipeline_id, "database_save", metadata={"operation": "persist_ocr_results"}) as stage:
                    await db.execute(delete(OCRResult).where(OCRResult.submission_id == submission_id))
                    await AssessmentService(self.settings, self.ocr, self.llm)._persist_ocr(db, None, submission_id, "submission", ocr_result.pages)
                    await stage.complete(metadata={"operation": "persist_ocr_results", "page_count": len(ocr_result.pages)})
            except Exception as exc:
                raise self._phase_error(500, "Persisting OCR", "Unable to save OCR results for this submission.", submission_id, correlation_id, exc) from exc

            submission.extracted_text = ocr_result.full_text
            submission.detected_language = detect_language_from_text(ocr_result.full_text, submission.language)
            submission.status = SubmissionStatus.ocr_complete
            await db.commit()
            payload = {
                "submission_id": submission_id,
                "status": submission.status.value,
                "page_count": len(ocr_result.pages),
                "ocr_confidence": ocr_result.average_confidence,
                "duration_ms": self._elapsed_ms(start),
                "pages": [
                    {
                        "page": page.page,
                        "ocr_text": page.raw_text or page.text,
                        "cleaned_text": page.cleaned_text or page.text,
                        "text_length": page.text_length,
                        "average_confidence": page.confidence,
                        "preprocessing": page.preprocessing,
                        "original_image_path": page.source_image_path,
                        "processed_image_path": page.processed_image_path,
                        "original_image_url": f"/api/submission/{submission_id}/ocr-debug-image?page={page.page}&kind=source",
                        "processed_image_url": f"/api/submission/{submission_id}/ocr-debug-image?page={page.page}&kind=processed",
                        "variants": page.ocr_runs,
                        "answer_blocks": [block for block in answer_blocks if page.page in (block.get("page_numbers") or [])],
                        "raw_answer_blocks": [block for block in raw_answer_blocks if page.page in (block.get("page_numbers") or [])],
                        "cleanup_corrections": page.cleanup_corrections,
                        "timing_breakdown": page.timing_breakdown,
                        "candidate_run_count": page.candidate_run_count,
                        "fallback_used": page.fallback_used,
                        "diagram_regions": page.diagram_regions,
                        "vision_assist_used": page.vision_assist_used,
                        "vision_regions": page.vision_regions,
                        "vision_merge_diagnostics": page.vision_merge_diagnostics,
                    }
                    for page in ocr_result.pages
                ],
            }
            async with self.monitor.stage(db, pipeline_id, "final_response", metadata={"status": submission.status.value}) as stage:
                await stage.complete(
                    confidence=ocr_result.average_confidence,
                    metadata={"status": submission.status.value, "page_count": len(payload["pages"]), "duration_ms": self._elapsed_ms(start)},
                )
            self._write_file_log(
                "ocr",
                {
                    "submission_id": submission_id,
                    "assessment_id": assessment_id,
                    "model": "paddleocr",
                    "duration_ms": self._elapsed_ms(start),
                    "page_count": len(ocr_result.pages),
                    "confidence": ocr_result.average_confidence,
                    "pages": [
                        {
                            "page_number": page.page,
                            "selected_variant": page.preprocessing,
                            "rotation": next((run.get("rotation") for run in page.ocr_runs if run.get("selected_variant")), 0),
                            "deskew_angle": next((run.get("deskew_angle") for run in page.ocr_runs if run.get("selected_variant")), 0.0),
                            "detected_anchors": [str(anchor.get("display_number") or "") for anchor in (page.anchors or []) if str(anchor.get("display_number") or "")],
                            "answer_blocks_count": len([block for block in answer_blocks if page.page in (block.get("page_numbers") or [])]),
                        }
                        for page in ocr_result.pages
                    ],
                    "error": None,
                },
            )
            logger.info(
                "submission.extract.completed correlation_id=%s request_type=%s submission_id=%s assessment_id=%s duration_ms=%s",
                correlation_id,
                request_type,
                submission_id,
                assessment_id,
                self._elapsed_ms(start),
            )
            return payload
        except ExtractionError:
            await db.rollback()
            self._write_file_log(
                "ocr_mapping",
                {
                    "submission_id": submission_id,
                    "assessment_id": assessment_id,
                    "duration_ms": self._elapsed_ms(start),
                    "error": "Extraction failed",
                },
            )
            await self.monitor.fail_pipeline(db, pipeline_id, "Extraction failed")
            await db.commit()
            raise
        except Exception as exc:
            logger.exception(
                "extract_answers failed correlation_id=%s request_type=%s submission_id=%s assessment_id=%s duration_ms=%s",
                correlation_id,
                request_type,
                submission_id,
                assessment_id,
                self._elapsed_ms(start),
            )
            await db.rollback()
            await self.monitor.fail_pipeline(db, pipeline_id, "Unexpected submission extraction failure.")
            await db.commit()
            raise self._phase_error(500, "Extraction failed", "Unexpected submission extraction failure.", submission_id, correlation_id, exc) from exc

    async def map_answers(self, db: AsyncSession, submission: StudentSubmission) -> dict[str, Any]:
        submission_id = submission.id
        assessment_id = submission.assessment_id
        correlation_id = uuid4().hex[:8]
        start = time.perf_counter()
        pipeline = await self.monitor.get_or_create_pipeline(db, submission_id, assessment_id)
        pipeline_id = pipeline.id if pipeline else None
        rows = (
            await db.scalars(
                select(OCRResult)
                .where(OCRResult.submission_id == submission_id)
                .order_by(OCRResult.page_number)
            )
        ).all()
        if not rows:
            raise RuntimeError("OCR results are required before answer mapping.")
        questions = (
            await db.scalars(select(Question).where(Question.assessment_id == assessment_id).order_by(Question.order_index))
        ).all()
        if not questions:
            raise RuntimeError("Assessment questions must exist before mapping student answers.")
        ocr_result = self._ocr_result_from_rows(rows)
        raw_answer_block_result = extract_answer_blocks(
            self._structured_pages_payload(ocr_result.pages, use_cleaned=False),
            submission_id=submission_id,
            anchors_override=[anchor for page in ocr_result.pages for anchor in (getattr(page, "anchors", []) or [])],
        )
        raw_answer_blocks = self._trim_contaminated_answer_blocks(
            [block for block in raw_answer_block_result.to_dict()["answer_blocks"]]
        )
        answer_blocks = self._cleanup_answer_blocks(
            raw_answer_blocks,
            self._assessment_vocabulary(
                questions,
                (await db.scalars(select(Rubric).join(Question).where(Question.assessment_id == assessment_id))).all(),
            ),
            ocr_result.average_confidence,
        )
        try:
            mappings, llm_mapping_meta = await self._map_answers(
                questions,
                ocr_result,
                submission_id,
                correlation_id,
                submission.detected_language or submission.language,
                answer_blocks=answer_blocks,
            )
            raw_mappings = self._regex_map_answers(
                questions,
                [self._normalize_page(page, use_cleaned=False) for page in ocr_result.pages],
                answer_blocks=raw_answer_blocks,
            )
            mapping_stats = self._mapping_stats(mappings)
            self._write_file_log(
                "mapping",
                {
                    "submission_id": submission_id,
                    "assessment_id": assessment_id,
                    "model": llm_mapping_meta.get("model"),
                    "duration_ms": self._elapsed_ms(start),
                    "mapped_questions": mapping_stats["mapped_questions"],
                    "missing_questions": mapping_stats["missing_questions"],
                    "confidence": mapping_stats["average_confidence"],
                    "matched_display_numbers": [block.get("display_number") for block in answer_blocks],
                    "missing_display_numbers": [
                        str(index)
                        for index, question in enumerate(sorted(questions, key=lambda item: item.order_index), start=1)
                        if not str(mappings.get(question.id, {}).get("answer_text") or "").strip()
                    ],
                    "results": {
                        question.number: {
                            "match_tier": mappings.get(question.id, {}).get("match_tier"),
                            "reason": mappings.get(question.id, {}).get("mapping_reason"),
                        }
                        for question in questions
                    },
                    "error": None,
                },
            )
            async with self.monitor.stage(db, pipeline_id, "answer_mapping", metadata=mapping_stats) as stage:
                await stage.complete(confidence=mapping_stats["average_confidence"], metadata=mapping_stats)
            if llm_mapping_meta.get("used"):
                async with self.monitor.stage(
                    db,
                    pipeline_id,
                    "llm_mapping",
                    model=llm_mapping_meta.get("model"),
                    metadata=llm_mapping_meta,
                ) as stage:
                    await stage.complete(
                        confidence=llm_mapping_meta.get("average_confidence"),
                        metadata=llm_mapping_meta,
                        model=llm_mapping_meta.get("model"),
                    )
            async with self.monitor.stage(db, pipeline_id, "database_save", metadata={"operation": "persist_answer_mappings"}) as stage:
                await db.execute(delete(Answer).where(Answer.submission_id == submission_id))
                for question in questions:
                    mapping = mappings.get(
                        question.id,
                        {"answer_text": "", "confidence": 0.1, "page_numbers": [], "match_tier": "missing", "mapping_reason": "no answer mapped"},
                    )
                    answer = Answer(
                        submission_id=submission_id,
                        question_id=question.id,
                        raw_answer_text=str(raw_mappings.get(question.id, {}).get("answer_text") or mapping.get("answer_text") or ""),
                        answer_text=str(mapping.get("answer_text") or ""),
                        confidence=max(0.0, min(float(mapping.get("confidence") or 0.1), 1.0)),
                        page_numbers=self._normalize_page_numbers(mapping.get("page_numbers"), ocr_result.pages),
                        match_tier=str(mapping.get("match_tier") or "missing"),
                        mapping_reason=str(mapping.get("mapping_reason") or ""),
                    )
                    db.add(answer)
                submission.status = SubmissionStatus.answers_matched
                await db.commit()
                answers = (
                    await db.scalars(
                        select(Answer)
                        .where(Answer.submission_id == submission_id)
                        .order_by(Answer.id)
                    )
                ).all()
                question_by_id = {question.id: question for question in questions}
                await stage.complete(metadata={"operation": "persist_answer_mappings", "answer_count": len(answers)})
            payload = {
                "submission_id": submission_id,
                "status": submission.status.value,
                "answers": [
                    {
                        "id": answer.id,
                        "submission_id": answer.submission_id,
                        "question_id": answer.question_id,
                        "question_number": question_by_id[answer.question_id].number,
                        "display_number": question_by_id[answer.question_id].number,
                        "question_text": question_by_id[answer.question_id].text,
                        "raw_answer_text": answer.raw_answer_text or "",
                        "answer_text": answer.answer_text or "",
                        "confidence": answer.confidence,
                        "mapping_confidence": answer.confidence,
                        "page_numbers": answer.page_numbers or [],
                        "page_references": answer.page_numbers or [],
                        "match_tier": answer.match_tier or "missing",
                        "mapping_reason": answer.mapping_reason or "",
                    }
                    for answer in answers
                    if answer.question_id in question_by_id
                ],
            }
            return payload
        except Exception as exc:
            await db.rollback()
            await self.monitor.fail_pipeline(db, pipeline_id, "Answer mapping failed")
            await db.commit()
            if isinstance(exc, ExtractionError):
                raise
            raise self._phase_error(500, "Mapping answers", "Answer mapping failed for this submission.", submission_id, correlation_id, exc) from exc

    async def grade(self, db: AsyncSession, submission: StudentSubmission) -> list[dict[str, Any]]:
        pipeline = await self.monitor.get_or_create_pipeline(db, submission.id, submission.assessment_id)
        pipeline_id = pipeline.id if pipeline else None
        started = time.perf_counter()
        try:
            answers = (await db.scalars(select(Answer).where(Answer.submission_id == submission.id).order_by(Answer.id))).all()
            if not answers:
                raise RuntimeError("Mapped answers are required before grading.")
            question_ids = [answer.question_id for answer in answers]
            questions = (
                await db.scalars(select(Question).where(Question.id.in_(question_ids)).order_by(Question.order_index))
            ).all()
            rubrics = (await db.scalars(select(Rubric).where(Rubric.question_id.in_(question_ids)))).all()
            assessment = await db.get(Assessment, submission.assessment_id) if hasattr(db, "get") else None
            assessment_guidance = self._assessment_guidance(assessment)
            question_by_id = {question.id: question for question in questions}
            rubric_by_question_id = {rubric.question_id: rubric for rubric in rubrics}
            async with self.monitor.stage(db, pipeline_id, "database_save", metadata={"operation": "clear_existing_grades"}) as stage:
                await db.execute(delete(Grade).where(Grade.submission_id == submission.id))
                await stage.complete(metadata={"operation": "clear_existing_grades"})
            grade_payloads: list[dict[str, Any]] = []
            grading_confidences: list[float] = []
            awarded_marks: list[float] = []
            for answer in answers:
                question = question_by_id.get(answer.question_id)
                rubric = rubric_by_question_id.get(answer.question_id)
                if question is None:
                    raise RuntimeError(f"Question {answer.question_id} was not found.")
                if rubric is None:
                    raise RuntimeError(f"Question {question.number} has no rubric.")
                if str(answer.match_tier or "") == "needs_review":
                    async with self.monitor.stage(
                        db,
                        pipeline_id,
                        "llm_grading",
                        metadata={"question_id": answer.question_id, "mode": "review_required", "prompt_type": "review_required"},
                    ) as stage:
                        grade = self._review_placeholder_grade(
                            answer,
                            question,
                            "Automatic grading skipped: answer requires review.",
                        )
                        grade.submission_id = submission.id
                        grade.question_id = answer.question_id
                        grade.answer_id = answer.id
                        db.add(grade)
                        await db.flush()
                        payload = self._serialize_grade(grade)
                        grade_payloads.append(payload)
                        grading_confidences.append(grade.confidence_score)
                        awarded_marks.append(grade.awarded_marks)
                        await stage.complete(
                            confidence=grade.confidence_score,
                            metadata={
                                "question_id": answer.question_id,
                                "mode": "review_required",
                                "awarded_marks": grade.awarded_marks,
                                "max_marks": grade.max_marks,
                            },
                        )
                    continue
                deterministic_grade = self._grade_mcq_if_applicable(answer, question, rubric)
                if deterministic_grade is not None:
                    async with self.monitor.stage(
                        db,
                        pipeline_id,
                        "llm_grading",
                        metadata={"question_id": answer.question_id, "mode": "deterministic_mcq", "prompt_type": "deterministic_mcq"},
                    ) as stage:
                        grade = deterministic_grade
                        grade.submission_id = submission.id
                        grade.question_id = answer.question_id
                        grade.answer_id = answer.id
                        db.add(grade)
                        await db.flush()
                        payload = self._serialize_grade(grade)
                        grade_payloads.append(payload)
                        grading_confidences.append(grade.confidence_score)
                        awarded_marks.append(grade.awarded_marks)
                        await stage.complete(
                            confidence=grade.confidence_score,
                            metadata={
                                "question_id": answer.question_id,
                                "mode": "deterministic_mcq",
                                "awarded_marks": grade.awarded_marks,
                                "max_marks": grade.max_marks,
                            },
                        )
                    continue
                rubric_json = {
                    "learning_objective": rubric.learning_objective,
                    "keywords": rubric.keywords,
                    "expected_concepts": rubric.expected_concepts,
                    "marking_criteria": rubric.marking_criteria,
                    "partial_marking": rubric.partial_marking,
                    "case_study": question.case_study,
                    "question_type": question.question_type,
                    "general_marking_guidance": assessment_guidance,
                }
                async with self.monitor.stage(
                    db,
                    pipeline_id,
                    "llm_grading",
                    model=self._llm_model_name(),
                    metadata={"question_id": answer.question_id, "prompt_type": "grading"},
                ) as stage:
                    data, telemetry = await self.llm.json_with_telemetry(
                        GRADING_SYSTEM,
                        GRADING_USER.format(
                            language=getattr(submission, "detected_language", None) or getattr(submission, "language", "en"),
                            question_text=question.text,
                            marks=question.marks,
                            rubric_json=json.dumps(rubric_json),
                            model_answer=rubric.model_answer,
                            answer_text=answer.answer_text,
                        ),
                    )
                    awarded_marks_value = max(0.0, min(float(data.get("awarded_marks") or 0), question.marks))
                    grade = Grade(
                        submission_id=submission.id,
                        question_id=answer.question_id,
                        answer_id=answer.id,
                        awarded_marks=awarded_marks_value,
                        max_marks=question.marks,
                        criterion_scores=data.get("criterion_scores") if isinstance(data.get("criterion_scores"), list) else [],
                        strengths=self._normalize_feedback_items(data.get("strengths"), ("text", "strength", "description")),
                        weaknesses=self._normalize_feedback_items(data.get("weaknesses"), ("issue", "description", "reason")),
                        suggestions=self._normalize_feedback_items(
                            data.get("improvement_suggestions"),
                            ("suggestion", "description", "recommendation"),
                        ),
                        confidence_score=max(0.0, min(float(data.get("confidence_score") or 0), 1.0)),
                    )
                    db.add(grade)
                    await db.flush()
                    payload = self._serialize_grade(grade)
                    grade_payloads.append(payload)
                    grading_confidences.append(grade.confidence_score)
                    awarded_marks.append(grade.awarded_marks)
                    await stage.complete(
                        confidence=grade.confidence_score,
                        metadata={
                            "question_id": answer.question_id,
                            "prompt_type": "grading",
                            "latency_ms": telemetry.get("latency_ms"),
                            "prompt_tokens": telemetry.get("prompt_tokens"),
                            "completion_tokens": telemetry.get("completion_tokens"),
                            "response_length": telemetry.get("response_length"),
                            "retries": telemetry.get("retries"),
                            "awarded_marks": grade.awarded_marks,
                            "max_marks": grade.max_marks,
                        },
                        model=telemetry.get("model"),
                    )
                    self._write_file_log(
                        "grading",
                        {
                            "submission_id": submission.id,
                            "question_id": answer.question_id,
                            "model": telemetry.get("model") or self._llm_model_name(),
                            "duration_ms": telemetry.get("latency_ms"),
                            "awarded_marks": grade.awarded_marks,
                            "max_marks": grade.max_marks,
                            "confidence": grade.confidence_score,
                            "error": None,
                        },
                    )
            submission.status = SubmissionStatus.graded
            async with self.monitor.stage(db, pipeline_id, "database_save", metadata={"operation": "persist_grades"}) as stage:
                await db.commit()
                await stage.complete(metadata={"operation": "persist_grades", "grade_count": len(grade_payloads)})
            grading_summary = {
                "total_questions": len(question_ids),
                "graded_questions": len(grade_payloads),
                "average_marks": (sum(awarded_marks) / len(awarded_marks)) if awarded_marks else 0.0,
                "average_confidence": (sum(grading_confidences) / len(grading_confidences)) if grading_confidences else 0.0,
                "duration_ms": self._elapsed_ms(started),
            }
            async with self.monitor.stage(db, pipeline_id, "final_response", metadata={"status": submission.status.value}) as stage:
                await stage.complete(confidence=grading_summary["average_confidence"], metadata=grading_summary)
            await db.commit()
            return grade_payloads
        except Exception:
            await db.rollback()
            self._write_file_log(
                "grading",
                {
                    "submission_id": submission.id,
                    "assessment_id": submission.assessment_id,
                    "model": self._llm_model_name(),
                    "duration_ms": self._elapsed_ms(started),
                    "error": "Grading failed",
                },
            )
            await self.monitor.fail_pipeline(db, pipeline_id, "Grading failed")
            await db.commit()
            raise

    def _assessment_guidance(self, assessment: Assessment | None) -> list[str]:
        if not assessment or not isinstance(assessment.extracted_json, dict):
            return []
        guidance = assessment.extracted_json.get("general_marking_guidance")
        if isinstance(guidance, list):
            return [str(item) for item in guidance if isinstance(item, str)]
        if isinstance(guidance, str):
            return [guidance]
        return []

    def _normalize_feedback_items(self, items: Any, preferred_keys: tuple[str, ...]) -> list[str]:
        if not isinstance(items, list):
            return []
        result: list[str] = []
        for item in items:
            text = self._normalize_feedback_item(item, preferred_keys)
            if text:
                result.append(text)
        return result

    def _normalize_feedback_item(self, item: Any, preferred_keys: tuple[str, ...]) -> str:
        if isinstance(item, str):
            return item.strip()
        if isinstance(item, dict):
            for key in preferred_keys:
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
            parts: list[str] = []
            for key in preferred_keys:
                value = item.get(key)
                if value is None:
                    continue
                text = str(value).strip()
                if text:
                    parts.append(text)
            if parts:
                return " ".join(parts)
            compact = []
            for key, value in item.items():
                text = str(value).strip()
                if text:
                    compact.append(text)
            return " ".join(compact).strip()
        if item is None:
            return ""
        return str(item).strip()

    def _mapping_stats(self, mappings: dict[int, dict[str, Any]]) -> dict[str, Any]:
        counts = {"numbered": 0, "fuzzy": 0, "llm": 0, "sequential_fallback": 0, "missing": 0}
        confidences: list[float] = []
        mapped_questions = 0
        for mapping in mappings.values():
            tier = str(mapping.get("match_tier") or "missing")
            counts[tier] = counts.get(tier, 0) + 1
            confidence = float(mapping.get("confidence") or 0)
            confidences.append(confidence)
            if str(mapping.get("answer_text") or "").strip():
                mapped_questions += 1
        return {
            "mapped_questions": mapped_questions,
            "missing_questions": counts.get("missing", 0),
            "tier1_count": counts.get("numbered", 0),
            "tier2_count": counts.get("fuzzy", 0),
            "tier3_count": counts.get("llm", 0),
            "tier4_count": counts.get("sequential_fallback", 0),
            "average_confidence": (sum(confidences) / len(confidences)) if confidences else 0.0,
        }

    def _llm_model_name(self) -> str | None:
        provider = self.settings.llm_provider.lower()
        if provider == "openai":
            return self.settings.openai_model
        if provider == "ollama":
            return self.settings.ollama_model
        return None

    def _sum_optional_int(self, current: Any, incoming: Any) -> int | None:
        if current is None and incoming is None:
            return None
        return int(current or 0) + int(incoming or 0)

    def _sum_stage_duration(self, stage_logs: list[PipelineStageLog], stage_names: set[str]) -> int | None:
        durations = [int(row.duration_ms or 0) for row in stage_logs if row.stage in stage_names and row.duration_ms is not None]
        return sum(durations) if durations else None

    def _stage_confidences(self, runs: list[dict[str, Any]], stages: set[str]) -> list[float]:
        values: list[float] = []
        for run in runs:
            for row in run.get("stage_logs", []):
                if row.get("stage") in stages and row.get("confidence") is not None:
                    values.append(float(row["confidence"]))
        return values

    def _avg(self, values: list[Any]) -> float | None:
        numbers = [float(value) for value in values if value is not None]
        return (sum(numbers) / len(numbers)) if numbers else None

    def _performance_row(self, row: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": row["id"],
            "pipeline_run_id": row["id"],
            "submission_id": row["submission_id"],
            "assessment_id": row["assessment_id"],
            "submission_name": row["submission_name"],
            "assessment_title": row["assessment_title"],
            "status": row["status"],
            "total_duration_ms": row["total_duration_ms"],
            "started_at": row["started_at"],
            "error_message": row.get("error_message"),
        }

    async def approve(self, db: AsyncSession, submission: StudentSubmission, comments: str = "") -> dict[str, Any]:
        pipeline = await self.monitor.get_or_create_pipeline(db, submission.id, submission.assessment_id)
        pipeline_id = pipeline.id if pipeline else None
        try:
            grades = (await db.scalars(select(Grade).where(Grade.submission_id == submission.id))).all()
            if not grades:
                raise RuntimeError("Submission must be graded before approval.")
            question_count = await db.scalar(select(func.count(Question.id)).where(Question.assessment_id == submission.assessment_id))
            if len(grades) != question_count:
                raise RuntimeError("Every assessment question must have a grade before approval.")
            for grade in grades:
                grade.approved = True
            submission.status = SubmissionStatus.approved
            feedback = Feedback(submission_id=submission.id, comments=comments, approved_final_grade=True)
            db.add(feedback)
            await db.flush()
            payload = {
                "id": feedback.id,
                "submission_id": feedback.submission_id,
                "comments": feedback.comments,
                "approved_final_grade": feedback.approved_final_grade,
                "created_at": feedback.created_at,
            }
            async with self.monitor.stage(db, pipeline_id, "database_save", metadata={"operation": "approve_submission", "grade_count": len(grades)}) as stage:
                await db.commit()
                await stage.complete(metadata={"operation": "approve_submission", "grade_count": len(grades)})
            confidence_values = [float(grade.confidence_score or 0) for grade in grades]
            overall_confidence = (sum(confidence_values) / len(confidence_values)) if confidence_values else 0.0
            async with self.monitor.stage(db, pipeline_id, "final_response", metadata={"status": submission.status.value}) as stage:
                await stage.complete(confidence=overall_confidence, metadata={"status": submission.status.value, "approved": True})
            await self.monitor.complete_pipeline(db, pipeline_id, overall_confidence=overall_confidence)
            await db.commit()
            return payload
        except Exception:
            await db.rollback()
            await self.monitor.fail_pipeline(db, pipeline_id, "Approval failed")
            await db.commit()
            raise

    async def _map_answers(
        self,
        questions: list[Question],
        ocr_result,
        submission_id: int,
        correlation_id: str,
        language: str = "en",
        answer_blocks: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
        valid_ids = {question.id for question in questions}
        normalized_pages = [self._normalize_page(page) for page in ocr_result.pages]
        by_question_id = self._regex_map_answers(questions, normalized_pages, answer_blocks=answer_blocks)
        targets = [question for question in questions if self._mapping_needs_llm(by_question_id.get(question.id, {}))]
        llm_meta: dict[str, Any] = {
            "used": False,
            "model": self._llm_model_name(),
            "prompt_type": "answer_mapping",
            "latency_ms": 0,
            "prompt_tokens": None,
            "completion_tokens": None,
            "response_length": 0,
            "retries": 0,
            "batch_count": 0,
            "average_confidence": 0.0,
        }
        if not targets:
            return by_question_id, llm_meta

        all_pages_json = self._build_mapping_pages(questions, normalized_pages)
        llm_confidences: list[float] = []
        for batch_index, batch in enumerate(self._chunk_questions(targets, self.settings.answer_mapping_batch_size), start=1):
            batch_target_ids = {question.id for question in batch}
            llm_meta["used"] = True
            llm_meta["batch_count"] = batch_index
            logger.info(
                "submission.extract phase=llm_semantic_mapping_start submission_id=%s correlation_id=%s batch=%s questions=%s",
                submission_id,
                correlation_id,
                batch_index,
                len(batch),
            )
            try:
                payload, telemetry = await self.llm.json_with_telemetry(
                    ANSWER_SEMANTIC_MAPPING_SYSTEM,
                    ANSWER_SEMANTIC_MAPPING_USER.format(
                        language=language,
                        questions_json=json.dumps(
                            [
                                {
                                    "question_id": question.id,
                                    "question_number": question.number,
                                    "text": question.text,
                                    "marks": question.marks,
                                }
                                for question in questions
                            ]
                        ),
                        pages_json=json.dumps(all_pages_json),
                        mapped_answers_json=json.dumps(self._public_mapped_answers(questions, by_question_id)),
                        target_question_ids_json=json.dumps([question.id for question in batch]),
                    ),
                    timeout_seconds=self.settings.answer_mapping_timeout_seconds,
                )
                llm_meta["latency_ms"] += int(telemetry.get("latency_ms") or 0)
                llm_meta["prompt_tokens"] = self._sum_optional_int(llm_meta.get("prompt_tokens"), telemetry.get("prompt_tokens"))
                llm_meta["completion_tokens"] = self._sum_optional_int(llm_meta.get("completion_tokens"), telemetry.get("completion_tokens"))
                llm_meta["response_length"] += int(telemetry.get("response_length") or 0)
                llm_meta["model"] = telemetry.get("model") or llm_meta["model"]
            except Exception as exc:
                logger.warning(
                    "llm_semantic_mapping_failed submission_id=%s correlation_id=%s batch=%s reason=%s",
                    submission_id,
                    correlation_id,
                    batch_index,
                    exc,
                )
                continue
            logger.info(
                "submission.extract phase=llm_semantic_mapping_completed submission_id=%s correlation_id=%s batch=%s",
                submission_id,
                correlation_id,
                batch_index,
            )
            rows = payload.get("answers") if isinstance(payload.get("answers"), list) else []
            for row in rows:
                if not isinstance(row, dict):
                    continue
                question_id = row.get("question_id")
                if not isinstance(question_id, int) or question_id not in valid_ids or question_id not in batch_target_ids:
                    continue
                answer_text = self._normalize_answer_text(str(row.get("answer_text") or ""))
                confidence = self._bounded_mapping_confidence(float(row.get("confidence") or 0.1), answer_text)
                current = by_question_id.get(question_id, {})
                if answer_text and not self._answer_text_grounded(answer_text, normalized_pages):
                    logger.info(
                        "llm_semantic_mapping_rejected submission_id=%s correlation_id=%s question_id=%s reason=not_grounded",
                        submission_id,
                        correlation_id,
                        question_id,
                    )
                    continue
                if not self._llm_mapping_improves(current, answer_text, confidence):
                    continue
                if answer_text:
                    llm_confidences.append(confidence)
                by_question_id[question_id] = {
                    "raw_answer_text": answer_text,
                    "answer_text": answer_text,
                    "confidence": confidence,
                    "page_numbers": row.get("page_numbers") if isinstance(row.get("page_numbers"), list) else [],
                    "match_tier": "llm" if answer_text else "missing",
                    "mapping_reason": str(row.get("mapping_reason") or ("semantic match from OCR text" if answer_text else "no answer mapped")),
                }
        for question in questions:
            by_question_id.setdefault(
                question.id,
                {"raw_answer_text": "", "answer_text": "", "confidence": 0.1, "page_numbers": [], "match_tier": "missing", "mapping_reason": "no answer mapped"},
            )
        llm_meta["average_confidence"] = (sum(llm_confidences) / len(llm_confidences)) if llm_confidences else 0.0
        return by_question_id, llm_meta

    def _normalize_page_numbers(self, page_numbers: Any, pages: list[OCRPage]) -> list[int]:
        valid = {page.page for page in pages}
        if not isinstance(page_numbers, list):
            return []
        return sorted({int(page) for page in page_numbers if isinstance(page, (int, float)) and int(page) in valid})

    def _ocr_result_from_rows(self, rows: list[OCRResult]) -> SimpleNamespace:
        pages = []
        for row in rows:
            blocks = []
            for block in (row.layout_json or {}).get("blocks", []):
                if not isinstance(block, dict):
                    continue
                blocks.append(
                    SimpleNamespace(
                        text=str(block.get("text") or ""),
                        reading_order=int(block.get("reading_order") or 0),
                        bbox=block.get("bbox"),
                    )
                )
            pages.append(
                SimpleNamespace(
                    page=row.page_number,
                    text=row.text or "",
                    width=int((row.layout_json or {}).get("structured_ocr", {}).get("pages", [{}])[0].get("width") or 0) if isinstance((row.layout_json or {}).get("structured_ocr"), dict) else 0,
                    height=int((row.layout_json or {}).get("structured_ocr", {}).get("pages", [{}])[0].get("height") or 0) if isinstance((row.layout_json or {}).get("structured_ocr"), dict) else 0,
                    raw_text=str((row.layout_json or {}).get("raw_text") or row.text or ""),
                    cleaned_text=str((row.layout_json or {}).get("cleaned_text") or row.text or ""),
                    confidence=row.confidence,
                    blocks=blocks,
                    preprocessing=str((row.layout_json or {}).get("preprocessing") or "unknown"),
                    selected_language=(row.layout_json or {}).get("selected_language"),
                    detected_language=(row.layout_json or {}).get("detected_language"),
                    source_image_path=(row.layout_json or {}).get("source_image_path"),
                    processed_image_path=(row.layout_json or {}).get("processed_image_path"),
                    ocr_runs=(row.layout_json or {}).get("ocr_runs") or [],
                    cleanup_corrections=(row.layout_json or {}).get("cleanup_corrections") or [],
                    structured_ocr=(row.layout_json or {}).get("structured_ocr") or {},
                    anchors=(row.layout_json or {}).get("anchors") or [],
                )
            )
        return SimpleNamespace(
            pages=pages,
            full_text="\n\n".join(page.text for page in pages if page.text),
            average_confidence=(sum(page.confidence for page in pages) / len(pages)) if pages else 0.0,
        )

    def _static_processed_url(self, path_value: str | None) -> str | None:
        if not path_value:
            return None
        try:
            path = Path(path_value).resolve()
            processed_root = self.settings.processed_dir.resolve()
            relative = path.relative_to(processed_root)
        except Exception:
            return None
        return f"/processed/{relative.as_posix()}"

    def _crop_answer_preview(self, submission_id: int, question_id: int, image_path: str | None, bbox: list[int] | None) -> tuple[str | None, str | None]:
        if not image_path or not bbox or len(bbox) != 4:
            return None, None
        source = Path(image_path)
        if not source.exists():
            return None, None
        target_dir = self.settings.processed_dir / "review_crops" / f"submission_{submission_id}"
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / f"question_{question_id}.png"
        if not target_path.exists():
            image = cv2.imread(str(source))
            if image is None:
                return None, None
            height, width = image.shape[:2]
            x1, y1, x2, y2 = [int(v) for v in bbox]
            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(x1 + 1, min(x2, width))
            y2 = max(y1 + 1, min(y2, height))
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                return None, None
            cv2.imwrite(str(target_path), crop)
        return str(target_path), self._static_processed_url(str(target_path))

    def _bbox_from_line_range(self, line_range: list[int] | None, blocks: list[dict[str, Any]]) -> list[int] | None:
        if not isinstance(line_range, list) or len(line_range) != 2 or not blocks:
            return None
        start_line = max(1, int(line_range[0]))
        end_line = max(start_line, int(line_range[1]))
        selected = [block for block in blocks if start_line - 1 <= int(block.get("reading_order") or 0) <= end_line - 1]
        if not selected:
            selected = blocks[: min(len(blocks), end_line)]
        coords: list[list[float]] = []
        for block in selected:
            bbox = block.get("bbox")
            if isinstance(bbox, list) and len(bbox) >= 4:
                coords.append([float(v) for v in bbox[:4]])
        if not coords:
            return None
        x1 = min(box[0] for box in coords)
        y1 = min(box[1] for box in coords)
        x2 = max(box[2] for box in coords)
        y2 = max(box[3] for box in coords)
        return [int(x1), int(y1), int(x2), int(y2)]

    def _build_review_evidence(
        self,
        submission_id: int,
        question: Question,
        mapping: dict[str, Any],
        ocr_rows: list[OCRResult],
    ) -> dict[str, Any] | None:
        answer_block = mapping.get("answer_block")
        if not isinstance(answer_block, dict):
            return None
        page_numbers = [int(page) for page in answer_block.get("page_numbers") or [] if isinstance(page, (int, float))]
        primary_page_number = int(answer_block.get("primary_page_number") or answer_block.get("start_page") or (page_numbers[0] if page_numbers else 0))
        matching_row = next((row for row in ocr_rows if row.page_number == primary_page_number), None)
        row_layout = matching_row.layout_json if matching_row and isinstance(matching_row.layout_json, dict) else {}
        line_range = answer_block.get("line_range") if isinstance(answer_block.get("line_range"), list) else []
        bbox = answer_block.get("bounding_box") if isinstance(answer_block.get("bounding_box"), list) else None
        if bbox is None:
            bbox = self._bbox_from_line_range(line_range, row_layout.get("blocks") or [])
        crop_path, crop_url = self._crop_answer_preview(
            submission_id,
            question.id,
            row_layout.get("processed_image_path"),
            bbox,
        )
        return {
            "anchor": str(answer_block.get("raw_anchor") or ""),
            "repaired_anchor": str(answer_block.get("repaired_anchor") or ""),
            "page_numbers": page_numbers,
            "primary_page_number": primary_page_number or None,
            "block_confidence": float(answer_block.get("confidence") or mapping.get("confidence") or 0.0),
            "line_range": line_range,
            "mapping_method": str(mapping.get("match_tier") or ""),
            "mapping_reason": str(mapping.get("mapping_reason") or ""),
            "needs_review": bool(answer_block.get("needs_review", False) or str(mapping.get("match_tier") or "") == "needs_review"),
            "review_reason": str(answer_block.get("review_reason") or mapping.get("mapping_reason") or ""),
            "cleanup_reason": str(answer_block.get("cleanup_reason") or ""),
            "contamination_anchor": str(answer_block.get("contamination_anchor") or ""),
            "crop_image_url": crop_url,
            "crop_image_path": crop_path,
            "processed_page_image_url": f"/api/submission/{submission_id}/ocr-debug-image?page={primary_page_number}&kind=processed" if primary_page_number else None,
            "processed_page_image_path": row_layout.get("processed_image_path"),
            "raw_block_text": str(answer_block.get("raw_text") or mapping.get("raw_answer_text") or ""),
            "cleaned_block_text": str(answer_block.get("cleaned_text") or mapping.get("answer_text") or ""),
            "cleanup_corrections": answer_block.get("cleanup_corrections") if isinstance(answer_block.get("cleanup_corrections"), list) else [],
            "bounding_box": bbox,
        }

    def serialize_submission_detail(self, submission: StudentSubmission) -> dict[str, Any]:
        questions_by_id = {question.id: question for question in submission.assessment.questions} if getattr(submission, "assessment", None) else {}
        ordered_questions = sorted(questions_by_id.values(), key=lambda row: row.order_index)
        display_numbers = {question.id: index for index, question in enumerate(ordered_questions, start=1)}
        ocr_rows = list(getattr(submission, "ocr_results", []) or [])
        answers_payload: list[dict[str, Any]] = []
        for answer in getattr(submission, "answers", []) or []:
            question = questions_by_id.get(answer.question_id) or getattr(answer, "question", None)
            mapping = {
                "answer_text": answer.answer_text or "",
                "raw_answer_text": answer.raw_answer_text or "",
                "confidence": answer.confidence,
                "page_numbers": answer.page_numbers or [],
                "match_tier": answer.match_tier or "missing",
                "mapping_reason": answer.mapping_reason or "",
                "display_number": str(display_numbers.get(answer.question_id) or ""),
            }
            answer_block = None
            if question is not None:
                for row in ocr_rows:
                    for block in (row.layout_json or {}).get("answer_blocks", []):
                        if not isinstance(block, dict):
                            continue
                        if str(block.get("display_number") or "") == str(display_numbers.get(question.id) or ""):
                            answer_block = dict(block)
                            break
                    if answer_block:
                        break
            if answer_block:
                mapping["answer_block"] = answer_block
            answers_payload.append(
                {
                    "id": answer.id,
                    "submission_id": answer.submission_id,
                    "question_id": answer.question_id,
                    "display_number": str(display_numbers.get(answer.question_id) or "") or None,
                    "raw_answer_text": answer.raw_answer_text or "",
                    "answer_text": answer.answer_text or "",
                    "confidence": answer.confidence,
                    "page_numbers": answer.page_numbers or [],
                    "match_tier": answer.match_tier or "missing",
                    "mapping_reason": answer.mapping_reason or "",
                    "review_evidence": self._build_review_evidence(submission.id, question, mapping, ocr_rows) if question is not None else None,
                    "question": question,
                }
            )
        return {
            "id": submission.id,
            "assessment_id": submission.assessment_id,
            "student_name": submission.student_name,
            "student_identifier": submission.student_identifier,
            "language": submission.language,
            "detected_language": submission.detected_language,
            "original_file_path": submission.original_file_path,
            "original_filename": submission.original_filename,
            "status": submission.status.value if hasattr(submission.status, "value") else submission.status,
            "extracted_text": submission.extracted_text,
            "created_at": submission.created_at,
            "answers": answers_payload,
            "grades": list(getattr(submission, "grades", []) or []),
            "ocr_results": list(ocr_rows),
        }

    def _normalize_page(self, page: OCRPage, use_cleaned: bool = True) -> dict[str, Any]:
        base_text = getattr(page, "cleaned_text", page.text) if use_cleaned else getattr(page, "raw_text", page.text)
        text = self._normalize_answer_text(base_text)
        blocks = [
            {
                "text": self._normalize_answer_text(block.text),
                "reading_order": block.reading_order,
                "bbox": block.bbox,
            }
            for block in page.blocks
            if block.text.strip()
        ]
        return {
            "page": page.page,
            "text": text,
            "raw_text": self._normalize_answer_text(getattr(page, "raw_text", page.text)),
            "cleaned_text": self._normalize_answer_text(getattr(page, "cleaned_text", page.text)),
            "confidence": page.confidence,
            "lines": (((getattr(page, "structured_ocr", {}) or {}).get("pages") or [{}])[0].get("lines") if isinstance(getattr(page, "structured_ocr", {}), dict) else []) or [],
            "blocks": blocks,
            "preprocessing": page.preprocessing,
            "selected_language": getattr(page, "selected_language", None),
            "detected_language": getattr(page, "detected_language", None),
            "reconstructed_lines": getattr(page, "reconstructed_lines", []),
            "layout_blocks": getattr(page, "layout_blocks", []),
            "layout_page": getattr(page, "layout_page", {}),
            "projected_raw_text": getattr(page, "projected_raw_text", ""),
            "projected_cleaned_text": getattr(page, "projected_cleaned_text", ""),
            "layout_metrics": getattr(page, "layout_metrics", {}),
            "merged_blocks": getattr(page, "merged_blocks", []),
            "region_runs": getattr(page, "region_runs", []),
            "merge_diagnostics": getattr(page, "merge_diagnostics", {}),
            "region_coverage": getattr(page, "region_coverage", {}),
            "cleanup_mode": getattr(page, "cleanup_mode", "page_minimal"),
        }

    def _build_mapping_pages(self, questions: list[Question], pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        batch_numbers = [question.number for question in questions]
        compact_pages: list[dict[str, Any]] = []
        for page in pages:
            snippets = self._extract_candidate_segments(page["text"], batch_numbers)
            compact_pages.append(
                {
                    "page": page["page"],
                    "text": page["text"][: self.settings.answer_mapping_page_char_limit],
                    "confidence": page["confidence"],
                    "selected_language": page.get("selected_language"),
                    "detected_language": page.get("detected_language"),
                    "candidate_spans": snippets,
                    "blocks": page["blocks"][:25],
                }
            )
        return compact_pages

    def _extract_candidate_segments(self, text: str, question_numbers: list[str]) -> list[dict[str, Any]]:
        if not text:
            return []
        lines = [line for line in text.splitlines() if line.strip()]
        snippets: list[dict[str, Any]] = []
        for number in question_numbers:
            patterns = self._question_anchor_patterns(number)
            for index, line in enumerate(lines):
                if any(pattern.search(line) for pattern in patterns):
                    end = min(len(lines), index + 6)
                    snippet = "\n".join(lines[index:end])
                    snippets.append({"question_number": number, "text": snippet[:800]})
                    break
        return snippets

    def _question_anchor_patterns(self, number: str) -> list[re.Pattern[str]]:
        escaped = re.escape(number.strip())
        labels = r"(?:q(?:uestion)?|answer|ans|प्रश्न|उत्तर|வினா|கேள்வி|பதில்)"
        return [
            re.compile(rf"^\s*(?:{labels})?\s*{escaped}[\)\].:\-\s]", re.IGNORECASE),
            re.compile(rf"^\s*{escaped}\s*\([a-zA-Z]\)", re.IGNORECASE),
        ]

    def _chunk_questions(self, questions: list[Question], size: int) -> list[list[Question]]:
        batch_size = max(1, size)
        return [questions[index : index + batch_size] for index in range(0, len(questions), batch_size)]

    def _normalize_answer_text(self, text: str) -> str:
        normalized_lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
        return "\n".join(line for line in normalized_lines if line).strip()

    def _assessment_vocabulary(self, questions: list[Question], rubrics: list[Rubric]) -> set[str]:
        vocabulary: set[str] = set()
        for question in questions:
            vocabulary.update(self._extract_vocabulary_terms(getattr(question, "text", "") or ""))
        for rubric in rubrics:
            vocabulary.update(self._extract_vocabulary_terms(rubric.model_answer or ""))
            for keyword in rubric.keywords or []:
                vocabulary.update(self._extract_vocabulary_terms(str(keyword)))
            for concept in rubric.expected_concepts or []:
                vocabulary.update(self._extract_vocabulary_terms(str(concept)))
            for criterion in rubric.marking_criteria or []:
                if isinstance(criterion, dict):
                    vocabulary.update(self._extract_vocabulary_terms(" ".join(str(value) for value in criterion.values() if value is not None)))
        return vocabulary

    def _structured_pages_payload(self, pages: list[OCRPage], use_cleaned: bool = False) -> list[dict[str, Any]]:
        payload: list[dict[str, Any]] = []
        for page in pages:
            structured = page.structured_ocr or {}
            structured_page = ((structured.get("pages") or [{}])[0]) if isinstance(structured.get("pages"), list) and structured.get("pages") else {}
            lines = structured_page.get("lines") if isinstance(structured_page, dict) else []
            if use_cleaned and isinstance(lines, list):
                payload_lines = []
                for line in lines:
                    if not isinstance(line, dict):
                        continue
                    payload_lines.append({**line, "text": self._normalize_answer_text(str(line.get("text") or ""))})
                lines = payload_lines
            payload.append(
                {
                    "page": page.page,
                    "page_number": page.page,
                    "text": page.cleaned_text if use_cleaned else page.raw_text or page.text,
                    "lines": lines if isinstance(lines, list) else [],
                    "layout_blocks": getattr(page, "layout_blocks", []),
                    "layout_page": getattr(page, "layout_page", {}),
                }
            )
        return payload

    def _expected_display_numbers(self, questions: list[Question]) -> list[str]:
        return [str(index) for index, _question in enumerate(sorted(questions, key=lambda row: row.order_index), start=1)]

    def _looks_like_answer_prose(self, text: str) -> bool:
        normalized = str(text or "").strip().lower()
        if len(normalized) < 8:
            return False
        if normalized.startswith(("page", "date", "roll", "name", "section")):
            return False
        return bool(re.search(r"[a-z]{3,}", normalized))

    def _looks_like_mcq_option(self, text: str) -> bool:
        normalized = str(text or "").strip()
        if not normalized:
            return False
        match = re.match(r"^([A-D])\)\s*(.*)$", normalized)
        if not match:
            return False
        remainder = match.group(2).strip()
        if not remainder:
            return True
        words = re.findall(r"[A-Za-z]+", remainder)
        return 0 < len(words) <= 2

    def _reconcile_page_anchors(self, page: OCRPage, expected_display_numbers: list[str]) -> None:
        expected_set = set(expected_display_numbers)
        run_records = []
        selected_records: list[dict[str, Any]] = []
        for run in page.ocr_runs:
            records = [dict(record) for record in (run.get("anchor_records") or []) if isinstance(record, dict)]
            if run.get("selected_variant"):
                selected_records = records
            for record in records:
                record["variant"] = str(run.get("preprocessing") or "")
            run_records.extend(records)

        grouped: dict[str, list[dict[str, Any]]] = {}
        rejected: list[dict[str, Any]] = []
        suspicious: list[dict[str, Any]] = []
        for record in run_records:
            display_number = str(record.get("display_number") or "")
            if display_number:
                if expected_set and display_number not in expected_set:
                    rejected_record = {**record, "reject_reason": "out_of_expected_range"}
                    rejected.append(rejected_record)
                    suspicious.append(rejected_record)
                    continue
                grouped.setdefault(display_number, []).append(record)
            else:
                suspicious.append(record)

        merged: list[dict[str, Any]] = []
        for display_number, records in grouped.items():
            merged.append(
                max(
                    records,
                    key=lambda record: (
                        sum(1 for candidate in records if candidate.get("variant") == record.get("variant")),
                        float(record.get("confidence") or 0.0),
                        -abs(int(record.get("line_index") or 0)),
                    ),
                )
            )
        merged.sort(key=lambda record: int(record.get("display_number") or 0))

        repaired: list[dict[str, Any]] = []
        if expected_display_numbers:
            merged_numbers = {str(record.get("display_number") or "") for record in merged}
            for index in range(1, len(expected_display_numbers) - 1):
                missing = expected_display_numbers[index]
                prev_number = expected_display_numbers[index - 1]
                next_number = expected_display_numbers[index + 1]
                if missing in merged_numbers or prev_number not in merged_numbers or next_number not in merged_numbers:
                    continue
                prev_record = next((item for item in merged if str(item.get("display_number") or "") == prev_number), None)
                next_record = next((item for item in merged if str(item.get("display_number") or "") == next_number), None)
                if prev_record is None or next_record is None:
                    continue
                prev_line = int(prev_record.get("line_index") or -1)
                next_line = int(next_record.get("line_index") or -1)
                prev_page = int(prev_record.get("page") or 0)
                next_page = int(next_record.get("page") or 0)
                candidate = next(
                    (
                        item for item in suspicious
                        if (
                            prev_page < int(item.get("page") or 0) < next_page
                            or (
                                int(item.get("page") or 0) == prev_page == next_page
                                and prev_line < int(item.get("line_index") or -1) < next_line
                            )
                        )
                        and (
                            (
                                str(item.get("candidate_type") or "") == "alpha_like"
                                and self._looks_like_answer_prose(str(item.get("line_text") or ""))
                                and not self._looks_like_mcq_option(str(item.get("line_text") or ""))
                            )
                            or (
                                str(item.get("candidate_type") or "") == "numeric"
                                and str(item.get("display_number") or "")
                                and str(item.get("display_number") or "") not in expected_set
                            )
                        )
                    ),
                    None,
                )
                if candidate is None:
                    continue
                repaired_anchor = {
                    **candidate,
                    "raw_anchor": str(candidate.get("anchor") or ""),
                    "anchor": missing,
                    "display_number": missing,
                    "normalized_anchor": missing,
                    "original_anchor": str(candidate.get("anchor") or ""),
                    "repaired_anchor": f"{missing})",
                    "repair_reason": f"filled single missing anchor between {prev_number} and {next_number}",
                    "candidate_type": "repaired",
                }
                repaired.append(repaired_anchor)
                merged.append(repaired_anchor)
                merged_numbers.add(missing)

        merged.sort(key=lambda record: int(record.get("display_number") or 0))
        page.selected_variant_anchors = selected_records
        page.merged_anchors = merged
        page.repaired_anchors = repaired
        page.rejected_anchors = rejected
        page.anchors = merged

    def _reconcile_submission_anchors(self, pages: list[OCRPage], questions: list[Question]) -> None:
        expected_numbers = self._expected_display_numbers(questions)
        for page in pages:
            self._reconcile_page_anchors(page, expected_numbers)

    def _cleanup_answer_blocks(self, answer_blocks: list[dict[str, Any]], vocabulary: set[str], confidence: float) -> list[dict[str, Any]]:
        cleaned_blocks: list[dict[str, Any]] = []
        for block in answer_blocks:
            raw_text = self._normalize_answer_text(str(block.get("raw_text") or block.get("answer_text") or ""))
            cleaned_text, corrections = self._cleanup_ocr_text(raw_text, vocabulary, confidence)
            cleaned_blocks.append(
                {
                    **block,
                    "raw_text": raw_text,
                    "answer_text": self._normalize_answer_text(cleaned_text),
                    "cleaned_text": self._normalize_answer_text(cleaned_text),
                    "cleanup_corrections": corrections,
                    "cleanup_confidence": confidence if corrections else 0.0,
                }
            )
        return cleaned_blocks

    def _anchor_display_number(self, anchor_text: str) -> str:
        match = re.search(r"(\d+)", str(anchor_text or ""))
        return match.group(1) if match else ""

    def _trim_contaminated_answer_blocks(self, answer_blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        trimmed_blocks: list[dict[str, Any]] = []
        for block in answer_blocks:
            updated = dict(block)
            raw_text = self._normalize_answer_text(str(updated.get("raw_text") or updated.get("answer_text") or ""))
            if not raw_text:
                trimmed_blocks.append(updated)
                continue

            lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
            display_number = str(updated.get("display_number") or "").strip()
            contamination: dict[str, Any] | None = None

            for index, line in enumerate(lines):
                match = INNER_ANSWER_ANCHOR.match(line)
                if not match:
                    continue
                anchor = match.group("anchor").strip()
                anchor_number = self._anchor_display_number(anchor)
                if not anchor_number or anchor_number == display_number:
                    continue
                contamination = {
                    "index": index,
                    "anchor": anchor,
                    "rest": self._normalize_answer_text(match.group("rest") or ""),
                }
                break

            if contamination is None:
                trimmed_blocks.append(updated)
                continue

            prefix_text = self._normalize_answer_text("\n".join(lines[: contamination["index"]]))
            suffix_lines = lines[contamination["index"] + 1 :]
            if contamination["rest"] and contamination["index"] > 0:
                suffix_lines = [contamination["rest"], *suffix_lines]
            suffix_text = self._normalize_answer_text("\n".join(suffix_lines))

            updated["contamination_anchor"] = contamination["anchor"]
            updated["needs_review"] = False
            updated["review_reason"] = ""
            updated["cleanup_reason"] = ""

            if prefix_text and suffix_text:
                updated["needs_review"] = True
                updated["review_reason"] = f"contaminated answer block contains inner anchor {contamination['anchor']}"
            elif prefix_text:
                updated["raw_text"] = prefix_text
                updated["answer_text"] = prefix_text
                updated["cleaned_text"] = prefix_text
                updated["cleanup_reason"] = f"trimmed leaked suffix at inner anchor {contamination['anchor']}"
            elif suffix_text:
                updated["raw_text"] = suffix_text
                updated["answer_text"] = suffix_text
                updated["cleaned_text"] = suffix_text
                updated["cleanup_reason"] = f"trimmed leaked prefix before inner anchor {contamination['anchor']}"
            else:
                updated["needs_review"] = True
                updated["review_reason"] = f"contaminated answer block contains inner anchor {contamination['anchor']}"

            trimmed_blocks.append(updated)
        return trimmed_blocks

    def _extract_vocabulary_terms(self, text: str) -> set[str]:
        return {
            token
            for token in re.findall(r"\b[A-Za-z][A-Za-z]{3,}\b", str(text or ""))
            if token and not token.isupper()
        }

    def _cleanup_ocr_text(self, text: str, vocabulary: set[str], page_confidence: float) -> tuple[str, list[dict[str, Any]]]:
        if not text or not vocabulary or page_confidence < 0.85:
            return text, []
        corrections: list[dict[str, Any]] = []
        protected_tokens = {token.lower() for token in re.findall(r"\b(?:mcq|vsa|sa|la|q)\b", text, re.IGNORECASE)}

        def replace(match: re.Match[str]) -> str:
            token = match.group(0)
            replacement, correction = self._cleanup_token(token, vocabulary, protected_tokens, page_confidence)
            if correction:
                corrections.append(correction)
            return replacement

        cleaned = re.sub(r"\b[A-Za-z][A-Za-z]+\b", replace, text)
        return cleaned, corrections

    def _cleanup_token(
        self,
        token: str,
        vocabulary: set[str],
        protected_tokens: set[str],
        page_confidence: float,
    ) -> tuple[str, dict[str, Any] | None]:
        lower = token.lower()
        if lower in protected_tokens:
            return token, None
        if self._protected_ocr_token(token):
            return token, None
        if lower in COMMON_VALID_WORDS:
            return token, None
        if token in vocabulary:
            return token, None

        best = difflib.get_close_matches(token, list(vocabulary), n=1, cutoff=0.8)
        if not best:
            return token, None
        candidate = best[0]
        if candidate.lower() == lower:
            return token, None
        if abs(len(candidate) - len(token)) > 3:
            return token, None
        if not self._same_token_shape(token, candidate):
            return token, None
        return candidate, {
            "original": token,
            "corrected": candidate,
            "confidence": round(page_confidence, 3),
            "similarity": round(difflib.SequenceMatcher(None, token.lower(), candidate.lower()).ratio(), 3),
            "source": "assessment_vocabulary",
        }

    def _protected_ocr_token(self, token: str) -> bool:
        if re.search(r"\d", token):
            return True
        if len(token) <= 2:
            return True
        if any(symbol in token for symbol in ["+", "-", "=", "/", "\\", "^", "%", "(", ")", "[", "]"]):
            return True
        if re.fullmatch(r"[A-Z][a-z]?\d*", token):
            return True
        return False

    def _same_token_shape(self, original: str, candidate: str) -> bool:
        if original.isupper() != candidate.isupper():
            return False
        if original.istitle():
            return candidate.istitle()
        return True

    def _grade_mcq_if_applicable(self, answer: Answer, question: Question, rubric: Rubric) -> Grade | None:
        correct_option = str(getattr(question, "correct_option", "") or "").strip()
        if "mcq" not in str(question.question_type or "").lower() or not correct_option:
            return None
        normalized_answer = self._normalize_mcq_value(answer.answer_text)
        normalized_correct = self._normalize_mcq_value(correct_option)
        is_correct = bool(normalized_answer) and normalized_answer == normalized_correct
        awarded = question.marks if is_correct else 0.0
        return Grade(
            awarded_marks=awarded,
            max_marks=question.marks,
            criterion_scores=[
                {
                    "criterion": "Exact MCQ answer",
                    "awarded": awarded,
                    "max": question.marks,
                    "reason": "Matched correct option." if is_correct else "Did not match correct option.",
                }
            ],
            strengths=["Correct option selected."] if is_correct else [],
            weaknesses=[] if is_correct else ["Correct option was not selected."],
            suggestions=[] if is_correct else [f"Review the correct option: {correct_option}."],
            confidence_score=0.99,
        )

    def _normalize_mcq_value(self, value: str) -> str:
        text = re.sub(r"\s+", " ", str(value or "").strip().lower())
        text = re.sub(
            r"^(?:question\s*|q(?:uestion)?\.?\s*|answer\s*|ans\.?\s*)?\(?\s*\d+\s*\)?\s*[\)\]\.:\-]*\s*",
            "",
            text,
        ).strip()
        match = re.match(r"^(?:option\s*)?([a-d])(?:[\)\].:\-\s]|$)", text)
        if match:
            return match.group(1)
        return re.sub(r"[^a-z0-9]+", " ", text).strip()

    def _review_placeholder_grade(self, answer: Answer, question: Question, reason: str) -> Grade:
        return Grade(
            awarded_marks=0.0,
            max_marks=question.marks,
            criterion_scores=[
                {
                    "criterion": "Manual review required",
                    "awarded": 0.0,
                    "max": question.marks,
                    "reason": reason,
                }
            ],
            strengths=[],
            weaknesses=["Automatic grading was skipped for this answer."],
            suggestions=["Review the mapped answer block before grading."],
            confidence_score=0.1,
        )

    async def analytics(self, db: AsyncSession) -> dict[str, Any]:
        return {
            "assessments": await db.scalar(select(func.count(Assessment.id))),
            "submissions": await db.scalar(select(func.count(StudentSubmission.id))),
            "approved_submissions": await db.scalar(select(func.count(StudentSubmission.id)).where(StudentSubmission.status == SubmissionStatus.approved)),
            "average_awarded_marks": await db.scalar(select(func.avg(Grade.awarded_marks))),
        }

    async def list_pipeline_runs(self, db: AsyncSession) -> list[dict[str, Any]]:
        try:
            runs = (
                await db.scalars(
                    select(PipelineRun)
                    .order_by(PipelineRun.started_at.desc(), PipelineRun.id.desc())
                )
            ).all()
        except Exception as exc:
            if self._is_missing_pipeline_table_error(exc):
                logger.warning("pipeline_monitoring_tables_missing returning empty pipeline runs")
                return []
            raise
        rows: list[dict[str, Any]] = []
        for run in runs:
            submission = await db.get(StudentSubmission, run.submission_id)
            assessment = await db.get(Assessment, run.assessment_id)
            try:
                stage_logs = (
                    await db.scalars(
                        select(PipelineStageLog)
                        .where(PipelineStageLog.pipeline_run_id == run.id)
                        .order_by(PipelineStageLog.started_at, PipelineStageLog.id)
                    )
                ).all()
            except Exception:
                stage_logs = []
            ocr_time_ms = self._sum_stage_duration(stage_logs, {"image_preprocessing", "ocr", "ocr_post_processing"})
            mapping_time_ms = self._sum_stage_duration(stage_logs, {"answer_mapping", "llm_mapping"})
            grading_time_ms = self._sum_stage_duration(stage_logs, {"llm_grading"})
            rows.append({
                "id": run.id,
                "submission_id": run.submission_id,
                "assessment_id": run.assessment_id,
                "submission_name": submission.student_name if submission else "",
                "assessment_title": assessment.assessment_title if assessment else "",
                "status": run.status or "unknown",
                "started_at": run.started_at,
                "finished_at": run.finished_at,
                "total_duration_ms": run.total_duration_ms,
                "overall_confidence": run.overall_confidence,
                "ocr_time_ms": ocr_time_ms,
                "mapping_time_ms": mapping_time_ms,
                "grading_time_ms": grading_time_ms,
                "error_message": run.error_message,
            })
        return rows

    async def get_pipeline_run(self, db: AsyncSession, pipeline_run_id: int) -> dict[str, Any] | None:
        try:
            run = await db.get(PipelineRun, pipeline_run_id)
        except Exception as exc:
            if self._is_missing_pipeline_table_error(exc):
                return None
            raise
        if run is None:
            return None
        submission = await db.get(StudentSubmission, run.submission_id)
        assessment = await db.get(Assessment, run.assessment_id)
        try:
            stage_logs = (
                await db.scalars(
                    select(PipelineStageLog)
                    .where(PipelineStageLog.pipeline_run_id == run.id)
                    .order_by(PipelineStageLog.started_at, PipelineStageLog.id)
                )
            ).all()
        except Exception:
            stage_logs = []
        return {
            "id": run.id,
            "submission_id": run.submission_id,
            "assessment_id": run.assessment_id,
            "submission_name": submission.student_name if submission else "",
            "assessment_title": assessment.assessment_title if assessment else "",
            "status": run.status or "unknown",
            "started_at": run.started_at,
            "finished_at": run.finished_at,
            "total_duration_ms": run.total_duration_ms,
            "overall_confidence": run.overall_confidence,
            "ocr_model": run.ocr_model,
            "llm_model": run.llm_model,
            "error_message": run.error_message,
            "stage_logs": [
                {
                    "id": log.id,
                    "stage": log.stage,
                    "model": log.model,
                    "status": log.status,
                    "started_at": log.started_at,
                    "finished_at": log.finished_at,
                    "duration_ms": log.duration_ms,
                    "confidence": log.confidence,
                    "metadata_json": log.metadata_json or {},
                    "error_message": log.error_message,
                }
                for log in stage_logs
            ],
        }

    async def get_submission_pipeline(self, db: AsyncSession, submission_id: int) -> dict[str, Any] | None:
        try:
            run = (
                await db.scalars(
                    select(PipelineRun)
                    .where(PipelineRun.submission_id == submission_id)
                    .order_by(PipelineRun.created_at.desc(), PipelineRun.id.desc())
                )
            ).first()
        except Exception as exc:
            if self._is_missing_pipeline_table_error(exc):
                return None
            raise
        if run is None:
            return None
        return await self.get_pipeline_run(db, run.id)

    async def performance_analytics(self, db: AsyncSession) -> dict[str, Any]:
        runs = await self.list_pipeline_runs(db)
        if not runs:
            return {
                "average_ocr_time_ms": None,
                "average_mapping_time_ms": None,
                "average_grading_time_ms": None,
                "average_pipeline_time_ms": None,
                "success_rate": None,
                "failure_rate": None,
                "ocr_confidence": None,
                "mapping_confidence": None,
                "grading_confidence": None,
                "slowest_submissions": [],
                "fastest_submissions": [],
                "recent_failures": [],
            }
        ocr_times = [r["ocr_time_ms"] for r in runs if r["ocr_time_ms"] is not None]
        mapping_times = [r["mapping_time_ms"] for r in runs if r["mapping_time_ms"] is not None]
        grading_times = [r["grading_time_ms"] for r in runs if r["grading_time_ms"] is not None]
        pipeline_times = [r["total_duration_ms"] for r in runs if r["total_duration_ms"] is not None]
        total = len(runs)
        successes = sum(1 for r in runs if r["status"] == "completed")
        failures = sum(1 for r in runs if r["status"] == "failed")
        ocr_confidences = self._stage_confidences(
            [await self.get_pipeline_run(db, r["id"]) for r in runs if r["id"] is not None],
            {"image_preprocessing", "ocr", "ocr_post_processing"},
        )
        mapping_confidences = self._stage_confidences(
            [await self.get_pipeline_run(db, r["id"]) for r in runs if r["id"] is not None],
            {"answer_mapping", "llm_mapping"},
        )
        grading_confidences = self._stage_confidences(
            [await self.get_pipeline_run(db, r["id"]) for r in runs if r["id"] is not None],
            {"llm_grading"},
        )
        sorted_by_duration = sorted(runs, key=lambda r: (r["total_duration_ms"] or 0), reverse=True)
        failures_list = [r for r in runs if r["status"] == "failed"]
        return {
            "average_ocr_time_ms": (sum(ocr_times) / len(ocr_times)) if ocr_times else None,
            "average_mapping_time_ms": (sum(mapping_times) / len(mapping_times)) if mapping_times else None,
            "average_grading_time_ms": (sum(grading_times) / len(grading_times)) if grading_times else None,
            "average_pipeline_time_ms": (sum(pipeline_times) / len(pipeline_times)) if pipeline_times else None,
            "success_rate": successes / total if total else None,
            "failure_rate": failures / total if total else None,
            "ocr_confidence": self._avg(ocr_confidences),
            "mapping_confidence": self._avg(mapping_confidences),
            "grading_confidence": self._avg(grading_confidences),
            "slowest_submissions": [self._performance_row(r) for r in sorted_by_duration[:5]],
            "fastest_submissions": [self._performance_row(r) for r in reversed(sorted_by_duration[-5:])],
            "recent_failures": [self._performance_row(r) for r in failures_list[:5]],
        }

    def list_log_files(self) -> list[dict[str, Any]]:
        log_dir = self.settings.report_dir / "logs"
        if not log_dir.exists():
            return []
        files: list[dict[str, Any]] = []
        for path in sorted(log_dir.iterdir()):
            if path.is_file():
                stat = path.stat()
                files.append({
                    "name": path.name,
                    "size_bytes": stat.st_size,
                    "modified_at": datetime.fromtimestamp(stat.st_mtime),
                })
        return files

    def read_log_file(self, name: str) -> dict[str, Any]:
        allowed = {"app.log", "ocr.log", "mapping.log", "grading.log", "llm.log", "errors.log", "pipeline.jsonl"}
        if name not in allowed:
            raise ValueError(f"Unsupported log file: {name}")
        log_dir = self.settings.report_dir / "logs"
        path = log_dir / name
        if not path.exists() or not path.is_file():
            raise FileNotFoundError(str(path))
        stat = path.stat()
        content = path.read_text(encoding="utf-8", errors="replace")
        return {
            "name": path.name,
            "size_bytes": stat.st_size,
            "modified_at": datetime.fromtimestamp(stat.st_mtime),
            "content": content,
            "download_url": f"/api/logs/{name}?download=true",
        }

    # ------------------------------------------------------------------
    # Private helpers referenced by existing methods but truncated from file
    # ------------------------------------------------------------------

    def _serialize_grade(self, grade: Grade) -> dict[str, Any]:
        return {
            "id": grade.id,
            "submission_id": grade.submission_id,
            "question_id": grade.question_id,
            "answer_id": grade.answer_id,
            "awarded_marks": grade.awarded_marks,
            "max_marks": grade.max_marks,
            "criterion_scores": grade.criterion_scores if isinstance(grade.criterion_scores, list) else [],
            "strengths": self._normalize_feedback_items(getattr(grade, "strengths", None) if isinstance(getattr(grade, "strengths", None), list) else grade.strengths if isinstance(grade.strengths, list) else [], ("text", "strength", "description")),
            "weaknesses": self._normalize_feedback_items(getattr(grade, "weaknesses", None) if isinstance(getattr(grade, "weaknesses", None), list) else grade.weaknesses if isinstance(grade.weaknesses, list) else [], ("issue", "description", "reason")),
            "suggestions": self._normalize_feedback_items(getattr(grade, "suggestions", None) if isinstance(getattr(grade, "suggestions", None), list) else grade.suggestions if isinstance(grade.suggestions, list) else [], ("suggestion", "description", "recommendation")),
            "confidence_score": grade.confidence_score,
            "teacher_override_marks": grade.teacher_override_marks,
            "teacher_comments": grade.teacher_comments,
            "approved": grade.approved,
        }

    def _elapsed_ms(self, start: float) -> int:
        return max(0, int((time.perf_counter() - start) * 1000))

    def _write_file_log(self, kind: str, data: dict[str, Any]) -> None:
        try:
            log_dir = self.settings.report_dir / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            entry = {**data, "stage": kind, "timestamp": datetime.utcnow().isoformat()}
            path = log_dir / f"{kind}.log"
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, default=str) + "\n")
            pipeline_path = log_dir / "pipeline.jsonl"
            with open(pipeline_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, default=str) + "\n")
        except Exception:
            logger.exception("write_file_log_failed kind=%s", kind)

    def _phase_error(
        self,
        status_code: int,
        phase: str,
        detail: str,
        submission_id: int,
        correlation_id: str,
        exc: Exception | None = None,
    ) -> ExtractionError:
        logger.error(
            "phase_error submission_id=%s correlation_id=%s phase=%s detail=%s",
            submission_id,
            correlation_id,
            phase,
            detail,
            exc_info=exc is not None,
        )
        return ExtractionError(status_code=status_code, phase=phase, detail=detail)

    def _validate_submission_file(self, submission: StudentSubmission, correlation_id: str) -> Path:
        path = Path(submission.original_file_path)
        if not path.exists() or not path.is_file():
            raise self._phase_error(404, "Validating file", "Submission file not found on disk.", submission.id, correlation_id)
        return path

    def _is_missing_pipeline_table_error(self, exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(phrase in msg for phrase in [
            "no such table", "relation", "does not exist", "pipeline_runs",
            "pipeline_stage_logs", "table not found",
        ])

    def _bounded_mapping_confidence(self, confidence: float, answer_text: str) -> float:
        if not answer_text.strip():
            return 0.1
        return max(0.1, min(round(confidence, 2), 1.0))

    def _public_mapped_answers(self, questions: list[Question], by_question_id: dict[int, dict[str, Any]]) -> dict[str, Any]:
        return {
            str(question.id): {
                "question_id": question.id,
                "question_number": question.number,
                "answer_text": mapping.get("answer_text", ""),
                "confidence": mapping.get("confidence", 0.0),
                "match_tier": mapping.get("match_tier", "missing"),
            }
            for question in questions
            for qid, mapping in [("", by_question_id.get(question.id, {}))]
            if qid is not None
        }

    def _answer_text_grounded(self, answer_text: str, pages: list[dict[str, Any]]) -> bool:
        if not answer_text.strip():
            return True
        words = set(re.findall(r"\b[a-z]{4,}\b", answer_text.lower()))
        if not words:
            return True
        page_text = " ".join(page.get("text", "") for page in pages).lower()
        found = sum(1 for word in words if word in page_text)
        return found >= max(1, len(words) // 2)

    def _llm_mapping_improves(self, current: dict[str, Any], answer_text: str, confidence: float) -> bool:
        if not answer_text.strip():
            return False
        current_text = str(current.get("answer_text") or "").strip()
        if not current_text:
            return True
        current_confidence = float(current.get("confidence") or 0)
        return confidence > current_confidence and len(answer_text) > len(current_text)

    def _mapping_needs_llm(self, mapping: dict[str, Any]) -> bool:
        tier = str(mapping.get("match_tier") or "missing")
        if tier in ("llm", "missing"):
            return True
        if tier == "needs_review":
            return False
        answer_text = str(mapping.get("answer_text") or "").strip()
        if not answer_text:
            return True
        confidence = float(mapping.get("confidence") or 0)
        return confidence < 0.5

    def _regex_map_answers(
        self,
        questions: list[Question],
        pages: list[dict[str, Any]],
        answer_blocks: list[dict[str, Any]] | None = None,
    ) -> dict[int, dict[str, Any]]:
        result: dict[int, dict[str, Any]] = {}
        expected_numbers = self._expected_display_numbers(questions)
        question_by_number: dict[str, Question] = {}
        for index, question in enumerate(sorted(questions, key=lambda q: q.order_index), start=1):
            question_by_number[str(index)] = question

        if answer_blocks:
            for block in answer_blocks:
                display_number = str(block.get("display_number") or "").strip()
                if display_number in question_by_number:
                    question = question_by_number[display_number]
                    answer_text = self._normalize_answer_text(str(block.get("answer_text") or block.get("cleaned_text") or block.get("raw_text") or ""))
                    if answer_text:
                        needs_review = bool(block.get("needs_review", False))
                        result[question.id] = {
                            "raw_answer_text": str(block.get("raw_text") or ""),
                            "answer_text": answer_text,
                            "confidence": float(block.get("confidence") or 0.95),
                            "page_numbers": block.get("page_numbers") if isinstance(block.get("page_numbers"), list) else [block.get("start_page", 1)],
                            "match_tier": "needs_review" if needs_review else "numbered",
                            "mapping_reason": str(block.get("review_reason") or f"matched display number {display_number}"),
                            "answer_block": block,
                        }

        # Fall back to extracting from raw page text for any unanswered questions
        for question in questions:
            if question.id in result:
                continue
            for page in pages:
                page_text = str(page.get("text", "") or "")
                page_num = int(page.get("page", 1))
                for num_str in [question.number] + [n for n in expected_numbers if question_by_number.get(n) is question]:
                    patterns = self._question_anchor_patterns(num_str)
                    for pattern in patterns:
                        match = pattern.search(page_text)
                        if match:
                            start = match.end()
                            remainder = page_text[start:].strip()
                            if remainder:
                                answer_text = self._normalize_answer_text(remainder)
                                result[question.id] = {
                                    "raw_answer_text": answer_text,
                                    "answer_text": answer_text,
                                    "confidence": 0.95,
                                    "page_numbers": [page_num],
                                    "match_tier": "numbered",
                                    "mapping_reason": f"extracted from page {page_num} via anchor {num_str}",
                                }
                            break
                    if question.id in result:
                        break
                if question.id in result:
                    break

        for question in questions:
            if question.id not in result:
                result[question.id] = {
                    "raw_answer_text": "",
                    "answer_text": "",
                    "confidence": 0.1,
                    "page_numbers": [],
                    "match_tier": "missing",
                    "mapping_reason": "no answer mapped",
                }

        return result
