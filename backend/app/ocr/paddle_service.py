import asyncio
from difflib import SequenceMatcher
import logging
import math
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.config import Settings, get_settings
from app.ocr.contracts import LayoutBlock, LayoutLine, LayoutPage, OCRDocument, OCRLine as OCRStructuredLine, OCRPage as OCRStructuredPage, OCRWord as OCRStructuredWord
from app.ocr.diagnostics import get_correlation_id, get_request_type
from app.ocr.language_router import OCRLanguageRouter
from app.ocr.ocr_engine import PaddleOCREngine
from app.ocr.paddle_provider import PaddleOCRProvider
from app.ocr.postprocess import OCRPostProcessor
from app.ocr.preprocess import OCRPreprocessor
from app.ocr.vision_assist import OCRVisionAssist
from app.utils.language import detect_language_from_text, paddle_language_candidates

logger = logging.getLogger(__name__)


@dataclass
class OCRBlock:
    text: str
    confidence: float
    bbox: list[float]
    reading_order: int
    kind: str = "text"


@dataclass
class OCRPage:
    page: int
    text: str
    confidence: float
    width: int = 0
    height: int = 0
    raw_text: str = ""
    cleaned_text: str = ""
    orientation_degrees: int = 0
    blocks: list[OCRBlock] = field(default_factory=list)
    tables: list[dict[str, Any]] = field(default_factory=list)
    preprocessing: str = "original"
    text_length: int = 0
    source_image_path: str | None = None
    processed_image_path: str | None = None
    ocr_runs: list[dict[str, Any]] = field(default_factory=list)
    preprocessing_duration_ms: int = 0
    ocr_duration_ms: int = 0
    postprocess_duration_ms: int = 0
    selected_language: str | None = None
    detected_language: str | None = None
    cleanup_corrections: list[dict[str, Any]] = field(default_factory=list)
    structured_ocr: dict[str, Any] = field(default_factory=dict)
    anchors: list[dict[str, Any]] = field(default_factory=list)
    selected_variant_anchors: list[dict[str, Any]] = field(default_factory=list)
    merged_anchors: list[dict[str, Any]] = field(default_factory=list)
    repaired_anchors: list[dict[str, Any]] = field(default_factory=list)
    rejected_anchors: list[dict[str, Any]] = field(default_factory=list)
    timing_breakdown: dict[str, int] = field(default_factory=dict)
    candidate_run_count: int = 0
    fallback_used: bool = False
    diagram_regions: list[dict[str, Any]] = field(default_factory=list)
    reconstructed_lines: list[dict[str, Any]] = field(default_factory=list)
    layout_blocks: list[dict[str, Any]] = field(default_factory=list)
    layout_page: dict[str, Any] = field(default_factory=dict)
    projected_raw_text: str = ""
    projected_cleaned_text: str = ""
    layout_metrics: dict[str, Any] = field(default_factory=dict)
    cleanup_mode: str = "page_minimal"
    merged_blocks: list[dict[str, Any]] = field(default_factory=list)
    region_runs: list[dict[str, Any]] = field(default_factory=list)
    merge_diagnostics: dict[str, Any] = field(default_factory=dict)
    region_coverage: dict[str, Any] = field(default_factory=dict)
    vision_assist_used: bool = False
    vision_regions: list[dict[str, Any]] = field(default_factory=list)
    vision_merge_diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class OCRRunResult:
    pages: list[OCRPage]
    processed_paths: list[Path]

    @property
    def full_text(self) -> str:
        return "\n\n".join(page.text for page in self.pages if page.text.strip())

    @property
    def average_confidence(self) -> float:
        pages = [page for page in self.pages if page.text.strip()]
        if not pages:
            return 0.0
        return sum(page.confidence for page in pages) / len(pages)

    def public_payload(self) -> dict[str, Any]:
        return {"pages": [{"page": page.page, "text": page.text} for page in self.pages]}


@dataclass
class OCRVariantResult:
    method: str
    text: str
    confidence: float
    blocks: list[OCRBlock]
    orientation_degrees: int
    tables: list[dict[str, Any]]
    image_path: Path
    raw_result: Any = None
    duration_ms: int = 0
    selected_language: str = "en"
    detected_language: str = "en"
    deskew_angle: float = 0.0
    rotation: int = 0
    resize_factor: float = 1.0
    crop_box: list[int] = field(default_factory=list)
    detected_anchors: list[str] = field(default_factory=list)
    anchor_records: list[dict[str, Any]] = field(default_factory=list)
    duplicate_line_count: int = 0
    junk_ratio: float = 1.0
    script_char_count: int = 0
    script_ratio: float = 0.0
    lexical_char_count: int = 0
    lexical_ratio: float = 0.0
    anchor_only: bool = False
    requested_language: str | None = None
    line_language_hints: dict[int, str] = field(default_factory=dict)
    stage: str = "primary"
    selection_score: tuple[Any, ...] = field(default_factory=tuple)
    selection_debug: dict[str, Any] = field(default_factory=dict)
    reconstructed_lines: list[dict[str, Any]] = field(default_factory=list)
    layout_blocks: list[dict[str, Any]] = field(default_factory=list)
    layout_page: dict[str, Any] = field(default_factory=dict)
    layout_metrics: dict[str, Any] = field(default_factory=dict)
    projected_text: str = ""
    region_name: str | None = None
    region_box: list[int] = field(default_factory=list)


class PaddleOCRService:
    PRIMARY_VARIANTS: tuple[str, ...] = ("original", "notebook_enhanced", "notebook_binary", "line_softened")
    FALLBACK_VARIANTS: tuple[str, ...] = ("grayscale", "contrast_enhanced", "adaptive_threshold", "sharpened")
    MIN_TEXT_LENGTH = 24
    MIN_ANCHOR_COUNT = 1
    MAX_JUNK_RATIO = 0.35
    MIN_SCRIPT_RATIO = 0.15
    HEARTBEAT_INTERVAL_SECONDS = 5.0
    ANSWER_SHEET_SOURCE_KINDS = {"generic", "submission"}

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._engines: dict[str, Any] = {}
        self.router = OCRLanguageRouter()
        self.preprocessor = OCRPreprocessor()
        self.postprocessor = OCRPostProcessor(router=self.router)
        self.engine = PaddleOCREngine(settings=self.settings, router=self.router)
        self.provider = PaddleOCRProvider(self.settings)
        self.vision_assist = OCRVisionAssist(self.settings)

    async def extract(
        self,
        file_path: Path,
        source_kind: str = "generic",
        submission_id: int | None = None,
        language: str | None = None,
    ) -> OCRRunResult:
        ocr_mode = self._ocr_mode_for_source(source_kind)
        logger.info(
            "ocr.extract.started correlation_id=%s request_type=%s file_path=%s source_kind=%s ocr_mode=%s submission_id=%s language=%s",
            get_correlation_id(),
            get_request_type(),
            file_path,
            source_kind,
            ocr_mode,
            submission_id,
            language,
        )
        if file_path.suffix.lower() == ".docx":
            return await asyncio.to_thread(self._extract_docx, file_path, language)
        image_paths = await asyncio.to_thread(self._to_images, file_path, source_kind, submission_id)
        pages: list[OCRPage] = []
        for page_number, image_path in enumerate(image_paths, start=1):
            logger.info(
                "ocr.page_started correlation_id=%s request_type=%s submission_id=%s page=%s image=%s language=%s",
                get_correlation_id(),
                get_request_type(),
                submission_id,
                page_number,
                image_path,
                language,
            )
            page = await asyncio.to_thread(self._extract_image_page, image_path, page_number, source_kind, language, ocr_mode)
            pages.append(page)
            logger.info(
                "ocr.page_completed correlation_id=%s request_type=%s submission_id=%s page=%s preprocessing=%s text_length=%s average_confidence=%.4f total_ocr_calls=%s",
                get_correlation_id(),
                get_request_type(),
                submission_id,
                page_number,
                page.preprocessing,
                page.text_length,
                page.confidence,
                len(page.ocr_runs),
            )
        logger.info(
            "ocr.extract.completed correlation_id=%s request_type=%s file_path=%s page_count=%s language=%s",
            get_correlation_id(),
            get_request_type(),
            file_path,
            len(pages),
            language,
        )
        return OCRRunResult(pages=pages, processed_paths=image_paths)

    def preprocess_image(self, image: np.ndarray, source_kind: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        result = self.preprocessor.process(image, source_kind)
        return result.variants, result.meta

    def correct_orientation(self, image: np.ndarray) -> tuple[np.ndarray, int]:
        return self.preprocessor.correct_orientation(image)

    def deskew_image(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        return self.preprocessor.deskew_image(image)

    def remove_borders(self, image: np.ndarray) -> tuple[np.ndarray, list[int]]:
        return self.preprocessor.remove_borders(image)

    def add_padding(self, image: np.ndarray, source_kind: str) -> np.ndarray:
        return self.preprocessor.add_padding(image, source_kind)

    def to_grayscale(self, image: np.ndarray) -> np.ndarray:
        return self.preprocessor.to_grayscale(image)

    def enhance_handwriting(self, grayscale: np.ndarray) -> np.ndarray:
        return self.preprocessor.enhance_handwriting(grayscale)

    def enhance_notebook_photo(self, grayscale: np.ndarray) -> np.ndarray:
        return self.preprocessor.enhance_notebook_photo(grayscale)

    def contrast_enhance(self, grayscale: np.ndarray) -> np.ndarray:
        return self.preprocessor.contrast_enhance(grayscale)

    def adaptive_threshold(self, grayscale: np.ndarray) -> np.ndarray:
        return self.preprocessor.adaptive_threshold(grayscale)

    def sharpen_image(self, grayscale: np.ndarray) -> np.ndarray:
        return self.preprocessor.sharpen_image(grayscale)

    def _line_based_orientation(self, image: np.ndarray) -> int:
        return self.preprocessor._line_based_orientation(image)

    def resize_if_small(self, image: np.ndarray, source_kind: str) -> tuple[np.ndarray, float]:
        return self.preprocessor.resize_if_small(image, source_kind)

    def _engine_instance(self, language: str, mode: str = "document") -> Any:
        cache_key = f"{mode}:{language}"
        if cache_key in self._engines:
            logger.info(
                "paddleocr_engine_instance_cache_hit correlation_id=%s request_type=%s language=%s mode=%s cache_size=%s",
                get_correlation_id(),
                get_request_type(),
                language,
                mode,
                len(self._engines),
            )
            return self._engines[cache_key]
        try:
            engine = self.engine.engine(language, mode=mode)
        except Exception as exc:
            logger.exception(
                "paddleocr_init_failed correlation_id=%s request_type=%s language=%s mode=%s",
                get_correlation_id(),
                get_request_type(),
                language,
                mode,
                exc_info=exc,
            )
            if language != "en":
                logger.warning(
                    "paddleocr_init_fallback correlation_id=%s request_type=%s language=%s mode=%s fallback=en",
                    get_correlation_id(),
                    get_request_type(),
                    language,
                    mode,
                )
                return self._engine_instance("en", mode=mode)
            raise RuntimeError(f"PaddleOCR initialization failed for language '{language}'.") from exc
        self._engines[cache_key] = engine
        return engine

    def _to_images(self, file_path: Path, source_kind: str, submission_id: int | None = None) -> list[Path]:
        started = time.perf_counter()
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            dpi = self.settings.submission_ocr_dpi if source_kind == "submission" else self.settings.assessment_ocr_dpi
            try:
                paths = self._pdf2image_paths(file_path, dpi, source_kind)
                logger.info(
                    "ocr.source_converted correlation_id=%s request_type=%s submission_id=%s method=pdf2image page_count=%s duration_ms=%s paths=%s",
                    get_correlation_id(),
                    get_request_type(),
                    submission_id,
                    len(paths),
                    max(0, int((time.perf_counter() - started) * 1000)),
                    [str(path) for path in paths],
                )
                return paths
            except Exception as pdf_exc:
                logger.warning(
                    "ocr.source_convert_failed correlation_id=%s request_type=%s submission_id=%s method=pdf2image error=%s",
                    get_correlation_id(),
                    get_request_type(),
                    submission_id,
                    pdf_exc,
                )
                try:
                    paths = self._pymupdf_paths(file_path, dpi, source_kind)
                    logger.info(
                        "ocr.source_converted correlation_id=%s request_type=%s submission_id=%s method=pymupdf page_count=%s duration_ms=%s paths=%s",
                        get_correlation_id(),
                        get_request_type(),
                        submission_id,
                        len(paths),
                        max(0, int((time.perf_counter() - started) * 1000)),
                        [str(path) for path in paths],
                    )
                    return paths
                except Exception as fitz_exc:
                    logger.exception(
                        "pdf_conversion_failed correlation_id=%s request_type=%s submission_id=%s",
                        get_correlation_id(),
                        get_request_type(),
                        submission_id,
                        exc_info=fitz_exc,
                    )
                    message = "PDF conversion failed. Install poppler." if self._looks_like_poppler_error(pdf_exc) else "PDF conversion failed."
                    raise RuntimeError(message) from fitz_exc
        logger.info(
            "ocr.source_ready correlation_id=%s request_type=%s submission_id=%s file_path=%s duration_ms=%s",
            get_correlation_id(),
            get_request_type(),
            submission_id,
            file_path,
            max(0, int((time.perf_counter() - started) * 1000)),
        )
        return [file_path]

    def _extract_docx(self, file_path: Path, language: str | None = None) -> OCRRunResult:
        try:
            from docx import Document
        except Exception as exc:
            raise RuntimeError("python-docx is required for DOCX uploads.") from exc
        document = Document(str(file_path))
        parts = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
        tables: list[dict[str, Any]] = []
        for table_index, table in enumerate(document.tables, start=1):
            rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
            tables.append({"table": table_index, "rows": rows})
            parts.extend(" | ".join(cell for cell in row if cell) for row in rows)
        text = "\n".join(part for part in parts if part)
        page = OCRPage(
            page=1,
            text=text,
            confidence=1.0 if text else 0.0,
            width=0,
            height=0,
            raw_text=text,
            cleaned_text=text,
            tables=tables,
            preprocessing="docx_text",
            text_length=len(text),
            processed_image_path=str(file_path),
            selected_language=language or "en",
            detected_language=detect_language_from_text(text, language),
            structured_ocr=OCRDocument(
                provider_name="docx_text",
                source_path=str(file_path),
                pages=[
                    OCRStructuredPage(
                        page_number=1,
                        width=0,
                        height=0,
                        rotation=0,
                        confidence=1.0 if text else 0.0,
                        lines=[OCRStructuredLine(id=index, text=part, confidence=1.0, bbox=[0, 0, 0, 0], words=[]) for index, part in enumerate(parts, start=1)],
                        words=[],
                    )
                ],
            ).to_dict(),
            reconstructed_lines=[
                {
                    "id": 1,
                    "text": text,
                    "bbox": [0.0, 0.0, 0.0, 0.0],
                    "confidence": 1.0 if text else 0.0,
                    "reading_order": 1,
                    "source_block_orders": [],
                }
            ] if text else [],
            layout_blocks=[
                {
                    "id": 1,
                    "bbox": [0.0, 0.0, 0.0, 0.0],
                    "confidence": 1.0 if text else 0.0,
                    "block_type": "paragraph",
                    "line_ids": [1],
                    "reconstructed_text": text,
                    "reading_order": 1,
                    "metadata": {},
                }
            ] if text else [],
            layout_page={
                "page_number": 1,
                "lines": [],
                "blocks": [
                    {
                        "id": 1,
                        "bbox": [0.0, 0.0, 0.0, 0.0],
                        "confidence": 1.0 if text else 0.0,
                        "block_type": "paragraph",
                        "line_ids": [1],
                        "reconstructed_text": text,
                        "reading_order": 1,
                        "metadata": {},
                    }
                ] if text else [],
                "reading_order": [1] if text else [],
            },
            projected_raw_text=text,
            projected_cleaned_text=text,
            layout_metrics={
                "line_count": 1 if text else 0,
                "block_count": 1 if text else 0,
                "orphan_line_count": 0,
                "paragraph_block_count": 1 if text else 0,
                "list_block_count": 0,
                "answer_block_count": 0,
                "multiline_block_count": 0,
                "layout_continuity_score": 1.0 if text else 0.0,
                "paragraph_quality_score": 1.0 if text else 0.0,
                "language_script_score": 1.0 if text else 0.0,
                "anchor_quality_score": 0.0,
                "layout_reading_order": [1] if text else [],
            },
            cleanup_mode="page_minimal",
        )
        return OCRRunResult(pages=[page], processed_paths=[file_path])

    def _extract_image_page(self, image_path: Path, page_number: int, source_kind: str, language: str | None, ocr_mode: str | None = None) -> OCRPage:
        ocr_mode = ocr_mode or self._ocr_mode_for_source(source_kind)
        logger.info(
            "ocr.image_load.started correlation_id=%s request_type=%s page=%s image_path=%s ocr_mode=%s",
            get_correlation_id(),
            get_request_type(),
            page_number,
            image_path,
            ocr_mode,
        )
        image = cv2.imread(str(image_path))
        if image is None:
            logger.error(
                "ocr.image_load.failed correlation_id=%s request_type=%s page=%s image_path=%s",
                get_correlation_id(),
                get_request_type(),
                page_number,
                image_path,
            )
            raise RuntimeError(f"Unable to read image for OCR: {image_path}")
        image_height, image_width = image.shape[:2]
        logger.info(
            "ocr.image_load.completed correlation_id=%s request_type=%s page=%s image_path=%s shape=%s dtype=%s",
            get_correlation_id(),
            get_request_type(),
            page_number,
            image_path,
            tuple(image.shape),
            str(image.dtype),
        )
        total_started = time.perf_counter()
        preprocessing_started = time.perf_counter()
        logger.info(
            "ocr.preprocessing.started correlation_id=%s request_type=%s page=%s image_path=%s",
            get_correlation_id(),
            get_request_type(),
            page_number,
            image_path,
        )
        variants, preprocess_meta = self.preprocess_image(image, source_kind)
        preprocessing_duration_ms = max(0, int((time.perf_counter() - preprocessing_started) * 1000))
        logger.info(
            "ocr.preprocessing.completed correlation_id=%s request_type=%s page=%s image_path=%s duration_ms=%s variants=%s",
            get_correlation_id(),
            get_request_type(),
            page_number,
            image_path,
            preprocessing_duration_ms,
            list(variants.keys()),
        )
        runs: list[OCRVariantResult] = []
        primary_ocr_ms = 0
        fallback_ocr_ms = 0
        candidate_language = paddle_language_candidates(language)[0]
        logger.info(
            "ocr.candidate_loop.started correlation_id=%s request_type=%s page=%s language=%s ocr_mode=%s primary_variants=%s fallback_variants=%s",
            get_correlation_id(),
            get_request_type(),
            page_number,
            candidate_language,
            ocr_mode,
            list(self.PRIMARY_VARIANTS),
            list(self.FALLBACK_VARIANTS),
        )

        for method in self.PRIMARY_VARIANTS:
            variant_image = variants.get(method)
            if variant_image is None:
                continue
            variant_path = self._save_variant_image(image_path, page_number, method, variant_image)
            run = self._execute_variant(
                variant_path=variant_path,
                page_number=page_number,
                method=method,
                ocr_language=candidate_language,
                preprocess_meta=preprocess_meta,
                requested_language=language,
                stage="primary",
                ocr_mode=ocr_mode,
            )
            if run is None:
                continue
            primary_ocr_ms += run.duration_ms
            runs.append(run)
            logger.info(
                "ocr.candidate.completed correlation_id=%s request_type=%s page=%s attempt=%s stage=%s variant=%s language=%s duration_ms=%s",
                get_correlation_id(),
                get_request_type(),
                page_number,
                len(runs),
                run.stage,
                method,
                candidate_language,
                run.duration_ms,
            )
        if not runs:
            raise RuntimeError("PaddleOCR execution failed.")
        logger.info(
            "ocr.candidate_selection.started correlation_id=%s request_type=%s page=%s attempted_calls=%s",
            get_correlation_id(),
            get_request_type(),
            page_number,
            len(runs),
        )
        best_primary = max(runs, key=self._variant_score)
        fallback_used = self._needs_fallback(best_primary, language)
        if fallback_used:
            for method in self.FALLBACK_VARIANTS:
                variant_image = variants.get(method)
                if variant_image is None:
                    continue
                variant_path = self._save_variant_image(image_path, page_number, method, variant_image)
                run = self._execute_variant(
                    variant_path=variant_path,
                    page_number=page_number,
                    method=method,
                    ocr_language=candidate_language,
                    preprocess_meta=preprocess_meta,
                    requested_language=language,
                    stage="fallback",
                    ocr_mode=ocr_mode,
                )
                if run is None:
                    continue
                fallback_ocr_ms += run.duration_ms
                runs.append(run)
                logger.info(
                    "ocr.candidate.completed correlation_id=%s request_type=%s page=%s attempt=%s stage=%s variant=%s language=%s duration_ms=%s",
                    get_correlation_id(),
                    get_request_type(),
                    page_number,
                    len(runs),
                    run.stage,
                    method,
                    candidate_language,
                    run.duration_ms,
                )
        postprocess_started = time.perf_counter()
        logger.info(
            "ocr.candidate_selection.completed correlation_id=%s request_type=%s page=%s attempted_calls=%s fallback_used=%s",
            get_correlation_id(),
            get_request_type(),
            page_number,
            len(runs),
            fallback_used,
        )
        best = max(runs, key=self._variant_score)
        region_runs: list[OCRVariantResult] = []
        if self._should_run_region_recovery(best_primary, language, source_kind):
            top_primary_runs = self._top_region_candidate_runs(runs)
            region_started = time.perf_counter()
            for primary_run in top_primary_runs:
                variant_image = variants.get(primary_run.method)
                if variant_image is None:
                    continue
                for region_name, region_box, cropped_image in self._generate_region_crops(variant_image):
                    region_path = self._save_variant_region_image(image_path, page_number, primary_run.method, region_name, cropped_image)
                    run = self._execute_variant(
                        variant_path=region_path,
                        page_number=page_number,
                        method=primary_run.method,
                        ocr_language=candidate_language,
                        preprocess_meta=preprocess_meta,
                        requested_language=language,
                        stage=f"region:{region_name}",
                        ocr_mode=ocr_mode,
                        region_name=region_name,
                        region_box=region_box,
                    )
                    if run is None:
                        continue
                    region_runs.append(run)
            runs.extend(region_runs)
            fallback_ocr_ms += max(0, int((time.perf_counter() - region_started) * 1000))
        merged_blocks, merge_diagnostics, region_coverage = self._merge_page_blocks(
            base_run=best,
            region_runs=region_runs,
            image_width=image_width,
            image_height=image_height,
        )
        diagram_regions = self._detect_diagram_regions(best.blocks, image_width, image_height)
        vision_assist_used = False
        vision_regions: list[dict[str, Any]] = []
        vision_merge_diagnostics: dict[str, Any] = {}
        if self._should_run_vision_assist(best, merged_blocks, image_width, image_height, diagram_regions):
            vision_regions, vision_merge_diagnostics = self._run_vision_assist(
                image_path=best.image_path,
                language=language or best.selected_language,
                existing_text=best.projected_text or best.text,
            )
            vision_blocks = self._vision_regions_to_blocks(vision_regions)
            if vision_blocks:
                merged_blocks = self._merge_assist_blocks(merged_blocks, vision_blocks)
                vision_assist_used = True
        logger.info(
            "ocr.postprocess.started correlation_id=%s request_type=%s page=%s selected_variant=%s selected_language=%s",
            get_correlation_id(),
            get_request_type(),
            page_number,
            best.method,
            best.selected_language,
        )
        row_centers = self._estimate_notebook_rows(merged_blocks)
        reconstructed_lines = self._reconstruct_lines(merged_blocks, image_width=image_width, row_centers=row_centers)
        if self._should_fallback_from_merged_blocks(merged_blocks, reconstructed_lines, best.blocks):
            merge_diagnostics["fallback_to_base"] = True
            merge_diagnostics["fallback_reason"] = "suspicious_line_collapse"
            merged_blocks = [block for block in best.blocks if self._valid_bbox(block.bbox) and block.text.strip()]
            row_centers = self._estimate_notebook_rows(merged_blocks)
            reconstructed_lines = self._reconstruct_lines(merged_blocks, image_width=image_width, row_centers=row_centers)
        else:
            merge_diagnostics["fallback_to_base"] = False
        layout_page_obj = self._reconstruct_layout(reconstructed_lines, page_number=page_number)
        classified_layout = self._classify_layout_blocks(layout_page_obj)
        projected_raw_text = self._project_layout_text(classified_layout.blocks)
        reconstructed_text = projected_raw_text or best.projected_text or best.text
        cleaned_text, cleanup_corrections = self._cleanup_text(reconstructed_text, language or best.selected_language)
        postprocess_duration_ms = max(0, int((time.perf_counter() - postprocess_started) * 1000))
        logger.info(
            "ocr.postprocess.completed correlation_id=%s request_type=%s page=%s preprocessing=%s text_length=%s average_confidence=%.4f duration_ms=%s",
            get_correlation_id(),
            get_request_type(),
            page_number,
            best.method,
            len(cleaned_text),
            best.confidence,
            postprocess_duration_ms,
        )
        parse_started = time.perf_counter()
        logger.info(
            "ocr.parse.started correlation_id=%s request_type=%s page=%s selected_variant=%s",
            get_correlation_id(),
            get_request_type(),
            page_number,
            best.method,
        )
        structured_page = self.provider._parse_page(best.raw_result, best.image_path, page_number)
        selected_parse_ms = max(0, int((time.perf_counter() - parse_started) * 1000))
        logger.info(
            "ocr.parse.completed correlation_id=%s request_type=%s page=%s selected_variant=%s duration_ms=%s",
            get_correlation_id(),
            get_request_type(),
            page_number,
            best.method,
            selected_parse_ms,
        )
        structured_page = self._with_reconstructed_lines(structured_page, reconstructed_lines)
        anchor_records = self._anchor_records_from_page(structured_page)
        timing_breakdown = {
            "preprocessing_ms": preprocessing_duration_ms,
            "primary_ocr_ms": primary_ocr_ms,
            "fallback_ocr_ms": fallback_ocr_ms,
            "selected_parse_ms": selected_parse_ms,
            "postprocessing_ms": postprocess_duration_ms,
            "total_ms": max(0, int((time.perf_counter() - total_started) * 1000)),
        }
        logger.info(
            "ocr.page_summary correlation_id=%s request_type=%s page=%s total_ocr_calls=%s total_duration_ms=%s last_completed_stage=%s",
            get_correlation_id(),
            get_request_type(),
            page_number,
            len(runs),
            timing_breakdown["total_ms"],
            "response_payload",
        )
        return OCRPage(
            page=page_number,
            text=cleaned_text,
            confidence=best.confidence,
            width=image_width,
            height=image_height,
            raw_text=reconstructed_text,
            cleaned_text=cleaned_text,
            orientation_degrees=best.orientation_degrees,
            blocks=merged_blocks,
            tables=best.tables,
            preprocessing=best.method,
            text_length=len(cleaned_text),
            source_image_path=str(image_path),
            processed_image_path=str(best.image_path),
            preprocessing_duration_ms=preprocessing_duration_ms,
            ocr_duration_ms=primary_ocr_ms + fallback_ocr_ms + selected_parse_ms,
            postprocess_duration_ms=postprocess_duration_ms,
            selected_language=best.selected_language,
            detected_language=best.detected_language,
            cleanup_corrections=cleanup_corrections,
            structured_ocr=OCRDocument(
                provider_name=self.provider.name,
                source_path=str(best.image_path),
                pages=[structured_page],
            ).to_dict(),
            anchors=anchor_records,
            selected_variant_anchors=anchor_records,
            merged_anchors=anchor_records,
            timing_breakdown=timing_breakdown,
            candidate_run_count=len(runs),
            fallback_used=fallback_used,
            diagram_regions=diagram_regions,
            reconstructed_lines=reconstructed_lines,
            layout_blocks=[self._layout_block_to_dict(block) for block in classified_layout.blocks],
            layout_page=classified_layout.to_dict(),
            projected_raw_text=projected_raw_text,
            projected_cleaned_text=cleaned_text,
            layout_metrics=self._layout_metrics_from_page(classified_layout),
            cleanup_mode="page_minimal",
            merged_blocks=[self._ocr_block_to_dict(block) for block in merged_blocks],
            region_runs=[self._region_run_to_dict(run) for run in region_runs],
            merge_diagnostics=merge_diagnostics,
            region_coverage=region_coverage,
            vision_assist_used=vision_assist_used,
            vision_regions=vision_regions,
            vision_merge_diagnostics=vision_merge_diagnostics,
            ocr_runs=[
                {
                    "preprocessing": run.method,
                    "selected_variant": run.method == best.method,
                    "stage": run.stage,
                    "region_name": run.region_name,
                    "region_box": run.region_box,
                    "rotation": run.rotation,
                    "deskew_angle": run.deskew_angle,
                    "resize_factor": run.resize_factor,
                    "crop_box": run.crop_box,
                    "detected_anchors": run.detected_anchors,
                    "anchor_records": run.anchor_records,
                    "duplicate_line_count": run.duplicate_line_count,
                    "junk_ratio": run.junk_ratio,
                    "selected_language": run.selected_language,
                    "detected_language": run.detected_language,
                    "confidence": run.confidence,
                    "text_length": len(run.text),
                    "text": run.text,
                    "script_char_count": run.script_char_count,
                    "script_ratio": run.script_ratio,
                    "lexical_char_count": run.lexical_char_count,
                    "lexical_ratio": run.lexical_ratio,
                    "anchor_only": run.anchor_only,
                    "selection_score": list(run.selection_score),
                    "selection_debug": run.selection_debug,
                    "line_language_hints": run.line_language_hints,
                    "reconstructed_lines": run.reconstructed_lines,
                    "layout_blocks": run.layout_blocks,
                    "layout_page": run.layout_page,
                    "layout_metrics": run.layout_metrics,
                    "projected_text": run.projected_text,
                    "processed_image_path": str(run.image_path),
                    "duration_ms": run.duration_ms,
                }
                for run in runs
            ],
        )

    def _execute_variant(
        self,
        variant_path: Path,
        page_number: int,
        method: str,
        ocr_language: str,
        preprocess_meta: dict[str, Any],
        requested_language: str | None,
        stage: str,
        ocr_mode: str,
        region_name: str | None = None,
        region_box: list[int] | None = None,
    ) -> OCRVariantResult | None:
        logger.info(
            "ocr.candidate.started correlation_id=%s request_type=%s page=%s stage=%s variant=%s language=%s image_path=%s",
            get_correlation_id(),
            get_request_type(),
            page_number,
            stage,
            method,
            ocr_language,
            variant_path,
        )
        variant_started = time.perf_counter()
        try:
            raw = self._run_ocr(variant_path, ocr_language, method=method, page_number=page_number, mode=ocr_mode)
        except Exception as exc:
            logger.warning(
                "paddleocr_variant_failed correlation_id=%s request_type=%s page=%s method=%s language=%s error=%s",
                get_correlation_id(),
                get_request_type(),
                page_number,
                method,
                ocr_language,
                exc,
            )
            return None
        duration_ms = max(0, int((time.perf_counter() - variant_started) * 1000))
        logger.info(
            "ocr.inference.returned correlation_id=%s request_type=%s page=%s stage=%s variant=%s language=%s duration_ms=%s",
            get_correlation_id(),
            get_request_type(),
            page_number,
            stage,
            method,
            ocr_language,
            duration_ms,
        )
        logger.info(
            "ocr.parse_candidate.started correlation_id=%s request_type=%s page=%s stage=%s variant=%s language=%s",
            get_correlation_id(),
            get_request_type(),
            page_number,
            stage,
            method,
            ocr_language,
        )
        blocks = self._parse_blocks(raw)
        if region_box:
            self._offset_blocks(blocks, region_box)
        keep_threshold = self.settings.ocr_confidence_threshold
        if ocr_mode == "answer_sheet":
            keep_threshold = max(0.30, self.settings.ocr_confidence_threshold - 0.30)
        kept = [
            block
            for block in blocks
            if (
                block.confidence >= keep_threshold
                or (ocr_mode == "answer_sheet" and (self._looks_script_bearing(block.text) or len(block.text.strip()) >= 2))
            )
        ]
        kept.sort(key=lambda block: (self._row_bucket(block.bbox), block.bbox[0] if block.bbox else 0))
        for index, block in enumerate(kept, start=1):
            block.reading_order = index
        text = "\n".join(block.text for block in kept)
        line_language_hints = self.engine.reroute_line_languages([block.text for block in kept], requested_language)
        confidence = sum(block.confidence for block in kept) / len(kept) if kept else 0.0
        detected_language = detect_language_from_text(text, requested_language or ocr_language)
        detected_anchors = self._detect_answer_anchors(text)
        structured_page = self.provider._parse_page(raw, variant_path, page_number)
        if region_box:
            self._offset_structured_page(structured_page, region_box)
        anchor_records = self._anchor_records_from_page(structured_page)
        logger.info(
            "ocr.parse_candidate.completed correlation_id=%s request_type=%s page=%s stage=%s variant=%s language=%s block_count=%s",
            get_correlation_id(),
            get_request_type(),
            page_number,
            stage,
            method,
            ocr_language,
            len(kept),
        )
        image_meta = self._image_file_metadata(variant_path)
        image_width = int(image_meta["shape"][1]) if image_meta.get("shape") else 0
        reconstructed_lines = self._reconstruct_lines(kept, image_width=image_width)
        layout_page = self._classify_layout_blocks(self._reconstruct_layout(reconstructed_lines, page_number=page_number))
        layout_metrics = self._layout_metrics_from_page(layout_page)
        projected_text = self._project_layout_text(layout_page.blocks)
        return self._build_variant_result(
            method=method,
            text=text,
            confidence=confidence,
            blocks=kept,
            orientation_degrees=self._detect_orientation(raw),
            tables=self._extract_tables(raw),
            image_path=variant_path,
            raw_result=raw,
            duration_ms=duration_ms,
            selected_language=ocr_language,
            detected_language=detected_language,
            deskew_angle=float(preprocess_meta["deskew_angle"]),
            rotation=int(preprocess_meta["rotation"]),
            resize_factor=float(preprocess_meta["resize_factor"]),
            crop_box=list(preprocess_meta["crop_box"]),
            detected_anchors=detected_anchors,
            anchor_records=anchor_records,
            duplicate_line_count=self._duplicate_line_count(text),
            junk_ratio=self._noise_ratio(text),
            requested_language=requested_language,
            line_language_hints=line_language_hints,
            stage=stage,
            reconstructed_lines=reconstructed_lines,
            layout_blocks=[self._layout_block_to_dict(block) for block in layout_page.blocks],
            layout_page=layout_page.to_dict(),
            layout_metrics=layout_metrics,
            projected_text=projected_text,
            region_name=region_name,
            region_box=list(region_box or []),
        )

    def _run_ocr(self, image_path: Path, language: str, method: str | None = None, page_number: int | None = None, mode: str = "document") -> Any:
        engine = self._engine_instance(language, mode=mode)
        metadata = self._image_file_metadata(image_path)
        correlation_id = get_correlation_id()
        request_type = get_request_type()
        logger.info(
            "ocr.inference.started correlation_id=%s request_type=%s page=%s variant=%s language=%s mode=%s image_path=%s image_shape=%s image_dtype=%s file_exists=%s file_size=%s",
            correlation_id,
            request_type,
            page_number,
            method,
            language,
            mode,
            image_path,
            metadata["shape"],
            metadata["dtype"],
            metadata["exists"],
            metadata["size_bytes"],
        )
        if not self._valid_image_metadata(metadata):
            logger.error(
                "ocr.inference.invalid_image correlation_id=%s request_type=%s page=%s variant=%s language=%s mode=%s image_path=%s file_exists=%s file_size=%s image_shape=%s image_variance=%.4f",
                correlation_id,
                request_type,
                page_number,
                method,
                language,
                mode,
                image_path,
                metadata["exists"],
                metadata["size_bytes"],
                metadata["shape"],
                metadata["variance"],
            )
            raise RuntimeError("Preprocessed image is invalid for OCR.")
        started = time.perf_counter()
        stop_event = threading.Event()
        heartbeat = threading.Thread(
            target=self._inference_heartbeat,
            args=(stop_event, started, correlation_id, request_type, language, image_path, method, page_number, mode),
            daemon=True,
        )
        heartbeat.start()
        try:
            try:
                return engine.ocr(str(image_path), cls=True)
            except TypeError:
                return engine.ocr(str(image_path))
        except Exception as exc:
            logger.exception(
                "paddleocr_run_failed correlation_id=%s request_type=%s page=%s variant=%s image=%s language=%s mode=%s",
                correlation_id,
                request_type,
                page_number,
                method,
                image_path,
                language,
                mode,
                exc_info=exc,
            )
            raise RuntimeError("PaddleOCR execution failed.") from exc
        finally:
            stop_event.set()
            heartbeat.join(timeout=0.1)
            logger.info(
                "ocr.inference.finished correlation_id=%s request_type=%s page=%s variant=%s language=%s mode=%s image_path=%s elapsed_ms=%s",
                correlation_id,
                request_type,
                page_number,
                method,
                language,
                mode,
                image_path,
                max(0, int((time.perf_counter() - started) * 1000)),
            )

    def _inference_heartbeat(
        self,
        stop_event: threading.Event,
        started: float,
        correlation_id: str | None,
        request_type: str | None,
        language: str,
        image_path: Path,
        method: str | None,
        page_number: int | None,
        mode: str,
    ) -> None:
        while not stop_event.wait(self.HEARTBEAT_INTERVAL_SECONDS):
            logger.warning(
                "ocr.inference.still_running correlation_id=%s request_type=%s page=%s variant=%s language=%s mode=%s image_path=%s elapsed_s=%.2f",
                correlation_id,
                request_type,
                page_number,
                method,
                language,
                mode,
                image_path,
                time.perf_counter() - started,
            )

    def _image_file_metadata(self, image_path: Path) -> dict[str, Any]:
        exists = image_path.exists()
        size_bytes = image_path.stat().st_size if exists else 0
        image = cv2.imread(str(image_path)) if exists else None
        return {
            "exists": exists,
            "size_bytes": size_bytes,
            "shape": tuple(image.shape) if image is not None else None,
            "dtype": str(image.dtype) if image is not None else None,
            "variance": float(np.var(image)) if image is not None else 0.0,
        }

    def _valid_image_metadata(self, metadata: dict[str, Any]) -> bool:
        shape = metadata.get("shape")
        if not metadata.get("exists") or not shape:
            return False
        if len(shape) < 2:
            return False
        height, width = int(shape[0]), int(shape[1])
        if min(height, width) < 16:
            return False
        if max(height, width) > 12000:
            return False
        if float(metadata.get("variance") or 0.0) <= 1.0:
            return False
        return True

    def _ocr_mode_for_source(self, source_kind: str) -> str:
        return "answer_sheet" if source_kind in self.ANSWER_SHEET_SOURCE_KINDS else "document"

    def _variant_score(self, run: OCRVariantResult) -> tuple[Any, ...]:
        if run.selection_score:
            return run.selection_score
        layout_continuity = float(run.layout_metrics.get("layout_continuity_score") or 0.0)
        paragraph_quality = float(run.layout_metrics.get("paragraph_quality_score") or 0.0)
        coverage_quality = float(run.layout_metrics.get("page_coverage_score") or 0.0)
        requested_language = str(run.requested_language or "").strip().lower()
        fallback_script_quality = run.script_ratio if requested_language in {"ta", "hi", "mixed"} else run.lexical_ratio
        language_quality = float(run.layout_metrics.get("language_script_score") or fallback_script_quality)
        anchor_quality = float(run.layout_metrics.get("anchor_quality_score") or 0.0)
        if coverage_quality <= 0.0:
            line_count = max(1, len([line for line in str(run.text or "").splitlines() if line.strip()]))
            coverage_quality = min(1.0, ((min(line_count, 12) / 12) * 0.5) + ((min(len(run.text), 600) / 600) * 0.5))
        layout_quality = min(1.0, (layout_continuity * 0.72) + (coverage_quality * 0.28))
        weighted_layout_score = (
            (layout_quality * 0.4)
            + (paragraph_quality * 0.2)
            + (language_quality * 0.2)
            + (max(min(run.confidence, 1.0), 0.0) * 0.1)
            + (anchor_quality * 0.1)
        )
        if run.anchor_only:
            weighted_layout_score -= 0.08
        if coverage_quality < 0.35:
            weighted_layout_score -= 0.06
        readable = len(run.detected_anchors)
        continuity = self._anchor_continuity_score(run.detected_anchors)
        earliest = self._earliest_anchor_bonus(run.detected_anchors)
        score = (
            round(weighted_layout_score, 4),
            round(layout_quality, 4),
            round(layout_continuity, 4),
            round(paragraph_quality, 4),
            round(coverage_quality, 4),
            round(language_quality, 4),
            readable,
            continuity,
            earliest,
            round(run.confidence - run.junk_ratio - (run.duplicate_line_count * 0.03), 4),
            -run.junk_ratio,
            min(len(run.text), 4000),
            -run.duplicate_line_count,
        )
        run.selection_score = score
        run.selection_debug = {
            "mode": "layout_weighted",
            "layout_quality_score": layout_quality,
            "layout_continuity_score": layout_continuity,
            "paragraph_quality_score": paragraph_quality,
            "page_coverage_score": coverage_quality,
            "language_script_score": language_quality,
            "anchor_quality_score": anchor_quality,
            "weighted_layout_score": round(weighted_layout_score, 4),
            "readable_anchor_count": readable,
            "anchor_continuity": continuity,
            "earliest_anchor_bonus": earliest,
            "confidence_minus_noise": score[3],
            "junk_ratio": run.junk_ratio,
            "text_length": len(run.text),
            "duplicate_line_count": run.duplicate_line_count,
        }
        return score

    def _build_variant_result(self, **kwargs: Any) -> OCRVariantResult:
        run = OCRVariantResult(**kwargs)
        requested_language = str(run.requested_language or "").strip().lower()
        script_char_count, script_ratio = self._script_metrics(run.text, requested_language)
        lexical_char_count, lexical_ratio = self._lexical_metrics(run.text)
        anchor_only = lexical_char_count <= max(2, len(run.detected_anchors)) and script_char_count == 0
        language_match = self._language_match_score(requested_language, run.detected_language, script_char_count)
        readable = len(run.detected_anchors)
        continuity = self._anchor_continuity_score(run.detected_anchors)
        earliest = self._earliest_anchor_bonus(run.detected_anchors)

        run.script_char_count = script_char_count
        run.script_ratio = script_ratio
        run.lexical_char_count = lexical_char_count
        run.lexical_ratio = lexical_ratio
        run.anchor_only = anchor_only
        run.selection_debug = {
            "mode": "pre_score_profile",
            "requested_language": requested_language,
            "detected_language": run.detected_language,
            "language_match": language_match,
            "script_char_count": script_char_count,
            "script_ratio": script_ratio,
            "lexical_char_count": lexical_char_count,
            "lexical_ratio": lexical_ratio,
            "anchor_only": anchor_only,
            "readable_anchor_count": readable,
            "anchor_continuity": continuity,
            "earliest_anchor_bonus": earliest,
            "junk_ratio": run.junk_ratio,
            "duplicate_line_count": run.duplicate_line_count,
        }
        return run

    def _script_metrics(self, text: str, requested_language: str) -> tuple[int, float]:
        content = "".join(char for char in str(text or "") if not char.isspace())
        if not content:
            return 0, 0.0
        if requested_language == "ta":
            count = sum(1 for char in content if "\u0B80" <= char <= "\u0BFF")
        elif requested_language == "hi":
            count = sum(1 for char in content if "\u0900" <= char <= "\u097F")
        elif requested_language == "mixed":
            count = sum(1 for char in content if ("\u0900" <= char <= "\u097F") or ("\u0B80" <= char <= "\u0BFF") or char.isalpha())
        else:
            count = sum(1 for char in content if char.isalpha())
        return count, count / max(len(content), 1)

    def _lexical_metrics(self, text: str) -> tuple[int, float]:
        content = "".join(char for char in str(text or "") if not char.isspace())
        if not content:
            return 0, 0.0
        count = sum(1 for char in content if char.isalpha() or ("\u0900" <= char <= "\u097F") or ("\u0B80" <= char <= "\u0BFF"))
        return count, count / max(len(content), 1)

    def _language_match_score(self, requested_language: str, detected_language: str, script_char_count: int) -> int:
        if requested_language == "mixed":
            return 3 if detected_language == "mixed" else (2 if detected_language in {"ta", "hi", "en"} and script_char_count > 0 else 0)
        if detected_language == requested_language:
            return 3
        if requested_language in {"ta", "hi"} and detected_language == "mixed" and script_char_count > 0:
            return 2
        if requested_language in {"ta", "hi"} and script_char_count > 0:
            return 1
        return 0

    def _numbering_hits(self, text: str) -> int:
        return len(re.findall(r"(?im)^\s*(?:ans(?:wer)?|question|q)?\s*\d+[)\].:\-]?", text))

    def _noise_ratio(self, text: str) -> float:
        if not text:
            return 1.0
        noisy = sum(1 for char in text if not (char.isalnum() or char.isspace() or char in ".,;:?!()/%-"))
        return noisy / max(len(text), 1)

    def _duplicate_line_count(self, text: str) -> int:
        lines = [line.strip().lower() for line in str(text or "").splitlines() if line.strip()]
        return max(0, len(lines) - len(set(lines)))

    def _detect_answer_anchors(self, text: str) -> list[str]:
        anchors: list[str] = []
        pattern = re.compile(
            r"(?im)^\s*(?:mcq|vsa|sa|la)\s*[-–]\s*(\d+)|^\s*(?:question|q(?:uestion)?\.?|answer|ans\.?)\s*(\d+)|^\s*\(?\s*(\d+)\s*\)?\s*[\)\].:\-]?"
        )
        for match in pattern.finditer(text or ""):
            value = next((group for group in match.groups() if group), "")
            if value:
                anchors.append(value)
        return anchors

    def _match_anchor_record(self, line: str) -> tuple[str, str, str] | None:
        pattern = re.compile(
            r"^\s*((?:MCQ|VSA|SA|LA)\s*[-–]\s*(\d+)|(?:Question|Q(?:uestion)?\.?|Answer|Ans\.?)\s*(\d+)|\(?\s*(\d+)\s*\)?\s*[\)\].:\-]?|([A-Za-z])\s*[\)\].:\-])",
            re.IGNORECASE,
        )
        match = pattern.match(line or "")
        if not match:
            return None
        groups = match.groups()
        numeric_groups = [group for group in groups[1:4] if group]
        alpha_group = groups[4]
        display_number = numeric_groups[0] if numeric_groups else ""
        candidate_type = "numeric" if display_number else ("alpha_like" if alpha_group else "unknown")
        return match.group(1).strip(), display_number, candidate_type

    def _anchor_records_from_page(self, page: OCRStructuredPage) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for line_index, line in enumerate(page.lines):
            match = self._match_anchor_record(line.text)
            if not match:
                continue
            records.append(
                {
                    "anchor": match[0],
                    "display_number": match[1],
                    "candidate_type": match[2],
                    "page": page.page_number,
                    "line_index": line_index,
                    "bbox": line.bbox,
                    "confidence": line.confidence,
                    "line_text": line.text,
                }
            )
        return records

    def _anchor_continuity_score(self, anchors: list[str]) -> int:
        numbers = []
        for anchor in anchors:
            try:
                numbers.append(int(anchor))
            except ValueError:
                continue
        return sum(1 for left, right in zip(numbers, numbers[1:]) if right == left + 1)

    def _earliest_anchor_bonus(self, anchors: list[str]) -> int:
        numbers = set()
        for anchor in anchors:
            try:
                numbers.add(int(anchor))
            except ValueError:
                continue
        return sum(1 for expected in (1, 2, 3) if expected in numbers)

    def _needs_fallback(self, run: OCRVariantResult, requested_language: str | None) -> bool:
        requested = str(requested_language or "").strip().lower()
        too_short = len(run.text.strip()) < self.MIN_TEXT_LENGTH
        too_few_anchors = len(run.detected_anchors) < self.MIN_ANCHOR_COUNT
        too_noisy = run.junk_ratio > self.MAX_JUNK_RATIO
        low_confidence = run.confidence < self.settings.ocr_confidence_threshold
        weak_script = requested in {"ta", "hi"} and run.script_ratio < self.MIN_SCRIPT_RATIO
        mostly_numeric = self._mostly_numeric_or_symbolic(run.text)
        layout_continuity = float(run.layout_metrics.get("layout_continuity_score") or 0.0)
        page_coverage = float(run.layout_metrics.get("page_coverage_score") or 0.0)
        retained_char_count = int(run.layout_metrics.get("retained_char_count") or 0)
        minimal_page_recovery = requested in {"ta", "hi", "mixed"} and retained_char_count < 60
        poor_layout = layout_continuity < 0.35 or (page_coverage < 0.2 and too_short) or minimal_page_recovery
        anchor_penalty = too_few_anchors if requested not in {"en", "mixed", "ta", "hi"} else False
        return any((too_short, anchor_penalty, too_noisy, low_confidence, weak_script, run.anchor_only, mostly_numeric, poor_layout))

    def _mostly_numeric_or_symbolic(self, text: str) -> bool:
        content = "".join(char for char in str(text or "") if not char.isspace())
        if not content:
            return True
        lexical = sum(1 for char in content if char.isalpha() or ("\u0900" <= char <= "\u097F") or ("\u0B80" <= char <= "\u0BFF"))
        return lexical / max(len(content), 1) < 0.25

    def _detect_diagram_regions(self, blocks: list[OCRBlock], image_width: int, image_height: int) -> list[dict[str, Any]]:
        if not blocks:
            return []
        candidates = [block for block in blocks if len(block.bbox) >= 4 and (block.bbox[2] - block.bbox[0]) < image_width * 0.5]
        if len(candidates) < 2:
            return []
        candidates.sort(key=lambda block: block.bbox[1])
        cluster = [block for block in candidates if image_height * 0.1 <= block.bbox[1] <= image_height * 0.75]
        if len(cluster) < 2:
            return []
        x1 = min(int(block.bbox[0]) for block in cluster)
        y1 = min(int(block.bbox[1]) for block in cluster)
        x2 = max(int(block.bbox[2]) for block in cluster)
        y2 = max(int(block.bbox[3]) for block in cluster)
        area = max(1, (x2 - x1) * (y2 - y1))
        page_area = max(1, image_width * image_height)
        if area > page_area * 0.45:
            return []
        labels = [block.text for block in cluster[:8] if block.text.strip()]
        if not labels:
            return []
        return [{"bbox": [x1, y1, x2, y2], "confidence": round(min(0.95, 0.45 + (len(labels) * 0.05)), 2), "labels": labels}]

    def _cleanup_text(self, text: str, requested_language: str | None = None) -> tuple[str, list[dict[str, Any]]]:
        result = self.postprocessor.cleanup_text(text, requested_language, mode="page")
        return result.text, result.corrections

    def _should_run_region_recovery(self, best_primary: OCRVariantResult, requested_language: str | None, source_kind: str) -> bool:
        requested = str(requested_language or "").strip().lower()
        if source_kind not in self.ANSWER_SHEET_SOURCE_KINDS:
            return False
        return requested in {"ta", "hi", "mixed"}

    def _should_run_vision_assist(
        self,
        best_run: OCRVariantResult,
        merged_blocks: list[OCRBlock],
        image_width: int,
        image_height: int,
        diagram_regions: list[dict[str, Any]],
    ) -> bool:
        if not self.settings.ocr_vision_enabled:
            return False
        if self.settings.ocr_vision_provider.lower() != "ollama":
            return False
        text = (best_run.projected_text or best_run.text or "").strip()
        coverage = self._page_text_coverage(merged_blocks, image_width, image_height)
        return bool(
            diagram_regions
            or self._looks_math_science_like(text)
            or coverage < 0.14
            or len(text) < 180
        )

    def _run_vision_assist(self, image_path: Path, language: str | None, existing_text: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        try:
            payload = asyncio.run(self.vision_assist.analyze_page(image_path=image_path, language=language, existing_text=existing_text))
        except Exception as exc:
            return [], {"used": False, "error": str(exc)}
        regions = payload.get("regions") if isinstance(payload, dict) else []
        if not isinstance(regions, list):
            return [], {"used": False, "error": "Invalid response"}
        accepted = [self._sanitize_vision_region(region) for region in regions]
        cleaned = [region for region in accepted if region is not None]
        return cleaned, {"used": bool(cleaned), "region_count": len(cleaned), "ignored_count": max(len(regions) - len(cleaned), 0)}

    def _sanitize_vision_region(self, region: Any) -> dict[str, Any] | None:
        if not isinstance(region, dict):
            return None
        text = str(region.get("text") or "").strip()
        bbox = self._bbox(region.get("bbox"))
        if not text or not self._valid_bbox(bbox):
            return None
        region_type = str(region.get("region_type") or "unknown").strip().lower() or "unknown"
        confidence = float(region.get("confidence") or 0.65)
        return {
            "region_type": region_type,
            "text": text,
            "bbox": bbox,
            "confidence": max(0.0, min(confidence, 1.0)),
            "equation_like": bool(region.get("equation_like")),
            "diagram_label": bool(region.get("diagram_label")),
        }

    def _vision_regions_to_blocks(self, regions: list[dict[str, Any]]) -> list[OCRBlock]:
        blocks: list[OCRBlock] = []
        for index, region in enumerate(regions, start=1):
            kind = str(region.get("region_type") or "unknown")
            if region.get("equation_like"):
                kind = "equation"
            elif region.get("diagram_label"):
                kind = "diagram_label"
            blocks.append(
                OCRBlock(
                    text=str(region["text"]),
                    confidence=float(region.get("confidence") or 0.65),
                    bbox=[float(value) for value in region["bbox"]],
                    reading_order=index,
                    kind=kind,
                )
            )
        return blocks

    def _page_text_coverage(self, blocks: list[OCRBlock], image_width: int, image_height: int) -> float:
        if not blocks or image_width <= 0 or image_height <= 0:
            return 0.0
        total_area = 0.0
        for block in blocks:
            if not self._valid_bbox(block.bbox):
                continue
            total_area += max(0.0, (block.bbox[2] - block.bbox[0]) * (block.bbox[3] - block.bbox[1]))
        return min(1.0, total_area / max(float(image_width * image_height), 1.0))

    def _looks_math_science_like(self, text: str) -> bool:
        content = str(text or "")
        if not content.strip():
            return False
        return bool(
            re.search(r"[=+\-×÷√∑∫∆π^<>/]", content)
            or re.search(r"\b(?:diagram|figure|formula|equation|graph|table)\b", content, re.IGNORECASE)
        )

    def _top_region_candidate_runs(self, runs: list[OCRVariantResult]) -> list[OCRVariantResult]:
        candidates = [
            run for run in runs
            if run.stage == "primary" and run.method in {"original", "notebook_enhanced", "notebook_binary", "line_softened"}
        ]
        ordered = sorted(candidates, key=self._variant_score, reverse=True)
        return ordered[:2]

    def _generate_region_crops(self, image: np.ndarray) -> list[tuple[str, list[int], np.ndarray]]:
        height, width = image.shape[:2]
        regions = [
            ("top_half", [0, 0, width, max(1, int(height * 0.58))]),
            ("middle_band", [0, max(0, int(height * 0.18)), width, min(height, int(height * 0.82))]),
            ("bottom_half", [0, max(0, int(height * 0.42)), width, height]),
            ("left_column", [0, 0, max(1, int(width * 0.62)), height]),
            ("right_column", [max(0, int(width * 0.38)), 0, width, height]),
        ]
        return [
            (name, box, image[box[1]:box[3], box[0]:box[2]].copy())
            for name, box in regions
            if box[3] - box[1] >= 16 and box[2] - box[0] >= 16
        ]

    def _save_variant_region_image(self, original_path: Path, page_number: int, method: str, region_name: str, image: np.ndarray) -> Path:
        out = self.settings.processed_dir / f"{original_path.stem}_page_{page_number}_{method}_{region_name}.png"
        cv2.imwrite(str(out), image)
        return out

    def _offset_blocks(self, blocks: list[OCRBlock], region_box: list[int]) -> None:
        x_off, y_off = region_box[0], region_box[1]
        for block in blocks:
            if len(block.bbox) >= 4:
                block.bbox = [block.bbox[0] + x_off, block.bbox[1] + y_off, block.bbox[2] + x_off, block.bbox[3] + y_off]

    def _offset_structured_page(self, page: OCRStructuredPage, region_box: list[int]) -> None:
        x_off, y_off = region_box[0], region_box[1]
        for line in page.lines:
            if len(line.bbox) >= 4:
                line.bbox = [line.bbox[0] + x_off, line.bbox[1] + y_off, line.bbox[2] + x_off, line.bbox[3] + y_off]
        for word in page.words:
            if len(word.bbox) >= 4:
                word.bbox = [word.bbox[0] + x_off, word.bbox[1] + y_off, word.bbox[2] + x_off, word.bbox[3] + y_off]

    def _merge_page_blocks(
        self,
        base_run: OCRVariantResult,
        region_runs: list[OCRVariantResult],
        image_width: int,
        image_height: int,
    ) -> tuple[list[OCRBlock], dict[str, Any], dict[str, Any]]:
        candidate_blocks = [block for block in base_run.blocks if self._valid_bbox(block.bbox) and block.text.strip()]
        for run in region_runs:
            candidate_blocks.extend(block for block in run.blocks if self._valid_bbox(block.bbox) and block.text.strip())
        if not candidate_blocks:
            return [], {"candidate_count": 0, "retained_count": 0, "deduped_count": 0, "invalid_candidate_count": 0}, {"regions_considered": [], "regions_used": []}
        row_centers = self._estimate_notebook_rows(candidate_blocks)
        retained: list[OCRBlock] = []
        duplicate_count = 0
        for block in sorted(candidate_blocks, key=lambda item: (item.bbox[1] if len(item.bbox) >= 4 else 0, item.bbox[0] if item.bbox else 0, -len(item.text))):
            match_index = next((index for index, kept in enumerate(retained) if self._blocks_are_duplicates(kept, block)), None)
            if match_index is None:
                retained.append(block)
                continue
            duplicate_count += 1
            retained[match_index] = self._better_block(retained[match_index], block, row_centers)
        retained.sort(key=lambda item: (self._nearest_row_center(item, row_centers), item.bbox[0] if item.bbox else 0))
        for index, block in enumerate(retained, start=1):
            block.reading_order = index
        region_hits: dict[str, int] = {}
        for run in region_runs:
            region_hits[run.region_name or "unknown"] = region_hits.get(run.region_name or "unknown", 0) + len(run.blocks)
        diagnostics = {
            "candidate_count": len(candidate_blocks),
            "retained_count": len(retained),
            "deduped_count": duplicate_count,
            "row_count": len(row_centers),
            "base_variant": base_run.method,
            "invalid_candidate_count": (len(base_run.blocks) + sum(len(run.blocks) for run in region_runs)) - len(candidate_blocks),
        }
        region_coverage = {
            "regions_considered": [run.region_name for run in region_runs if run.region_name],
            "regions_used": sorted(region_hits),
            "region_block_counts": region_hits,
            "page_dimensions": {"width": image_width, "height": image_height},
        }
        return retained, diagnostics, region_coverage

    def _merge_assist_blocks(self, existing_blocks: list[OCRBlock], assist_blocks: list[OCRBlock]) -> list[OCRBlock]:
        candidate_blocks = [block for block in [*existing_blocks, *assist_blocks] if self._valid_bbox(block.bbox) and block.text.strip()]
        row_centers = self._estimate_notebook_rows(candidate_blocks)
        retained: list[OCRBlock] = []
        for block in sorted(candidate_blocks, key=lambda item: (item.bbox[1], item.bbox[0], -len(item.text))):
            match_index = next((index for index, kept in enumerate(retained) if self._blocks_are_duplicates(kept, block)), None)
            if match_index is None:
                retained.append(block)
            else:
                retained[match_index] = self._better_block(retained[match_index], block, row_centers)
        retained.sort(key=lambda item: (self._nearest_row_center(item, row_centers), item.bbox[0] if item.bbox else 0))
        for index, block in enumerate(retained, start=1):
            block.reading_order = index
        return retained

    def _blocks_are_duplicates(self, left: OCRBlock, right: OCRBlock) -> bool:
        if len(left.bbox) < 4 or len(right.bbox) < 4:
            return False
        iou = self._bbox_iou(left.bbox, right.bbox)
        close_centers = self._bbox_center_distance(left.bbox, right.bbox) <= max(self._bbox_height(left.bbox), self._bbox_height(right.bbox)) * 1.2
        similar_text = SequenceMatcher(None, left.text.strip().lower(), right.text.strip().lower()).ratio() >= 0.62
        return iou >= 0.35 or (close_centers and similar_text)

    def _better_block(self, left: OCRBlock, right: OCRBlock, row_centers: list[float]) -> OCRBlock:
        def score(block: OCRBlock) -> tuple[float, float, float, float]:
            lexical = self._lexical_metrics(block.text)[0]
            row_alignment = -abs((((block.bbox[1] + block.bbox[3]) / 2.0) if len(block.bbox) >= 4 else 0.0) - self._nearest_row_center(block, row_centers))
            return (
                float(self._looks_script_bearing(block.text)),
                lexical,
                block.confidence,
                row_alignment,
            )
        return max((left, right), key=score)

    def _bbox_iou(self, left: list[float], right: list[float]) -> float:
        x1 = max(left[0], right[0])
        y1 = max(left[1], right[1])
        x2 = min(left[2], right[2])
        y2 = min(left[3], right[3])
        if x2 <= x1 or y2 <= y1:
            return 0.0
        inter = (x2 - x1) * (y2 - y1)
        left_area = max(1.0, (left[2] - left[0]) * (left[3] - left[1]))
        right_area = max(1.0, (right[2] - right[0]) * (right[3] - right[1]))
        return inter / max(left_area + right_area - inter, 1.0)

    def _bbox_center_distance(self, left: list[float], right: list[float]) -> float:
        left_cx = (left[0] + left[2]) / 2.0
        left_cy = (left[1] + left[3]) / 2.0
        right_cx = (right[0] + right[2]) / 2.0
        right_cy = (right[1] + right[3]) / 2.0
        return math.hypot(left_cx - right_cx, left_cy - right_cy)

    def _bbox_height(self, bbox: list[float]) -> float:
        return max(1.0, bbox[3] - bbox[1]) if len(bbox) >= 4 else 1.0

    def _estimate_notebook_rows(self, blocks: list[OCRBlock]) -> list[float]:
        centers = sorted((((block.bbox[1] + block.bbox[3]) / 2.0), self._bbox_height(block.bbox)) for block in blocks if len(block.bbox) >= 4)
        if not centers:
            return []
        clusters: list[list[float]] = [[centers[0][0]]]
        median_height = sorted(height for _, height in centers)[len(centers) // 2]
        threshold = max(10.0, median_height * 0.9)
        for center, _height in centers[1:]:
            if abs(center - (sum(clusters[-1]) / len(clusters[-1]))) <= threshold:
                clusters[-1].append(center)
            else:
                clusters.append([center])
        return [sum(cluster) / len(cluster) for cluster in clusters]

    def _nearest_row_center(self, block: OCRBlock, row_centers: list[float]) -> float:
        center = ((block.bbox[1] + block.bbox[3]) / 2.0) if len(block.bbox) >= 4 else 0.0
        if not row_centers:
            return center
        return min(row_centers, key=lambda row: abs(row - center))

    def _ocr_block_to_dict(self, block: OCRBlock) -> dict[str, Any]:
        return {
            "text": block.text,
            "confidence": float(block.confidence),
            "bbox": [float(value) for value in block.bbox],
            "reading_order": int(block.reading_order),
            "kind": block.kind,
        }

    def _region_run_to_dict(self, run: OCRVariantResult) -> dict[str, Any]:
        return {
            "preprocessing": run.method,
            "stage": run.stage,
            "region_name": run.region_name,
            "region_box": run.region_box,
            "confidence": run.confidence,
            "text_length": len(run.text),
            "detected_language": run.detected_language,
            "layout_metrics": run.layout_metrics,
            "processed_image_path": str(run.image_path),
            "duration_ms": run.duration_ms,
        }

    def _should_fallback_from_merged_blocks(
        self,
        merged_blocks: list[OCRBlock],
        reconstructed_lines: list[dict[str, Any]],
        base_blocks: list[OCRBlock],
    ) -> bool:
        if not merged_blocks or not reconstructed_lines:
            return bool(base_blocks)
        if len(merged_blocks) < 20:
            return False
        line_count = len(reconstructed_lines)
        if line_count <= max(4, len(merged_blocks) // 12):
            return True
        avg_line_length = sum(len(str(line.get("text") or "")) for line in reconstructed_lines) / max(line_count, 1)
        return avg_line_length > 120 and len(base_blocks) >= max(6, line_count)

    def _reconstruct_lines(self, blocks: list[OCRBlock], image_width: int = 0, row_centers: list[float] | None = None) -> list[dict[str, Any]]:
        if not blocks:
            return []
        ordered = sorted(blocks, key=lambda block: (self._row_bucket(block.bbox), block.bbox[1] if len(block.bbox) > 1 else 0, block.bbox[0] if block.bbox else 0))
        groups: list[dict[str, Any]] = []
        for block in ordered:
            if not block.text.strip():
                continue
            block_height = max(1.0, (block.bbox[3] - block.bbox[1]) if len(block.bbox) >= 4 else 1.0)
            block_center_y = ((block.bbox[1] + block.bbox[3]) / 2.0) if len(block.bbox) >= 4 else 0.0
            if row_centers:
                nearest = min(row_centers, key=lambda row: abs(row - block_center_y))
                if abs(nearest - block_center_y) <= max(block_height, 12.0):
                    block_center_y = nearest
            matched: dict[str, Any] | None = None
            for group in groups:
                avg_height = max(1.0, float(group["avg_height"]))
                baseline_delta = abs(block_center_y - float(group["center_y"]))
                horizontal_gap = (block.bbox[0] - float(group["bbox"][2])) if len(block.bbox) >= 4 else 0.0
                overlaps_horizontally = len(block.bbox) >= 4 and block.bbox[0] <= float(group["bbox"][2]) + (avg_height * 0.6)
                if baseline_delta <= max(avg_height * 0.7, block_height * 0.7) and horizontal_gap <= max(avg_height * 3.2, 48.0) and overlaps_horizontally:
                    matched = group
                    break
            if matched is None:
                groups.append(
                    {
                        "blocks": [block],
                        "bbox": list(block.bbox),
                        "center_y": block_center_y,
                        "avg_height": block_height,
                    }
                )
                continue
            matched["blocks"].append(block)
            matched["bbox"] = [
                min(float(matched["bbox"][0]), float(block.bbox[0])),
                min(float(matched["bbox"][1]), float(block.bbox[1])),
                max(float(matched["bbox"][2]), float(block.bbox[2])),
                max(float(matched["bbox"][3]), float(block.bbox[3])),
            ]
            matched["center_y"] = sum((((item.bbox[1] + item.bbox[3]) / 2.0) if len(item.bbox) >= 4 else 0.0) for item in matched["blocks"]) / len(matched["blocks"])
            matched["avg_height"] = sum(max(1.0, (item.bbox[3] - item.bbox[1]) if len(item.bbox) >= 4 else 1.0) for item in matched["blocks"]) / len(matched["blocks"])

        groups.sort(key=lambda group: (group["bbox"][1], group["bbox"][0]))
        reconstructed: list[dict[str, Any]] = []
        for index, group in enumerate(groups, start=1):
            line_blocks = sorted(group["blocks"], key=lambda item: (item.bbox[0] if item.bbox else 0, item.reading_order))
            text_parts: list[str] = []
            previous: OCRBlock | None = None
            for block in line_blocks:
                if previous is not None and len(previous.bbox) >= 4 and len(block.bbox) >= 4:
                    prev_height = max(1.0, previous.bbox[3] - previous.bbox[1])
                    gap = block.bbox[0] - previous.bbox[2]
                    if gap > max(prev_height * 0.2, 4.0):
                        text_parts.append(" ")
                text_parts.append(block.text.strip())
                previous = block
            reconstructed.append(
                {
                    "id": index,
                    "text": "".join(text_parts).strip(),
                    "bbox": [float(value) for value in group["bbox"]],
                    "confidence": sum(block.confidence for block in line_blocks) / len(line_blocks),
                    "reading_order": index,
                    "source_block_orders": [block.reading_order for block in line_blocks],
                    "writing_direction": "ltr",
                    "left_edge": float(group["bbox"][0]),
                    "right_edge": float(group["bbox"][2]),
                    "width_ratio": (float(group["bbox"][2]) - float(group["bbox"][0])) / max(image_width, 1),
                    "avg_height": sum(max(1.0, (item.bbox[3] - item.bbox[1]) if len(item.bbox) >= 4 else 1.0) for item in line_blocks) / len(line_blocks),
                    "baseline_center": sum((((item.bbox[1] + item.bbox[3]) / 2.0) if len(item.bbox) >= 4 else 0.0) for item in line_blocks) / len(line_blocks),
                    "indent_level": float(group["bbox"][0]),
                }
            )
        return reconstructed

    def _reconstruct_layout(self, reconstructed_lines: list[dict[str, Any]], page_number: int) -> LayoutPage:
        lines = [
            LayoutLine(
                id=int(line.get("id") or index),
                text=str(line.get("text") or ""),
                confidence=float(line.get("confidence") or 0.0),
                bbox=[float(value) for value in (line.get("bbox") or [0.0, 0.0, 0.0, 0.0])],
                reading_order=int(line.get("reading_order") or index),
                source_block_orders=[int(value) for value in (line.get("source_block_orders") or [])],
                writing_direction=str(line.get("writing_direction") or "ltr"),
                left_edge=float(line.get("left_edge") or 0.0),
                right_edge=float(line.get("right_edge") or 0.0),
                width_ratio=float(line.get("width_ratio") or 0.0),
                avg_height=float(line.get("avg_height") or 0.0),
                baseline_center=float(line.get("baseline_center") or 0.0),
                indent_level=float(line.get("indent_level") or 0.0),
            )
            for index, line in enumerate(reconstructed_lines, start=1)
            if str(line.get("text") or "").strip()
        ]
        blocks: list[LayoutBlock] = []
        current: list[LayoutLine] = []
        for line in lines:
            if not current:
                current = [line]
                continue
            previous = current[-1]
            gap = max(0.0, line.bbox[1] - previous.bbox[3])
            left_delta = abs(line.left_edge - previous.left_edge)
            width_delta = abs(line.width_ratio - previous.width_ratio)
            script_changed = self.engine.reroute_line_languages([previous.text, line.text], None)
            previous_script = script_changed.get(1, "unknown")
            current_script = script_changed.get(2, "unknown")
            current_is_marker = self._line_starts_list_item(line.text) or self._line_starts_answer(line.text) or self._line_starts_section_marker(line.text)
            previous_is_marker = self._line_starts_list_item(previous.text) or self._line_starts_answer(previous.text) or self._line_starts_section_marker(previous.text)
            wrapped_under_marker = previous_is_marker and not current_is_marker and gap <= max(previous.avg_height * 1.15, 18.0) and left_delta <= max(previous.avg_height * 4.5, 68.0)
            starts_new = (
                (current_is_marker and not wrapped_under_marker)
                or gap > max(previous.avg_height * 1.3, 18.0)
                or left_delta > max(previous.avg_height * 2.2, 30.0)
                or width_delta > 0.25
                or (previous_script != current_script and previous_script != "unknown" and current_script != "unknown")
            )
            if starts_new:
                blocks.append(self._make_layout_block(len(blocks) + 1, current))
                current = [line]
            else:
                current.append(line)
        if current:
            blocks.append(self._make_layout_block(len(blocks) + 1, current))
        return LayoutPage(page_number=page_number, lines=lines, blocks=blocks, reading_order=[block.id for block in blocks])

    def _classify_layout_blocks(self, page: LayoutPage) -> LayoutPage:
        classified: list[LayoutBlock] = []
        for block in page.blocks:
            lines = [line for line in page.lines if line.id in block.line_ids]
            text = block.reconstructed_text.strip()
            metadata = dict(block.metadata)
            if not text:
                block_type = "unknown"
            elif self._line_starts_section_marker(lines[0].text) or self._line_looks_heading(lines):
                block_type = "heading"
            elif self._line_starts_answer(lines[0].text):
                block_type = "answer"
                answer_number = self._extract_leading_answer_number(lines[0].text)
                if answer_number:
                    metadata["answer_number"] = answer_number
                    metadata["anchor_detected"] = True
            elif self._line_starts_list_item(lines[0].text):
                block_type = "list"
                metadata["marker_style"] = self._list_marker_style(lines[0].text)
                metadata["item_count"] = 1
                metadata["item_line_ids"] = [line.id for line in lines]
            elif len(lines) >= 1:
                block_type = "paragraph"
            else:
                block_type = "unknown"
            classified.append(
                LayoutBlock(
                    id=block.id,
                    bbox=block.bbox,
                    confidence=block.confidence,
                    block_type=block_type,
                    line_ids=block.line_ids,
                    reconstructed_text=block.reconstructed_text,
                    reading_order=block.reading_order,
                    metadata=metadata,
                )
            )
        page.blocks = classified
        page.reading_order = [block.id for block in classified]
        return page

    def _project_layout_text(self, blocks: list[LayoutBlock]) -> str:
        parts: list[str] = []
        for block in sorted(blocks, key=lambda item: item.reading_order):
            text = block.reconstructed_text.strip()
            if not text:
                continue
            parts.append(text)
        return "\n\n".join(parts).strip()

    def _make_layout_block(self, block_id: int, lines: list[LayoutLine]) -> LayoutBlock:
        bbox = [
            min(line.bbox[0] for line in lines),
            min(line.bbox[1] for line in lines),
            max(line.bbox[2] for line in lines),
            max(line.bbox[3] for line in lines),
        ]
        return LayoutBlock(
            id=block_id,
            bbox=bbox,
            confidence=sum(line.confidence for line in lines) / max(len(lines), 1),
            block_type="unknown",
            line_ids=[line.id for line in lines],
            reconstructed_text="\n".join(line.text.strip() for line in lines if line.text.strip()).strip(),
            reading_order=block_id,
            metadata={},
        )

    def _layout_block_to_dict(self, block: LayoutBlock) -> dict[str, Any]:
        return {
            "id": block.id,
            "bbox": [float(value) for value in block.bbox],
            "confidence": float(block.confidence),
            "block_type": block.block_type,
            "line_ids": block.line_ids,
            "reconstructed_text": block.reconstructed_text,
            "reading_order": block.reading_order,
            "metadata": block.metadata,
        }

    def _layout_metrics_from_page(self, page: LayoutPage) -> dict[str, Any]:
        line_count = len(page.lines)
        block_count = len(page.blocks)
        retained_char_count = sum(len(line.text.strip()) for line in page.lines)
        paragraph_blocks = [block for block in page.blocks if block.block_type == "paragraph"]
        answer_blocks = [block for block in page.blocks if block.block_type == "answer"]
        list_blocks = [block for block in page.blocks if block.block_type == "list"]
        orphan_lines = sum(1 for block in page.blocks if len(block.line_ids) == 1 and block.block_type == "unknown")
        multiline_blocks = sum(1 for block in page.blocks if len(block.line_ids) > 1)
        continuity = min(1.0, ((multiline_blocks + max(block_count - orphan_lines, 0)) / max(line_count, 1)))
        paragraph_quality = min(1.0, (sum(len(block.line_ids) for block in paragraph_blocks) / max(line_count, 1)))
        language_quality = min(1.0, sum(1 for line in page.lines if len(line.text.strip()) > 1) / max(line_count, 1))
        anchor_quality = min(1.0, (len(answer_blocks) + len(list_blocks) * 0.5) / max(block_count, 1))
        page_coverage = min(1.0, ((min(line_count, 18) / 18) * 0.6) + ((min(retained_char_count, 900) / 900) * 0.4))
        list_like_density = min(1.0, len(list_blocks) / max(block_count, 1))
        return {
            "line_count": line_count,
            "block_count": block_count,
            "retained_char_count": retained_char_count,
            "orphan_line_count": orphan_lines,
            "paragraph_block_count": len(paragraph_blocks),
            "list_block_count": len(list_blocks),
            "answer_block_count": len(answer_blocks),
            "multiline_block_count": multiline_blocks,
            "layout_continuity_score": continuity,
            "paragraph_quality_score": paragraph_quality,
            "page_coverage_score": page_coverage,
            "list_density_score": list_like_density,
            "language_script_score": language_quality,
            "anchor_quality_score": anchor_quality,
            "layout_reading_order": page.reading_order,
        }

    def _looks_script_bearing(self, text: str) -> bool:
        content = str(text or "").strip()
        if not content:
            return False
        return any(
            char.isalpha() or ("\u0900" <= char <= "\u097F") or ("\u0B80" <= char <= "\u0BFF")
            for char in content
        )

    def _line_starts_list_item(self, text: str) -> bool:
        return bool(re.match(r"^\s*(?:[-•*]|\d+[.)]|\([ivxlcdmIVXLCDM]+\)|[A-Z][)])\s+", text or ""))

    def _line_starts_answer(self, text: str) -> bool:
        return bool(re.match(r"^\s*(?:Q(?:uestion)?\.?\s*\d+|(?:MCQ|VSA|SA|LA)\s*[-–]\s*\d+|\d+[.)])\s*", text or "", re.IGNORECASE))

    def _line_starts_section_marker(self, text: str) -> bool:
        stripped = (text or "").strip()
        return bool(
            re.match(r"^(?:grade\s*:|class\s*:|\d+\s*mark(?:s)?\s*/?\s*q(?:uestion)?|tamil\s+worksheet)", stripped, re.IGNORECASE)
            or re.search(r"\(\s*\d+\s*x\s*\d+\s*=\s*\d+\s*\)", stripped, re.IGNORECASE)
        )

    def _line_looks_heading(self, lines: list[LayoutLine]) -> bool:
        if not lines:
            return False
        first = lines[0]
        text = first.text.strip()
        if not text:
            return False
        if self._line_starts_list_item(text) or self._line_starts_answer(text):
            return False
        if len(lines) == 1 and len(text) <= 64 and not text.endswith((".", ",", ";", ":")):
            return True
        return self._line_starts_section_marker(text)

    def _extract_leading_answer_number(self, text: str) -> str | None:
        match = re.match(r"^\s*(?:Q(?:uestion)?\.?\s*)?(\d+)", text or "", re.IGNORECASE)
        return match.group(1) if match else None

    def _list_marker_style(self, text: str) -> str:
        stripped = (text or "").strip()
        for pattern, label in (
            (r"^[-•*]\s+", "bullet"),
            (r"^\d+[.)]\s+", "numeric"),
            (r"^\([ivxlcdmIVXLCDM]+\)\s+", "roman"),
            (r"^[A-Z][)]\s+", "alpha"),
        ):
            if re.match(pattern, stripped):
                return label
        return "unknown"

    def _with_reconstructed_lines(self, page: OCRStructuredPage, reconstructed_lines: list[dict[str, Any]]) -> OCRStructuredPage:
        if not reconstructed_lines:
            return page
        page.lines = [
            OCRStructuredLine(
                id=int(line.get("id") or index),
                text=str(line.get("text") or ""),
                confidence=float(line.get("confidence") or 0.0),
                bbox=[float(value) for value in (line.get("bbox") or [0.0, 0.0, 0.0, 0.0])],
                words=[],
            )
            for index, line in enumerate(reconstructed_lines, start=1)
        ]
        return page

    def _save_variant_image(self, original_path: Path, page_number: int, method: str, image: np.ndarray) -> Path:
        out = self.settings.processed_dir / f"{original_path.stem}_page_{page_number}_{method}.png"
        cv2.imwrite(str(out), image)
        return out

    def _parse_blocks(self, raw: Any) -> list[OCRBlock]:
        blocks: list[OCRBlock] = []
        for line in self._iter_lines(raw):
            text = str(line.get("text", "")).strip()
            if not text:
                continue
            bbox = self._bbox(line.get("bbox"))
            if not self._valid_bbox(bbox):
                continue
            blocks.append(
                OCRBlock(
                    text=text,
                    confidence=float(line.get("confidence", 0.0)),
                    bbox=bbox,
                    reading_order=len(blocks) + 1,
                    kind=line.get("kind", "text"),
                )
            )
        return blocks

    def _iter_lines(self, raw: Any) -> list[dict[str, Any]]:
        if isinstance(raw, dict):
            if "rec_texts" in raw:
                texts = raw.get("rec_texts") or []
                scores = raw.get("rec_scores") or []
                boxes = self._first_present(raw.get("rec_boxes"), raw.get("dt_polys"), [])
                return [
                    {
                        "text": text,
                        "confidence": scores[index] if index < len(scores) else 0.0,
                        "bbox": self._bbox(boxes[index]) if index < len(boxes) else [0, 0, 0, 0],
                    }
                    for index, text in enumerate(texts)
                ]
            return [item for value in raw.values() for item in self._iter_lines(value)]
        if isinstance(raw, list):
            lines: list[dict[str, Any]] = []
            for item in raw:
                if isinstance(item, list) and len(item) >= 2 and isinstance(item[1], (tuple, list)):
                    lines.append({"text": item[1][0], "confidence": item[1][1], "bbox": self._bbox(item[0])})
                else:
                    lines.extend(self._iter_lines(item))
            return lines
        return []

    def _first_present(self, *values: Any) -> Any:
        for value in values:
            if value is None:
                continue
            try:
                if len(value) == 0:  # type: ignore[arg-type]
                    continue
            except TypeError:
                return value
            return value
        return []

    def _bbox(self, polygon: Any) -> list[float]:
        try:
            bbox = self._normalize_bbox(polygon)
            return bbox if self._valid_bbox(bbox) else [0.0, 0.0, 0.0, 0.0]
        except Exception:
            return [0.0, 0.0, 0.0, 0.0]

    def _normalize_bbox(self, polygon: Any) -> list[float]:
        if polygon is None:
            return [0.0, 0.0, 0.0, 0.0]
        if isinstance(polygon, dict):
            for key in ("bbox", "box", "points", "poly", "polygon", "dt_polys", "rec_boxes"):
                if key in polygon:
                    return self._normalize_bbox(polygon[key])
            x1 = polygon.get("x1")
            y1 = polygon.get("y1")
            x2 = polygon.get("x2")
            y2 = polygon.get("y2")
            if all(isinstance(value, (int, float)) for value in (x1, y1, x2, y2)):
                return self._normalize_bbox([x1, y1, x2, y2])
        if isinstance(polygon, (list, tuple)):
            if len(polygon) == 1:
                return self._normalize_bbox(polygon[0])
            if len(polygon) == 4 and all(isinstance(value, (int, float)) for value in polygon):
                x1, y1, x2, y2 = (float(value) for value in polygon)
                return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
            if len(polygon) == 8 and all(isinstance(value, (int, float)) for value in polygon):
                xs = [float(polygon[index]) for index in range(0, 8, 2)]
                ys = [float(polygon[index]) for index in range(1, 8, 2)]
                return [min(xs), min(ys), max(xs), max(ys)]
            xs = [float(point[0]) for point in polygon]
            ys = [float(point[1]) for point in polygon]
            return [min(xs), min(ys), max(xs), max(ys)]
        return [0.0, 0.0, 0.0, 0.0]

    def _valid_bbox(self, bbox: list[float]) -> bool:
        if len(bbox) < 4:
            return False
        return bbox[2] > bbox[0] and bbox[3] > bbox[1]

    def _row_bucket(self, bbox: list[float]) -> int:
        return int((bbox[1] if len(bbox) > 1 else 0) // 16)

    def _detect_orientation(self, raw: Any) -> int:
        text = str(raw).lower()
        for angle in (90, 180, 270):
            if f"{angle}" in text and "angle" in text:
                return angle
        return 0

    def _extract_tables(self, raw: Any) -> list[dict[str, Any]]:
        if isinstance(raw, dict):
            tables = raw.get("tables") or raw.get("table_res_list") or []
            return tables if isinstance(tables, list) else []
        return []

    def _pdf2image_paths(self, file_path: Path, dpi: int, source_kind: str) -> list[Path]:
        try:
            from pdf2image import convert_from_path
        except Exception as exc:
            raise RuntimeError("pdf2image is required for PDF uploads.") from exc
        pages = convert_from_path(str(file_path), dpi=dpi)
        return self._save_pdf_pages(file_path, pages, source_kind)

    def _pymupdf_paths(self, file_path: Path, dpi: int, source_kind: str) -> list[Path]:
        try:
            import fitz
        except Exception as exc:
            raise RuntimeError("PyMuPDF is required for PDF fallback.") from exc
        document = fitz.open(file_path)
        try:
            scale = dpi / 72
            paths: list[Path] = []
            for index, page in enumerate(document, start=1):
                if source_kind == "submission" and index > self.settings.submission_ocr_max_pages:
                    break
                pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
                out = self.settings.processed_dir / f"{file_path.stem}_page_{index}.png"
                pix.save(out)
                paths.append(out)
            return paths
        finally:
            document.close()

    def _save_pdf_pages(self, file_path: Path, pages: list[Any], source_kind: str) -> list[Path]:
        paths: list[Path] = []
        for index, page in enumerate(pages, start=1):
            if source_kind == "submission" and index > self.settings.submission_ocr_max_pages:
                break
            out = self.settings.processed_dir / f"{file_path.stem}_page_{index}.png"
            page.save(out)
            paths.append(out)
        return paths

    def _looks_like_poppler_error(self, exc: Exception) -> bool:
        message = str(exc).lower()
        return "poppler" in message or "pdfinfo" in message or "unable to get page count" in message
