import json
import logging
import time
from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile

from app.config import Settings, get_settings
from app.ocr.diagnostics import get_correlation_id, get_request_type
from app.services.qwen_ocr_service import QwenOCRService
from app.utils.files import save_upload
from app.utils.language import detect_language_from_text, normalize_language

logger = logging.getLogger(__name__)


class OCRLabService:
    def __init__(self, settings: Settings | None = None, ocr: QwenOCRService | None = None) -> None:
        self.settings = settings or get_settings()
        self.ocr = ocr or QwenOCRService(self.settings)
        self.lab_dir = self.settings.processed_dir / "ocr_lab"
        self.lab_dir.mkdir(parents=True, exist_ok=True)

    async def extract_batch(self, files: list[UploadFile], language: str | None = None, selected_subject: str | None = None) -> dict:
        selected_language = normalize_language(language)
        logger.info(
            "ocr_lab.extract_batch.started correlation_id=%s request_type=%s file_count=%s language=%s",
            get_correlation_id(),
            get_request_type(),
            len(files),
            selected_language,
        )
        runs: list[dict] = []
        for upload in files:
            runs.append(await self._extract_one(upload, selected_language, selected_subject))
        success_count = sum(1 for run in runs if run["status"] == "completed")
        payload = {
            "status": "completed" if success_count == len(runs) else ("failed" if success_count == 0 else "partial_success"),
            "language": selected_language,
            "selected_subject": selected_subject,
            "run_count": len(runs),
            "success_count": success_count,
            "failure_count": len(runs) - success_count,
            "runs": runs,
        }
        logger.info(
            "ocr_lab.extract_batch.completed correlation_id=%s request_type=%s success_count=%s failure_count=%s",
            get_correlation_id(),
            get_request_type(),
            success_count,
            len(runs) - success_count,
        )
        return payload

    async def _extract_one(self, upload: UploadFile, language: str, selected_subject: str | None) -> dict:
        run_id = uuid4().hex
        started = time.perf_counter()
        run_dir = self.lab_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        try:
            logger.info(
                "ocr_lab.file.started correlation_id=%s request_type=%s run_id=%s filename=%s language=%s",
                get_correlation_id(),
                get_request_type(),
                run_id,
                upload.filename,
                language,
            )
            file_path = save_upload(upload, self.settings.upload_dir, self.settings.max_upload_bytes)
            exists = file_path.exists()
            size_bytes = file_path.stat().st_size if exists else 0
            logger.info(
                "ocr_lab.file.saved correlation_id=%s request_type=%s run_id=%s filename=%s saved_path=%s exists=%s size_bytes=%s",
                get_correlation_id(),
                get_request_type(),
                run_id,
                upload.filename,
                str(file_path),
                exists,
                size_bytes,
            )
            if not exists:
                raise RuntimeError(f"Uploaded file was not saved: {file_path}")
            if size_bytes <= 0:
                raise RuntimeError(f"Uploaded file is empty after save: {file_path}")
            image_paths = self._to_images(file_path, run_dir)
            logger.info(
                "ocr_lab.file.images correlation_id=%s request_type=%s run_id=%s file_path=%s image_paths=%s",
                get_correlation_id(),
                get_request_type(),
                run_id,
                str(file_path),
                [str(path) for path in image_paths],
            )
            ocr_result = await self.ocr.extract_pages(
                image_paths,
                language=language,
                debug_context={"run_id": run_id, "filename": upload.filename or file_path.name},
                selected_subject=selected_subject,
            )
            if not ocr_result.full_text.strip():
                raise RuntimeError(
                    f"Qwen OCR returned no extracted text for file {file_path}. "
                    f"Pages processed: {len(ocr_result.pages)}. Model: {self.settings.ocr_vision_model}."
                )
            payload = {
                "run_id": run_id,
                "filename": upload.filename or file_path.name,
                "status": "completed",
                "language": language,
                "selected_subject": selected_subject,
                "detected_language": detect_language_from_text(ocr_result.full_text, language),
                "page_count": len(ocr_result.pages),
                "ocr_confidence": ocr_result.average_confidence,
                "duration_ms": int((time.perf_counter() - started) * 1000),
                "error": None,
                "pages": [self._page_payload(run_id, page, language, selected_subject) for page in ocr_result.pages],
            }
            self._write_manifest(run_dir / "result.json", payload)
            return payload
        except Exception as exc:
            payload = {
                "run_id": run_id,
                "filename": upload.filename or "unknown",
                "status": "failed",
                "language": language,
                "selected_subject": selected_subject,
                "detected_language": None,
                "page_count": 0,
                "ocr_confidence": None,
                "duration_ms": int((time.perf_counter() - started) * 1000),
                "error": str(exc) or "OCR extraction failed.",
                "pages": [],
            }
            self._write_manifest(run_dir / "result.json", payload)
            logger.exception(
                "ocr_lab.file.failed correlation_id=%s request_type=%s run_id=%s filename=%s",
                get_correlation_id(),
                get_request_type(),
                run_id,
                upload.filename,
            )
            return payload

    def _page_payload(self, run_id: str, page, language: str, selected_subject: str | None) -> dict:
        structured_json = page.structured_json
        projected_text = page.projected_text
        return {
            "page": page.page,
            "ocr_text": projected_text,
            "cleaned_text": projected_text,
            "text_length": len(projected_text),
            "average_confidence": page.confidence,
            "preprocessing": self.settings.ocr_vision_model,
            "rotation": 0,
            "selected_variant": self.settings.ocr_vision_model,
            "detected_anchors": [],
            "original_image_path": page.original_image_path,
            "processed_image_path": page.processed_image_path,
            "original_image_url": f"/api/ocr-lab/image/{run_id}?page={page.page}&kind=source",
            "processed_image_url": f"/api/ocr-lab/image/{run_id}?page={page.page}&kind=processed",
            "variants": [{
                "preprocessing": self.settings.ocr_vision_model,
                "confidence": page.confidence,
                "text_length": len(projected_text),
                "selected_language": language,
                "detected_language": page.detected_language,
                "ocr_engine": self.settings.ocr_vision_model,
            }],
            "answer_blocks": [],
            "raw_answer_blocks": [],
            "cleanup_corrections": [],
            "merged_anchors": [],
            "repaired_anchors": [],
            "rejected_anchors": [],
            "reconstructed_lines": [],
            "layout_blocks": [],
            "layout_page": {},
            "projected_raw_text": projected_text,
            "projected_cleaned_text": projected_text,
            "layout_metrics": {},
            "merged_blocks": [],
            "region_runs": [],
            "merge_diagnostics": {},
            "region_coverage": {},
            "vision_assist_used": True,
            "vision_regions": structured_json.get("crop_regions", []),
            "vision_merge_diagnostics": {},
            "timing_breakdown": {},
            "candidate_run_count": 1,
            "fallback_used": False,
            "diagram_regions": structured_json.get("diagrams", []),
            "cleanup_mode": "json_projection",
            "selected_language": language,
            "selected_subject": selected_subject,
            "detected_language": page.detected_language,
            "structured_json": structured_json,
            "questions": structured_json.get("questions", []),
            "answers": structured_json.get("answers", []),
            "tables": structured_json.get("tables", []),
            "equations": structured_json.get("equations", []),
            "chemical_equations": structured_json.get("chemical_equations", []),
            "scientific_notation": structured_json.get("scientific_notation", []),
            "diagrams": structured_json.get("diagrams", []),
            "crop_regions": structured_json.get("crop_regions", []),
            "ocr_engine": self.settings.ocr_vision_model,
        }

    def resolve_image(self, run_id: str, page: int, kind: str) -> Path:
        manifest_path = self.lab_dir / run_id / "result.json"
        if not manifest_path.exists():
            raise FileNotFoundError("OCR lab run not found")
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        page_payload = next((item for item in payload.get("pages", []) if int(item.get("page", 0)) == page), None)
        if page_payload is None:
            raise FileNotFoundError("OCR lab page not found")
        key = "processed_image_path" if kind == "processed" else "original_image_path"
        target = page_payload.get(key)
        if not isinstance(target, str) or not target.strip():
            raise FileNotFoundError("OCR lab image not found")
        path = Path(target)
        if not path.exists():
            raise FileNotFoundError("OCR lab image not found")
        return path

    def _to_images(self, file_path: Path, run_dir: Path) -> list[Path]:
        if file_path.suffix.lower() != ".pdf":
            return [file_path]
        try:
            import fitz
        except Exception as exc:
            raise RuntimeError("PDF OCR Lab support requires PyMuPDF (fitz).") from exc
        document = fitz.open(str(file_path))
        paths: list[Path] = []
        for index, page in enumerate(document, start=1):
            pix = page.get_pixmap(dpi=220)
            out = run_dir / f"{file_path.stem}_page_{index}.png"
            pix.save(str(out))
            logger.info(
                "ocr_lab.pdf.page_rendered source_pdf=%s page=%s output_image=%s exists=%s size_bytes=%s",
                str(file_path),
                index,
                str(out),
                out.exists(),
                out.stat().st_size if out.exists() else 0,
            )
            paths.append(out)
        return paths

    def _write_manifest(self, path: Path, payload: dict) -> None:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
