from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.ocr.diagnostics import get_correlation_id, get_request_type
from app.ocr.language_router import OCRLanguageRouter
from app.ocr.runtime import configure_paddle_runtime, log_paddle_runtime_once

logger = logging.getLogger(__name__)


class PaddleOCREngine:
    """Thin wrapper around PaddleOCR with line-level language routing support."""

    def __init__(self, settings: Settings | None = None, router: OCRLanguageRouter | None = None) -> None:
        configure_paddle_runtime()
        self.settings = settings or get_settings()
        self.router = router or OCRLanguageRouter()
        self._engines: dict[str, Any] = {}

    def engine(self, language: str, mode: str = "document") -> Any:
        cache_key = f"{mode}:{language}"
        if cache_key in self._engines:
            logger.info(
                "paddleocr_engine_cache_hit correlation_id=%s request_type=%s language=%s mode=%s cache_size=%s",
                get_correlation_id(),
                get_request_type(),
                language,
                mode,
                len(self._engines),
            )
            return self._engines[cache_key]
        logger.info(
            "paddleocr_engine_cache_miss correlation_id=%s request_type=%s language=%s mode=%s cache_size=%s",
            get_correlation_id(),
            get_request_type(),
            language,
            mode,
            len(self._engines),
        )
        if cache_key not in self._engines:
            from paddleocr import PaddleOCR

            log_paddle_runtime_once()
            logger.info(
                "paddleocr_init_started correlation_id=%s request_type=%s language=%s mode=%s",
                get_correlation_id(),
                get_request_type(),
                language,
                mode,
            )
            kwargs = self._engine_kwargs(language, mode)
            self._engines[cache_key] = PaddleOCR(**kwargs)
            logger.info(
                "paddleocr_init_completed correlation_id=%s request_type=%s language=%s mode=%s cache_size=%s",
                get_correlation_id(),
                get_request_type(),
                language,
                mode,
                len(self._engines),
            )
        return self._engines[cache_key]

    def run(self, image_path: Path, language: str, mode: str = "document") -> Any:
        engine = self.engine(language, mode=mode)
        try:
            return engine.ocr(str(image_path), cls=True)
        except TypeError:
            return engine.ocr(str(image_path))

    def _engine_kwargs(self, language: str, mode: str) -> dict[str, Any]:
        base = {"lang": language}
        if mode == "answer_sheet":
            return {
                **base,
                "use_doc_orientation_classify": False,
                "use_doc_unwarping": False,
                "use_textline_orientation": False,
                "text_detection_model_name": "PP-OCRv6_medium_det",
                "text_recognition_model_name": self._answer_sheet_recognition_model(language),
            }
        return {
            **base,
            "use_angle_cls": True,
        }

    def _answer_sheet_recognition_model(self, language: str) -> str | None:
        if language == "hi":
            return "devanagari_PP-OCRv5_mobile_rec"
        if language == "ta":
            return "ta_PP-OCRv5_mobile_rec"
        if language == "en":
            return "PP-OCRv6_medium_rec"
        return None

    def reroute_line_languages(self, texts: list[str], requested_language: str | None) -> dict[int, str]:
        return {
            index: self.router.line_language(text, requested_language)
            for index, text in enumerate(texts)
            if text.strip()
        }
