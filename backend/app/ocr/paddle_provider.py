from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.ocr.contracts import OCRLine, OCRPage, OCRProvider, OCRWord
from app.utils.language import paddle_language_candidates

logger = logging.getLogger(__name__)


class PaddleOCRProvider(OCRProvider):
    name = "paddleocr"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._engines: dict[str, Any] = {}

    def extract(self, image_path: Path, page_number: int, language: str | None = None) -> OCRPage:
        best: OCRPage | None = None
        for candidate in paddle_language_candidates(language):
            raw = self._run_ocr(image_path, candidate)
            page = self._parse_page(raw, image_path, page_number)
            if best is None or page.confidence > best.confidence:
                best = page
        if best is None:
            raise RuntimeError("PaddleOCR returned no structured result.")
        return best

    def _engine_instance(self, language: str) -> Any:
        if language not in self._engines:
            try:
                from paddleocr import PaddleOCR
            except Exception as exc:
                raise RuntimeError("PaddleOCR is not installed. Install paddleocr and paddlepaddle.") from exc
            try:
                self._engines[language] = PaddleOCR(use_angle_cls=True, lang=language)
            except Exception as exc:
                logger.exception("paddleocr_provider_init_failed language=%s", language, exc_info=exc)
                if language != "en":
                    logger.warning("paddleocr_provider_init_fallback language=%s fallback=en", language)
                    return self._engine_instance("en")
                raise RuntimeError(f"PaddleOCR initialization failed for language '{language}'.") from exc
        return self._engines[language]

    def _run_ocr(self, image_path: Path, language: str) -> Any:
        engine = self._engine_instance(language)
        try:
            return engine.ocr(str(image_path), cls=True)
        except TypeError:
            return engine.ocr(str(image_path))

    def _parse_page(self, raw: Any, image_path: Path, page_number: int) -> OCRPage:
        import cv2

        image = cv2.imread(str(image_path))
        height, width = image.shape[:2] if image is not None else (0, 0)
        lines: list[OCRLine] = []
        words: list[OCRWord] = []
        for index, item in enumerate(self._iter_lines(raw), start=1):
            text = str(item.get("text") or "").strip()
            if not text:
                continue
            line_words = [
                OCRWord(id=(index * 1000) + word_index, text=token, confidence=float(item.get("confidence") or 0.0), bbox=item.get("bbox") or [0, 0, 0, 0])
                for word_index, token in enumerate(text.split(), start=1)
            ]
            line = OCRLine(
                id=index,
                text=text,
                confidence=float(item.get("confidence") or 0.0),
                bbox=item.get("bbox") or [0, 0, 0, 0],
                words=line_words,
            )
            lines.append(line)
            words.extend(line_words)
        confidence = sum(line.confidence for line in lines) / len(lines) if lines else 0.0
        return OCRPage(
            page_number=page_number,
            width=width,
            height=height,
            rotation=self._detect_orientation(raw),
            confidence=confidence,
            lines=lines,
            words=words,
        )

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

    def _detect_orientation(self, raw: Any) -> int:
        text = str(raw).lower()
        for angle in (90, 180, 270):
            if f"{angle}" in text and "angle" in text:
                return angle
        return 0
