from __future__ import annotations

from typing import Any


class VisionOCR:
    def build_primitives(
        self,
        *,
        full_text: str,
        raw_confidence: float | None = None,
        reading_order_confidence: float | None = None,
        script: str | None = None,
    ) -> dict[str, Any]:
        lines = []
        for index, line in enumerate(full_text.splitlines(), start=1):
            lines.append(
                {
                    "id": f"line_{index}",
                    "text": line,
                    "confidence": raw_confidence,
                    "reading_order": index,
                    "script": script or "unknown",
                }
            )
        return {
            "lines": lines,
            "confidence": raw_confidence,
            "reading_order_confidence": reading_order_confidence,
            "script": script or "unknown",
        }
