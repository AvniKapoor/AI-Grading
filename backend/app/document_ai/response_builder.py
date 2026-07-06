from __future__ import annotations

from typing import Any

from app.document_ai.models import CanonicalDocumentExtraction


class ResponseBuilder:
    def build(
        self,
        extraction: CanonicalDocumentExtraction,
        *,
        image_preparation: dict[str, Any] | None = None,
        vision_ocr: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = extraction.model_dump(mode="json")
        payload["debug"] = {
            **payload.get("debug", {}),
            "image_preparation": image_preparation or {},
            "vision_ocr": vision_ocr or {},
            "stage_timings": {},
            "visualization": {
                "layout_boxes": [block.model_dump(mode="json") for page in extraction.pages for block in page.blocks],
            },
        }
        return payload
