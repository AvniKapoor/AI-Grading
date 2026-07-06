from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from app.config import Settings, get_settings
from app.llm.client import LLMClient

logger = logging.getLogger(__name__)

VISION_SYSTEM_PROMPT = """You are an OCR vision assistant for scanned science and maths papers.
Return JSON only.

Extract only text regions that the geometry OCR may have missed or misread.
Prefer equations, formulas, diagram labels, figure captions, and short headings.
Do not rewrite the whole page.

JSON schema:
{
  "regions": [
    {
      "region_type": "equation|diagram_label|caption|heading|text|unknown",
      "text": "string",
      "bbox": [x1, y1, x2, y2],
      "confidence": 0.0,
      "equation_like": false,
      "diagram_label": false
    }
  ]
}"""


class OCRVisionAssist:
    def __init__(self, settings: Settings | None = None, llm: LLMClient | None = None) -> None:
        self.settings = settings or get_settings()
        self.llm = llm or LLMClient(self.settings)

    async def analyze_page(
        self,
        image_path: Path,
        language: str | None,
        existing_text: str,
    ) -> dict[str, Any]:
        user_prompt = (
            f"Language hint: {language or 'unknown'}\n"
            "Review this page image and return only missing or corrected OCR regions.\n"
            "Focus on equations, science labels, diagram labels, captions, and short headings.\n"
            "If nothing useful is missing, return {\"regions\": []}.\n"
            f"Existing OCR excerpt:\n{existing_text[:2000]}"
        )
        try:
            payload = await self.llm.image_json(
                system=VISION_SYSTEM_PROMPT,
                user=user_prompt,
                image_path=image_path,
                model=self.settings.ocr_vision_model,
                timeout_seconds=self.settings.ocr_vision_timeout_seconds,
            )
        except Exception as exc:
            logger.warning("ocr.vision_assist_failed image=%s error=%s", image_path, exc)
            return {"regions": [], "error": str(exc)}
        regions = payload.get("regions")
        if not isinstance(regions, list):
            return {"regions": [], "error": "Invalid vision response schema"}
        return {"regions": regions}
