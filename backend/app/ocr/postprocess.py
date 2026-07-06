from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from app.llm.client import LLMClient
from app.ocr.language_router import OCRLanguageRouter


LLM_CORRECTION_SYSTEM = (
    "You are an expert multilingual OCR correction assistant specializing in Tamil, Hindi, "
    "and English educational documents."
)

LLM_CORRECTION_USER = """Reconstruct the original handwritten answer from noisy OCR.

Rules:
- Preserve the original language.
- Do not translate.
- Correct only obvious OCR errors.
- Do not improve grammar.
- Do not rewrite the student’s answer.
- Preserve question numbers and answer numbers.
- Preserve line breaks where possible.
- If uncertain, keep the original OCR word.
- If unreadable, write [UNCLEAR].
- Return only corrected text.

OCR:
{{OCR_TEXT}}"""

UNCLEAR_TOKEN = "[UNCLEAR]"


@dataclass
class PostprocessResult:
    text: str
    corrections: list[dict[str, Any]]


class OCRPostProcessor:
    def __init__(self, llm: LLMClient | None = None, router: OCRLanguageRouter | None = None) -> None:
        self.llm = llm or LLMClient()
        self.router = router or OCRLanguageRouter()

    def cleanup_text(self, text: str, requested_language: str | None = None, mode: str = "page") -> PostprocessResult:
        working = unicodedata.normalize("NFC", str(text or ""))
        corrections: list[dict[str, Any]] = []
        route = self.router.build_route(working, requested_language)
        lines = [self._normalize_line(line, route.detected_language, corrections, mode=mode) for line in working.splitlines()]
        lines = self._dedupe_lines(lines, corrections)
        lines = [self._mark_unclear(line, corrections) for line in lines]
        cleaned = "\n".join(line for line in lines if line.strip()).strip()
        return PostprocessResult(text=cleaned, corrections=corrections)

    async def llm_correct(self, text: str) -> str:
        prompt = LLM_CORRECTION_USER.replace("{{OCR_TEXT}}", text)
        payload = await self.llm.json(LLM_CORRECTION_SYSTEM, prompt)
        corrected = payload.get("text") or payload.get("corrected_text") or payload.get("output") or ""
        return str(corrected or text).strip()

    def _normalize_line(self, line: str, language: str, corrections: list[dict[str, Any]], mode: str = "page") -> str:
        original = line
        line = re.sub(r"[ \t]+", " ", line.strip())
        if mode == "answer_block":
            line = self._preserve_numbering(line)
        if language == "ta":
            replacements = {
                "ணா்": "ண்",
                "்்": "்",
                "।।": "।",
            }
        elif language == "hi":
            replacements = {
                "ाा": "ा",
                "िि": "ि",
                "।।": "।",
            }
        else:
            replacements = {}
        for wrong, right in replacements.items():
            if wrong in line:
                corrections.append({"source": "script_fix", "original": wrong, "corrected": right})
                line = line.replace(wrong, right)
        if original != line:
            corrections.append({"source": "normalize_line", "original": original, "corrected": line})
        return line

    def _preserve_numbering(self, line: str) -> str:
        return re.sub(r"^\s*(\d+)\s*[)\].:-]?\s*", lambda m: f"{m.group(1)}. ", line, count=1)

    def _dedupe_lines(self, lines: list[str], corrections: list[dict[str, Any]]) -> list[str]:
        seen: set[str] = set()
        output: list[str] = []
        for line in lines:
            key = line.strip().lower()
            if not key:
                continue
            if key in seen:
                corrections.append({"source": "dedupe", "original": line, "corrected": ""})
                continue
            seen.add(key)
            output.append(line)
        return output

    def _mark_unclear(self, line: str, corrections: list[dict[str, Any]]) -> str:
        stripped = re.sub(r"[0-9A-Za-z\u0900-\u097F\u0B80-\u0BFF\s\.\,\-\:\;\(\)\/]", "", line)
        if stripped and len(stripped) > max(2, len(line) // 3):
            corrected = f"{line} {UNCLEAR_TOKEN}".strip()
            corrections.append({"source": "unclear", "original": line, "corrected": corrected})
            return corrected
        return line
