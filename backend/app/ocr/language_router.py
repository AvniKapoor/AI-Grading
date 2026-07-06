from __future__ import annotations

import re
from dataclasses import dataclass

from app.utils.language import detect_language_from_text, normalize_language


_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
_LATIN_RE = re.compile(r"[A-Za-z]")


@dataclass
class LanguageRoute:
    requested_language: str
    detected_language: str
    candidate_languages: list[str]
    script_density: dict[str, float]


class OCRLanguageRouter:
    """Routes OCR recognition and cleanup using lightweight script detection."""

    def build_route(self, text: str, requested_language: str | None = None) -> LanguageRoute:
        requested = normalize_language(requested_language)
        density = self.script_density(text)
        detected = detect_language_from_text(text, requested)
        if requested == "mixed":
            candidates = self._candidates_for_mixed(density)
        elif requested in {"ta", "hi"}:
            candidates = [requested, "en"] if density["latin"] > 0 else [requested]
        else:
            candidates = [detected] if detected != "mixed" else self._candidates_for_mixed(density)
        return LanguageRoute(
            requested_language=requested,
            detected_language=detected,
            candidate_languages=self._dedupe(candidates),
            script_density=density,
        )

    def script_density(self, text: str) -> dict[str, float]:
        content = "".join(char for char in str(text or "") if not char.isspace())
        if not content:
            return {"ta": 0.0, "hi": 0.0, "latin": 0.0}
        total = max(len(content), 1)
        return {
            "ta": len(_TAMIL_RE.findall(content)) / total,
            "hi": len(_DEVANAGARI_RE.findall(content)) / total,
            "latin": len(_LATIN_RE.findall(content)) / total,
        }

    def line_language(self, text: str, requested_language: str | None = None) -> str:
        route = self.build_route(text, requested_language)
        if route.requested_language != "mixed" and route.detected_language != "mixed":
            return route.detected_language
        density = route.script_density
        if route.requested_language == "mixed":
            script_density = {"ta": density["ta"], "hi": density["hi"]}
            dominant_script = max(script_density, key=script_density.get)
            if script_density[dominant_script] > 0:
                return dominant_script
        dominant = max(density, key=density.get)
        return {"ta": "ta", "hi": "hi", "latin": "en"}[dominant]

    def _candidates_for_mixed(self, density: dict[str, float]) -> list[str]:
        ordered = sorted(density.items(), key=lambda item: item[1], reverse=True)
        candidates: list[str] = []
        for key, value in ordered:
            if value <= 0:
                continue
            candidates.append({"ta": "ta", "hi": "hi", "latin": "en"}[key])
        return candidates or ["en", "hi", "ta"]

    def _dedupe(self, values: list[str]) -> list[str]:
        seen: set[str] = set()
        ordered: list[str] = []
        for value in values:
            if value not in seen:
                seen.add(value)
                ordered.append(value)
        return ordered
