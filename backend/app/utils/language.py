import re
from typing import Literal

LanguageCode = Literal["en", "hi", "ta", "mixed"]

LANGUAGE_CHOICES: tuple[LanguageCode, ...] = ("en", "hi", "ta", "mixed")
LANGUAGE_LABELS: dict[LanguageCode, str] = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "mixed": "Mixed",
}

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def normalize_language(value: str | None, default: LanguageCode = "en") -> LanguageCode:
    candidate = str(value or "").strip().lower()
    if candidate in {"hindi", "devanagari"}:
        candidate = "hi"
    if candidate in LANGUAGE_CHOICES:
        return candidate  # type: ignore[return-value]
    return default


def paddle_language_candidates(language: str | None) -> list[str]:
    raw = str(language or "").strip().lower()
    if raw in {"hi", "hindi", "devanagari"}:
        return ["hi"]
    normalized = normalize_language(language)
    if normalized == "mixed":
        return ["en"]
    if normalized == "hi":
        return ["hi"]
    if normalized == "ta":
        return ["ta"]
    return ["en"]


def detect_language_from_text(text: str, fallback: str | None = None) -> LanguageCode:
    content = str(text or "")
    devanagari = len(_DEVANAGARI_RE.findall(content))
    tamil = len(_TAMIL_RE.findall(content))
    latin = len(_LATIN_RE.findall(content))
    active = [count > 0 for count in (latin, devanagari, tamil)]
    if sum(active) >= 2:
        return "mixed"
    if tamil > 0:
        return "ta"
    if devanagari > 0:
        return "hi"
    if latin > 0:
        return "en"
    return normalize_language(fallback, "en")
