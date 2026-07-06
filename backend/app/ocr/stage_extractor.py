"""
Deterministic extraction stages for the Qwen2.5-VL OCR pipeline.

Stage 2: Structure extraction (headings, questions, answers) from full_text
Stage 3: Equation extraction (equations, chemical_equations, scientific_notation) via regex
Stage 4: Merged fallback — all deterministic, no extra model call needed
"""
from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

# ── Stage 2: Structure extraction ──────────────────────────────────────────

# Patterns for question detection
# Use [^\n]+ to match a single line, not the whole rest of the text
_QUESTION_PATTERNS = [
    re.compile(r"(?:^|\n)\s*(Q\d+)\s*[.)]\s*([^\n]+)", re.MULTILINE),
    re.compile(r"(?:^|\n)\s*(\d+[a-zA-Z]?)\s*[.)]\s*([^\n]+)", re.MULTILINE),
    re.compile(r"(?:^|\n)\s*(Section\s+[A-C])\s*[-–:]?\s*([^\n]+)", re.MULTILINE),
    re.compile(r"(?:^|\n)\s*(Question\s+\d+)\s*[.)]\s*([^\n]+)", re.MULTILINE),
]

# Patterns for answer indicators
_ANSWER_HEADING_PATTERNS = [
    re.compile(r"(?:^|\n)\s*(Q\d+\s+Ans)\s*[.:]?\s*([^\n]+)", re.MULTILINE | re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*(Ans\s*\d+)\s*[.:]?\s*([^\n]+)", re.MULTILINE | re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*(Answer\s+\d+)\s*[.:]?\s*([^\n]+)", re.MULTILINE | re.IGNORECASE),
]

# Heading detection — broader patterns
_HEADING_PATTERNS = [
    re.compile(r"(?:^|\n)\s*(#{1,3}\s+.+)$", re.MULTILINE),
    re.compile(r"(?:^|\n)\s*([A-Z][A-Z\s]{1,30}(?:TEST|PAPER|EXAM|WORKSHEET|ASSESSMENT|ANSWERS|SOLUTIONS|QUESTIONS|SECTION|SCIENCE|PHYSICS|CHEMISTRY|BIOLOGY|MATH|MATHS)[A-Z\s]*)$", re.MULTILINE),
    re.compile(r"(?:^|\n)\s*(Section\s+[A-C])\s*[-–]?\s*([^\n]*)", re.MULTILINE),
    # All-caps single-line headings (e.g., "PHYSICS TEST", "BIOLOGY")
    re.compile(r"(?:^|\n)\s*([A-Z][A-Z\s]{3,30}[A-Z])\s*$", re.MULTILINE),
]


def extract_structure(full_text: str) -> dict[str, Any]:
    """
    Extract headings, questions, and answers from full_text using regex patterns.

    Returns:
        {"headings": [...], "questions": [...], "answers": [...]}
    """
    if not full_text or not full_text.strip():
        return {"headings": [], "questions": [], "answers": []}

    # 1. Extract headings
    headings: list[str] = []
    seen_headings: set[str] = set()
    for pattern in _HEADING_PATTERNS:
        for match in pattern.finditer(full_text):
            candidate = match.group(1).strip()
            if candidate and candidate not in seen_headings:
                seen_headings.add(candidate)
                headings.append(candidate)

    # 2. Extract questions
    questions: list[dict[str, str]] = []
    seen_questions: set[str] = set()

    for pattern in _QUESTION_PATTERNS:
        for match in pattern.finditer(full_text):
            number = match.group(1).strip()
            text = match.group(2).strip()
            key = f"{number}:{text[:60]}"
            if key not in seen_questions:
                seen_questions.add(key)
                questions.append({"number": number, "text": text})

    # Sort questions by position in text
    def _position(q: dict[str, str]) -> int:
        num = q["number"]
        # Escape the number and try to find it in text
        escaped = re.escape(num)
        for pattern in [re.compile(rf"(?:^|\n)\s*{escaped}\s*[.)]", re.MULTILINE),
                        re.compile(rf"(?:^|\n)\s*{escaped}\s", re.MULTILINE)]:
            m = pattern.search(full_text)
            if m:
                return m.start()
        text_fragment = q["text"][:30]
        idx = full_text.find(text_fragment)
        return idx if idx >= 0 else 0

    questions.sort(key=_position)

    # 3. Extract answers — look for answer headings like "Q7 Ans", "Ans 8", "Answer 3"
    answers: list[dict[str, str]] = []
    seen_answers: set[str] = set()
    for pattern in _ANSWER_HEADING_PATTERNS:
        for match in pattern.finditer(full_text):
            heading = match.group(1).strip()
            text = match.group(2).strip()
            # Extract question number from heading
            qn_match = re.search(r"(\d+)", heading)
            question_number = qn_match.group(1) if qn_match else ""
            key = f"{heading}:{text[:60]}"
            if key not in seen_answers:
                seen_answers.add(key)
                answers.append({"question_number": question_number, "text": text})

    return {
        "headings": [{"text": h} for h in headings],
        "questions": questions,
        "answers": answers,
    }


# ── Stage 3: Equation extraction ──────────────────────────────────────────

# Lines that likely contain equations, chemical equations, or scientific notation
_EQUATION_PATTERNS = [
    re.compile(r".*=.*"),
    re.compile(r".*(?:→|->|=>|⇌|↔|⟶).*"),
    re.compile(r".*[+\u00d7\u00f7/*].*\d.*"),
    re.compile(r".*\\frac\{.*\}\{.*\}.*"),
    re.compile(r".*[\u222b\u03a3\u03a0\u221a\u221b\u2211\u220f].*"),
    re.compile(r".*\^[0-9a-zA-Z{].*"),
    re.compile(r".*[\u03a9\u03bc\u2126\u00b0\u2032\u2033].*"),
    re.compile(r".*\b(?:mol|M|pH|cm|kg|J|V|Hz|Pa|W|rpm)\b.*", re.IGNORECASE),
    re.compile(r".*[²³₁₂₃₄₅₆₇₈₉₀].*[=+\u00d7\u00f7/*].*"),
]

_CHEMICAL_SPECIES_RE = re.compile(
    r"(?:^|[\s+(])(?:\d+)?(?:[A-Z][a-z]?(?:[₀₁₂₃₄₅₆₇₈₉0-9]+)?)+(?:\([a-z]{1,3}\)|\([A-Za-z0-9₀₁₂₃₄₅₆₇₈₉]+\))*"
)
_CHEMICAL_STATE_RE = re.compile(r"\((?:s|l|g|aq)\)")
_CHEMICAL_ARROW_RE = re.compile(r"(?:→|->|=>|⇌)")
_CHEMICAL_PLUS_RE = re.compile(r"\+")
_PROSE_ARROW_GUARDS = (
    "binary fission",
    "cell divides",
)
_FUNCTIONAL_GROUP_NOTE_RE = re.compile(
    r"^(?:aldehydes?|ketones?|carboxylic(?:\s+acids?)?|acylhalides?|amides?|esters?)\b.*\bwhere\s+r\s*=",
    re.IGNORECASE,
)

# Scientific notation patterns
_SCIENTIFIC_NOTATION_PATTERNS = [
    re.compile(r"\b\d+\.?\d*\s*[\u00d7*xX]\s*10\^?[-−]?\d+\b"),
    re.compile(r"\b\d+\.?\d*\s*[Ee][+-]?\d+\b"),
    re.compile(r"\b\d+\.?\d*\s*\u00d7\s*10\b"),
    re.compile(r"\b\d+\.?\d*\s*[xX]\s*10\b"),
    re.compile(r"10\^[−-]?\d+"),
]


def extract_equations(full_text: str) -> dict[str, Any]:
    """
    Extract equations, chemical_equations, and scientific_notation from full_text
    using deterministic Python patterns.

    Returns:
        {"equations": [...], "chemical_equations": [...], "scientific_notation": [...]}
    """
    if not full_text or not full_text.strip():
        return {"equations": [], "chemical_equations": [], "scientific_notation": []}

    lines = full_text.split("\n")
    equations: list[str] = []
    chemical_equations: list[str] = []
    scientific_notation: list[str] = []

    seen_eq: set[str] = set()
    seen_chem: set[str] = set()
    seen_sci: set[str] = set()

    for line in lines:
        stripped = line.strip()
        if not stripped or len(stripped) < 2:
            continue
        if _should_skip_equation_line(stripped):
            continue

        # Check scientific notation first (more specific)
        is_sci = any(p.search(stripped) for p in _SCIENTIFIC_NOTATION_PATTERNS)
        if is_sci and stripped not in seen_sci:
            seen_sci.add(stripped)
            scientific_notation.append(stripped)
            continue

        # Check chemical equations
        is_chem = _looks_like_chemical_equation(stripped)
        if is_chem and stripped not in seen_chem:
            seen_chem.add(stripped)
            chemical_equations.append(stripped)
            continue

        # Check general equations
        is_eq = _looks_like_general_equation(stripped)
        if is_eq and stripped not in seen_eq:
            seen_eq.add(stripped)
            equations.append(stripped)

    return {
        "equations": [{"text": eq} for eq in equations],
        "chemical_equations": [{"text": ceq} for ceq in chemical_equations],
        "scientific_notation": [{"text": sn} for sn in scientific_notation],
    }


def _has_arrow(text: str) -> bool:
    """Check for arrow characters using unicode-safe checks."""
    return bool(re.search(r"[\u2192\u2194\u21cc\u27f6]", text) or "->" in text or "=>" in text)


def _should_skip_equation_line(text: str) -> bool:
    lowered = text.lower()
    if "-" in text and not any(op in text for op in ("=", "+", "→", "->", "⇌", "×", "÷", "/", "^", "²", "³")):
        return True
    if lowered.startswith("chapter-"):
        return True
    if any(guard in lowered for guard in _PROSE_ARROW_GUARDS):
        return True
    if _FUNCTIONAL_GROUP_NOTE_RE.match(text.strip()):
        return True
    return False


def _looks_like_chemical_equation(text: str) -> bool:
    if "=" in text:
        return False
    if any(guard in text.lower() for guard in _PROSE_ARROW_GUARDS):
        return False
    species = _CHEMICAL_SPECIES_RE.findall(text)
    species_count = len(species)
    has_arrow = bool(_CHEMICAL_ARROW_RE.search(text))
    has_plus = bool(_CHEMICAL_PLUS_RE.search(text))
    has_state = bool(_CHEMICAL_STATE_RE.search(text))
    if species_count >= 2 and has_arrow:
        return True
    if species_count >= 2 and has_plus and has_state:
        return True
    return False


def _looks_like_general_equation(text: str) -> bool:
    if _should_skip_equation_line(text):
        return False
    if _looks_like_chemical_equation(text):
        return False
    if not any(pattern.search(text) for pattern in _EQUATION_PATTERNS):
        return False
    if "=" in text:
        return True
    if any(op in text for op in ("×", "÷", "/", "^", "²", "³")):
        return True
    if _has_arrow(text) and re.search(r"\d", text) and not any(guard in text.lower() for guard in _PROSE_ARROW_GUARDS):
        return True
    if "+" in text and re.search(r"\d", text):
        return True
    return False


# ── Stage 4 helpers: Diagram detection from text ─────────────────────────

# Keywords that strongly suggest a diagram is present
_DIAGRAM_KEYWORDS = [
    "diagram", "figure", "fig.", "graph", "chart", "drawing", "sketch",
    "plot", "schematic", "illustration", "label", "caption",
]

# Section markers that often precede diagram descriptions
_DIAGRAM_MARKERS = [
    "[diagram", "(diagram", "label", "caption:", "fig:", "figure:",
]

# Patterns to extract diagram labels from text (e.g., labels following colons in diagram descriptions)
_LABEL_EXTRACTION_PATTERNS = [
    re.compile(r"(?:label[s]?|shows|display):\s*(.+?)(?:\n|$)", re.IGNORECASE),
    re.compile(r"(?:labels?|markings?):\s*(.+?)(?:\n|$)", re.IGNORECASE),
    re.compile(r"\[Diagram:?\s*([^\]]*)\]", re.IGNORECASE),
    re.compile(r"\((?:Diagram|Figure|Fig\.?)\s*\d*:?\s*([^)]*)\)", re.IGNORECASE),
]
_GEOMETRY_POINT_LABEL_RE = re.compile(r"\b[A-Z]\b")
_GEOMETRY_ANGLE_RE = re.compile(r"(?:\d+\s*°|∠[A-Z]{3}|\bangle of elevation\b)", re.IGNORECASE)
_GEOMETRY_TRIANGLE_RE = re.compile(r"(?:△|Δ)\s*[A-Z]{3}|\bin\s+(?:△|Δ)[A-Z]{3}\b", re.IGNORECASE)
_GEOMETRY_TRIG_RE = re.compile(r"\b(?:tan|sin|cos|cot|sec|cosec)\s*\d+\s*°", re.IGNORECASE)
_GEOMETRY_LENGTH_RE = re.compile(r"\b[A-Z]{2}\s*=\s*\d+(?:\.\d+)?\s*(?:cm|mm|m|km)\b", re.IGNORECASE)


def detect_diagram_presence(full_text: str) -> bool:
    """
    Heuristically detect if a page contains a diagram based on text content.

    Checks for diagram-related keywords and markers in the text.
    """
    if not full_text or not full_text.strip():
        return False

    text_lower = full_text.lower()

    # Check for strong keywords
    for kw in _DIAGRAM_KEYWORDS:
        if kw in text_lower:
            return True

    # Check for section markers
    for marker in _DIAGRAM_MARKERS:
        if marker in text_lower:
            return True

    lines = [line.strip() for line in full_text.splitlines() if line.strip()]
    point_label_count = len(set(_GEOMETRY_POINT_LABEL_RE.findall(full_text)))
    has_geometry_signal = any(
        pattern.search(full_text)
        for pattern in (_GEOMETRY_ANGLE_RE, _GEOMETRY_TRIANGLE_RE, _GEOMETRY_TRIG_RE, _GEOMETRY_LENGTH_RE)
    )
    if point_label_count >= 3 and has_geometry_signal:
        return True
    if point_label_count >= 4 and any(token in text_lower for token in ("sec-", "section", "case i", "case ii")):
        return True
    if any("angle of elevation" in line.lower() for line in lines) and point_label_count >= 3:
        return True

    return False


def extract_diagram_labels_from_text(full_text: str) -> list[str]:
    """
    Extract potential diagram labels from full_text using regex patterns.

    Returns a list of unique label strings found in diagram descriptions.
    """
    if not full_text or not full_text.strip():
        return []

    labels: list[str] = []
    seen: set[str] = set()

    for pattern in _LABEL_EXTRACTION_PATTERNS:
        for match in pattern.finditer(full_text):
            candidate = match.group(1).strip()
            if not candidate:
                continue
            # Split on commas/semicolons for multiple labels
            parts = re.split(r"[;,]", candidate)
            for part in parts:
                part = part.strip().strip(".")
                if part and len(part) > 1 and part not in seen:
                    seen.add(part)
                    labels.append(part)

    return labels
