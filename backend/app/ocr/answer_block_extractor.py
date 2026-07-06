"""
Answer-Block Extractor

Converts raw OCR page text into structured answer-block JSON before mapping and grading.

Pipeline:
   OCR pages → normalize text → detect answer anchors → extract answer blocks → output JSON

Anchor formats detected:
   1   (1)   1)   1.   Q1   Ans 1   MCQ-1   VSA-1   SA-1   LA-1
   Question 1   Answer 1   उत्तर 1   प्रश्न 1   பதில் 1   வினா 1
"""

import re
from dataclasses import dataclass, field, asdict
from typing import Any


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class AnswerBlock:
    """A single extracted answer block."""
    raw_anchor: str = ""
    display_number: str = ""
    normalized_anchor: str = ""
    repaired_anchor: str = ""
    section: str = ""
    answer_text: str = ""
    page_numbers: list[int] = field(default_factory=list)
    start_page: int = 0
    end_page: int = 0
    primary_page_number: int = 0
    start_line_index: int = 0
    end_line_index: int = 0
    line_range: list[int] = field(default_factory=list)
    block_bbox: list[int] = field(default_factory=list)
    raw_text: str = ""
    confidence: float = 0.0
    extraction_reason: str = ""
    needs_review: bool = False


@dataclass
class AnswerBlockResult:
    """Top-level extractor output."""
    submission_id: int = 0
    pages: list[dict[str, Any]] = field(default_factory=list)
    answer_blocks: list[AnswerBlock] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "submission_id": self.submission_id,
            "pages": self.pages,
            "answer_blocks": [asdict(ab) for ab in self.answer_blocks],
        }


# ---------------------------------------------------------------------------
# Anchor patterns (ordered by specificity)
# ---------------------------------------------------------------------------

# Labels in various languages
_LABEL_PREFIX = r"(?:question\s*|q(?:uestion)?\.?\s*|answer\s*|ans\.?\s*|प्रश्न\s*|उत्तर\s*|வினா\s*|கேள்வி\s*|பதில்\s*)?"

# Patterns for each question-type prefix
_TYPE_PREFIXES = [
    r"(?:MCQ|Mcq|mcq)",        # MCQ-1
    r"(?:VSA|Vsa|vsa)",        # VSA-1
    r"(?:SA|Sa|sa)",           # SA-1
    r"(?:LA|La|la)",           # LA-1
]

_ANCHOR_PATTERNS: list[re.Pattern] = []

# Pattern 1: Type-prefixed anchors: MCQ-1, VSA-1, SA-1, LA-1
for type_pref in _TYPE_PREFIXES:
    _ANCHOR_PATTERNS.append(
        re.compile(rf"^\s*{type_pref}\s*[-–]\s*(\d+)\s*[\)\]\.:\-]?\s*(.*)$", re.IGNORECASE)
    )
    _ANCHOR_PATTERNS.append(
        re.compile(rf"^\s*{type_pref}\s*[-–]\s*(\d+)\s*\b(.*)$", re.IGNORECASE)
    )

# Pattern 2: Label + number + delimiter: Question 1)  Ans 1.  प्रश्न 1   etc.
_ANCHOR_PATTERNS.append(
    re.compile(rf"^\s*{_LABEL_PREFIX}(\d+)\s*[\)\]\.:\-]\s*(.*)$", re.IGNORECASE)
)
# Pattern 3: Label + number + whitespace then text
_ANCHOR_PATTERNS.append(
    re.compile(rf"^\s*{_LABEL_PREFIX}(\d+)\s+\b(.*)$", re.IGNORECASE)
)
# Pattern 4: Q1 text (no delimiter)
_ANCHOR_PATTERNS.append(
    re.compile(rf"^\s*Q(?:uestion)?\.?\s*(\d+)\s*[\)\]\.:\-]?\s*(.*)$", re.IGNORECASE)
)
# Pattern 5: Ans 1 text (no delimiter)
_ANCHOR_PATTERNS.append(
    re.compile(rf"^\s*(?:Ans|ans)\.?\s*(\d+)\s*[\)\]\.:\-]?\s*(.*)$", re.IGNORECASE)
)

# Compiled fallback: bare number at start of line
_BARE_NUMBER = re.compile(r"^\s*\(?\s*(\d+)\s*\)?\s*[\)\]\.:\-]?\s*(.*)$")
_BARE_NUMBER_NO_DELIM = re.compile(r"^\s*(\d+)\s+\b(.*)$")
_SUBQUESTION_NUMBER = re.compile(r"^\s*(\d+)\s*(\([A-Za-zivxIVX]+\))\s*[\)\]\.:\-]?\s*(.*)$")
_SECTION_MARKER = re.compile(r"^\s*Section\s+([A-Za-z0-9]+)\b\s*[:\-]?\s*(.*)$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Helpers for boundary cleanup
# ---------------------------------------------------------------------------

_STRIP_LEADING_ANCHOR = re.compile(
    r"^\s*(?:"
    r"(?:question\s*|q(?:uestion)?\.?\s*|answer\s*|ans\.?\s*|प्रश्न\s*|उत्तर\s*|வினா\s*|கேள்வி\s*|பதில்\s*)?"
    r"\(?\s*\d+\s*(?:\([A-Za-zivxIVX]+\))?\s*\)?\s*[\)\]\.:\-]*"
    r"|(?:MCQ|VSA|SA|LA)\s*[-–]\s*\d+\s*[\)\]\.:\-]*"
    r")\s*",
    re.IGNORECASE,
)
_METADATA_LINE = re.compile(
    r"^\s*(?:"
    r"page\s*(?:no[.:]?)?\s*\d*|"
    r"date\s*:?\s*|"
    r"\d+\s*:\s*|"
    r"\d+\.\s*$|"
    r"roll\s*(?:no[.:]?)?|"
    r"name\s*:|"
    r"9\s*:|"
    r"\d+\s*/\s*\d+"
    r")\s*$",
    re.IGNORECASE,
)


def _strip_leading_anchors(text: str) -> str:
    """Strip leading display anchors like '1)', '2.', '3)' from text start."""
    if not text:
        return text
    return _STRIP_LEADING_ANCHOR.sub("", text, count=1).strip()


def _looks_like_metadata(text: str) -> bool:
    """Check if line looks like metadata/header/footer (page numbers, dates, etc)."""
    if not text or not text.strip():
        return False
    return bool(_METADATA_LINE.match(text.strip()))


# ---------------------------------------------------------------------------
# Core extraction
# ---------------------------------------------------------------------------


def _normalize_text(text: str) -> str:
    """Normalize OCR text: collapse whitespace, strip each line."""
    if not text:
        return ""
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def _normalize_anchor_label(raw_anchor: str, display_number: str) -> str:
    cleaned = str(raw_anchor or "").strip()
    if cleaned:
        return re.sub(r"\s+", " ", cleaned)
    if display_number:
        return f"{display_number})"
    return ""


def _flatten_and_anchor(pages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Flatten page text into labelled lines and detect anchors.
    
    Returns:
        flattened: list of {ordinal, page, line_index, text}
        anchors: list of {ordinal, page, line_index, raw_anchor, display_number, remainder, pattern_type}
    """
    flattened: list[dict[str, Any]] = []
    anchors: list[dict[str, Any]] = []
    ordinal = 0
    current_section = ""

    for page in pages:
        page_num = int(page.get("page") or page.get("page_number") or 0)
        structured_lines = page.get("lines") if isinstance(page.get("lines"), list) else []
        if structured_lines:
            iterable = structured_lines
        else:
            text = _normalize_text(str(page.get("text") or ""))
            iterable = [{"text": line, "bbox": [0, 0, 0, 0], "confidence": 0.0} for line in text.splitlines()]
        for line_index, line in enumerate(iterable):
            line_text = str(line.get("text") or "").strip() if isinstance(line, dict) else str(line).strip()
            if not line_text:
                continue
            entry = {
                "ordinal": ordinal,
                "page": page_num,
                "line_index": line_index,
                "text": line_text,
                "section": current_section,
                "bbox": line.get("bbox", [0, 0, 0, 0]) if isinstance(line, dict) else [0, 0, 0, 0],
                "confidence": float(line.get("confidence", 0.0)) if isinstance(line, dict) else 0.0,
            }
            section_match = _SECTION_MARKER.match(line_text)
            if section_match:
                current_section = section_match.group(1).strip().upper()
                entry["section"] = current_section
            flattened.append(entry)
            ordinal += 1

    # Detect anchors
    for entry in flattened:
        match = _match_anchor(entry["text"])
        if match:
            anchors.append({
                "ordinal": entry["ordinal"],
                "page": entry["page"],
                "line_index": entry["line_index"],
                "raw_anchor": match["raw_anchor"],
                "display_number": match["display_number"],
                "normalized_anchor": match.get("normalized_anchor") or _normalize_anchor_label(match["raw_anchor"], match["display_number"]),
                "remainder": match["remainder"],
                "pattern_type": match["pattern_type"],
                "section": entry.get("section", ""),
                "repaired_anchor": match.get("repaired_anchor", ""),
                "needs_review": bool(match.get("needs_review", False)),
                "bbox": entry.get("bbox", [0, 0, 0, 0]),
                "confidence": entry.get("confidence", 0.0),
            })

    return flattened, anchors


def _match_anchor(line: str) -> dict[str, Any] | None:
    """Try to match a line against all known anchor patterns."""
    m = _SUBQUESTION_NUMBER.match(line)
    if m:
        display_number = m.group(1)
        raw_anchor = f"{display_number}{m.group(2)}"
        return {
            "raw_anchor": raw_anchor,
            "display_number": display_number,
            "normalized_anchor": raw_anchor,
            "remainder": _strip_leading_anchors(m.group(3).strip()),
            "pattern_type": "subquestion",
        }

    # Type-prefixed patterns first (MCQ-1, VSA-1, SA-1, LA-1)
    for type_pref in _TYPE_PREFIXES:
        pat = re.compile(rf"^\s*({type_pref})\s*[-–]\s*(\d+)\s*[\)\]\.:\-]?\s*(.*)$", re.IGNORECASE)
        m = pat.match(line)
        if m:
            return {
                "raw_anchor": f"{m.group(1).upper()}-{m.group(2)}",
                "display_number": m.group(2),
                "normalized_anchor": f"{m.group(1).upper()}-{m.group(2)}",
                "remainder": _strip_leading_anchors(m.group(3).strip()),
                "pattern_type": "type_prefixed",
            }

    # Label + number + delimiter
    m = re.match(rf"^\s*{_LABEL_PREFIX}(\d+)\s*[\)\]\.:\-]\s*(.*)$", line, re.IGNORECASE)
    if m:
        return {
            "raw_anchor": m.group(0).strip().split(maxsplit=1)[0] if m.group(0).strip() else m.group(1),
            "display_number": m.group(1),
            "normalized_anchor": _normalize_anchor_label(m.group(0).strip().split(maxsplit=1)[0] if m.group(0).strip() else m.group(1), m.group(1)),
            "remainder": _strip_leading_anchors(m.group(2).strip()),
            "pattern_type": "numbered_delim",
        }

    # Label + number + whitespace (no delimiter)
    m = re.match(rf"^\s*{_LABEL_PREFIX}(\d+)\s+\b(.*)$", line, re.IGNORECASE)
    if m:
        return {
            "raw_anchor": m.group(0).strip().split(maxsplit=1)[0] if m.group(0).strip() else m.group(1),
            "display_number": m.group(1),
            "normalized_anchor": _normalize_anchor_label(m.group(0).strip().split(maxsplit=1)[0] if m.group(0).strip() else m.group(1), m.group(1)),
            "remainder": _strip_leading_anchors(m.group(2).strip()),
            "pattern_type": "numbered_space",
        }

    # Q-prefix: Q1, Question 1
    m = re.match(r"^\s*Q(?:uestion)?\.?\s*(\d+)\s*[\)\]\.:\-]?\s*(.*)$", line, re.IGNORECASE)
    if m:
        return {
            "raw_anchor": f"Q{m.group(1)}",
            "display_number": m.group(1),
            "normalized_anchor": f"Q{m.group(1)}",
            "remainder": _strip_leading_anchors(m.group(2).strip()),
            "pattern_type": "q_prefix",
        }

    # Ans prefix: Ans 1, Answer 1
    m = re.match(r"^\s*(?:Ans|ans)\.?\s*(\d+)\s*[\)\]\.:\-]?\s*(.*)$", line, re.IGNORECASE)
    if m:
        return {
            "raw_anchor": f"Ans {m.group(1)}",
            "display_number": m.group(1),
            "normalized_anchor": f"Ans {m.group(1)}",
            "remainder": _strip_leading_anchors(m.group(2).strip()),
            "pattern_type": "ans_prefix",
        }

    # Bare number with optional brackets/delimiter: (1)  1)  1.
    m = _BARE_NUMBER.match(line)
    if m and (m.group(0).strip() != m.group(1) or line.strip().startswith("(")):
        return {
            "raw_anchor": m.group(1),
            "display_number": m.group(1),
            "normalized_anchor": f"{m.group(1)})",
            "remainder": _strip_leading_anchors(m.group(2).strip()),
            "pattern_type": "bare_delim",
        }

    # Bare number followed by word (no delimiter): "1 text"
    m = _BARE_NUMBER_NO_DELIM.match(line)
    if m and re.match(r"^\d+[a-zA-Z]", line.strip()):
        return None  # avoid matching "1a" style sub-questions as anchors
    if m:
        return {
            "raw_anchor": m.group(1),
            "display_number": m.group(1),
            "normalized_anchor": f"{m.group(1)})",
            "remainder": _strip_leading_anchors(m.group(2).strip()),
            "pattern_type": "bare_space",
        }

    return None


def _extract_blocks(
    flattened: list[dict[str, Any]],
    anchors: list[dict[str, Any]],
) -> list[AnswerBlock]:
    """Extract answer text between consecutive anchors, combining multi-page continuations."""
    if not anchors:
        return []

    # Sort anchors by page, line_index, and position (bbox y, then x)
    anchors_sorted = sorted(
        anchors,
        key=lambda a: (
            a["page"],
            a["line_index"],
            a.get("bbox", [0, 0, 0, 0])[1],  # y1
            a.get("bbox", [0, 0, 0, 0])[0],  # x1
        )
    )
    
    result: list[AnswerBlock] = []
    for index, anchor in enumerate(anchors_sorted):
        next_ordinal = anchors_sorted[index + 1]["ordinal"] if index + 1 < len(anchors_sorted) else len(flattened)
        page_numbers = {anchor["page"]}
        lines: list[str] = []
        raw_lines: list[str] = []
        bboxes: list[list[float]] = []
        confidences: list[float] = []
        
        if anchor["remainder"]:
            if not _looks_like_metadata(anchor["remainder"]):
                lines.append(anchor["remainder"])
                raw_lines.append(f'{anchor["raw_anchor"]} {anchor["remainder"]}'.strip())
        
        if isinstance(anchor.get("bbox"), list):
            bboxes.append(anchor["bbox"])
        confidences.append(float(anchor.get("confidence") or 0.0))

        # Process following lines until next anchor
        for entry in flattened[anchor["ordinal"] + 1 : next_ordinal]:
            line_text = entry["text"].strip()
            if not line_text:
                continue
                
            # Skip metadata lines
            if _looks_like_metadata(line_text):
                continue
                
            # Strip leading anchors from content lines (but preserve MCQ option anchors like B), C))
            cleaned_line = _strip_leading_anchors(line_text)
            if cleaned_line and not _looks_like_metadata(cleaned_line):
                lines.append(cleaned_line)
                raw_lines.append(line_text)
                page_numbers.add(entry["page"])
                if isinstance(entry.get("bbox"), list):
                    bboxes.append(entry["bbox"])
                confidences.append(float(entry.get("confidence") or 0.0))

        answer_text = _clean_answer_text("\n".join(lines))
        block_bbox = _merge_bboxes(bboxes)
        block_confidence = (sum(confidences) / len(confidences)) if confidences else (0.95 if answer_text else 0.0)
        result.append(
            AnswerBlock(
                raw_anchor=anchor["raw_anchor"],
                display_number=anchor["display_number"],
                normalized_anchor=str(anchor.get("normalized_anchor") or ""),
                repaired_anchor=str(anchor.get("repaired_anchor") or ""),
                section=str(anchor.get("section") or ""),
                answer_text=answer_text,
                page_numbers=sorted(page_numbers),
                start_page=anchor["page"],
                end_page=max(page_numbers),
                primary_page_number=anchor["page"],
                start_line_index=int(anchor["line_index"]),
                end_line_index=int(flattened[next_ordinal - 1]["line_index"]) if next_ordinal - 1 >= anchor["ordinal"] + 1 else int(anchor["line_index"]),
                line_range=[
                    int(anchor["line_index"]) + 1,
                    int(flattened[next_ordinal - 1]["line_index"]) + 1 if next_ordinal - 1 >= anchor["ordinal"] + 1 else int(anchor["line_index"]) + 1,
                ],
                block_bbox=block_bbox,
                raw_text=_clean_answer_text("\n".join(raw_lines)),
                confidence=block_confidence if answer_text else 0.0,
                extraction_reason="numbered answer anchor" if answer_text else "anchor found but no text",
                needs_review=bool(anchor.get("needs_review", False)) or not bool(answer_text),
            )
        )

    return _merge_duplicate_and_continuation_blocks(result)


def _merge_duplicate_and_continuation_blocks(blocks: list[AnswerBlock]) -> list[AnswerBlock]:
    if not blocks:
        return []
    merged: list[AnswerBlock] = []
    for block in blocks:
        if merged and merged[-1].display_number == block.display_number:
            existing = merged[-1]
            combined_text = _clean_answer_text("\n".join(part for part in [existing.answer_text, block.answer_text] if part))
            existing.answer_text = combined_text
            existing.page_numbers = sorted(set(existing.page_numbers + block.page_numbers))
            existing.end_page = max(existing.end_page, block.end_page)
            existing.end_line_index = max(existing.end_line_index, block.end_line_index)
            existing.line_range = [existing.start_line_index + 1, existing.end_line_index + 1]
            existing.block_bbox = _merge_bboxes([existing.block_bbox, block.block_bbox])
            existing.raw_text = _clean_answer_text("\n".join(part for part in [existing.raw_text, block.raw_text] if part))
            existing.confidence = max(existing.confidence, block.confidence)
            existing.extraction_reason = "multi-page combined"
            existing.needs_review = existing.needs_review or block.needs_review
            continue
        merged.append(block)
    return merged


def _clean_answer_text(value: str) -> str:
    """Normalize answer text whitespace."""
    lines = [re.sub(r"\s+", " ", line).strip() for line in str(value or "").splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _merge_bboxes(bboxes: list[list[float]]) -> list[int]:
    valid = [bbox for bbox in bboxes if isinstance(bbox, list) and len(bbox) >= 4]
    if not valid:
        return []
    x1 = min(float(bbox[0]) for bbox in valid)
    y1 = min(float(bbox[1]) for bbox in valid)
    x2 = max(float(bbox[2]) for bbox in valid)
    y2 = max(float(bbox[3]) for bbox in valid)
    return [int(x1), int(y1), int(x2), int(y2)]


def _extract_blocks_from_layout(pages: list[dict[str, Any]]) -> list[AnswerBlock]:
    result: list[AnswerBlock] = []
    for page in pages:
        page_number = int(page.get("page") or page.get("page_number") or 0)
        layout_blocks = page.get("layout_blocks") if isinstance(page.get("layout_blocks"), list) else []
        for block in layout_blocks:
            if not isinstance(block, dict):
                continue
            block_type = str(block.get("block_type") or "")
            if block_type != "answer":
                continue
            metadata = block.get("metadata") if isinstance(block.get("metadata"), dict) else {}
            answer_number = str(metadata.get("answer_number") or "").strip()
            if not answer_number:
                continue
            text = _clean_answer_text(str(block.get("reconstructed_text") or ""))
            bbox = block.get("bbox") if isinstance(block.get("bbox"), list) else []
            confidence = float(block.get("confidence") or 0.0)
            line_ids = [int(value) for value in (block.get("line_ids") or []) if isinstance(value, (int, float))]
            result.append(
                AnswerBlock(
                    raw_anchor=f"{answer_number})",
                    display_number=answer_number,
                    normalized_anchor=f"{answer_number})",
                    repaired_anchor="",
                    section="",
                    answer_text=text,
                    page_numbers=[page_number],
                    start_page=page_number,
                    end_page=page_number,
                    primary_page_number=page_number,
                    start_line_index=(line_ids[0] - 1) if line_ids else 0,
                    end_line_index=(line_ids[-1] - 1) if line_ids else 0,
                    line_range=[line_ids[0], line_ids[-1]] if line_ids else [],
                    block_bbox=[int(value) for value in bbox[:4]] if bbox else [],
                    raw_text=text,
                    confidence=confidence,
                    extraction_reason="layout answer block",
                    needs_review=not bool(text),
                )
            )
    return _merge_duplicate_and_continuation_blocks(result)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def extract_answer_blocks(
    pages: list[dict[str, Any]],
    submission_id: int = 0,
    anchors_override: list[dict[str, Any]] | None = None,
) -> AnswerBlockResult:
    """
    Extract structured answer blocks from OCR page text.

    Args:
        pages: List of dicts with at least 'page'/'page_number' and 'text' keys.
        submission_id: Optional submission identifier for metadata.

    Returns:
        AnswerBlockResult with structured answer blocks.
    """
    if not pages:
        return AnswerBlockResult(submission_id=submission_id, pages=[], answer_blocks=[])

    # Normalize page format
    normalized_pages = []
    for p in pages:
        structured_lines = []
        if isinstance(p.get("lines"), list):
            structured_lines = [
                {
                    "text": str(line.get("text") or ""),
                    "bbox": line.get("bbox") or [0, 0, 0, 0],
                    "confidence": float(line.get("confidence") or 0.0),
                }
                for line in p.get("lines", [])
                if isinstance(line, dict)
            ]
        normalized_pages.append({
            "page_number": int(p.get("page") or p.get("page_number") or 0),
            "text": _normalize_text(str(p.get("text") or "")),
            "lines": structured_lines,
            "layout_blocks": p.get("layout_blocks") if isinstance(p.get("layout_blocks"), list) else [],
        })

    layout_blocks = _extract_blocks_from_layout(
        [{"page_number": np["page_number"], "layout_blocks": np["layout_blocks"]} for np in normalized_pages]
    )
    if layout_blocks:
        return AnswerBlockResult(
            submission_id=submission_id,
            pages=[{"page_number": np["page_number"], "text_length": len(np["text"])} for np in normalized_pages],
            answer_blocks=layout_blocks,
        )

    flattened, anchors = _flatten_and_anchor(
        [{"page": np["page_number"], "text": np["text"], "lines": np["lines"]} for np in normalized_pages]
    )
    if anchors_override:
        ordinal_lookup = {(entry["page"], entry["line_index"]): entry for entry in flattened}
        hydrated: list[dict[str, Any]] = []
        for anchor in anchors_override:
            if not isinstance(anchor, dict):
                continue
            key = (int(anchor.get("page") or 0), int(anchor.get("line_index") or 0))
            entry = ordinal_lookup.get(key)
            if not entry:
                continue
            display_number = str(anchor.get("display_number") or "").strip()
            if not display_number:
                continue
            hydrated.append(
                {
                    "ordinal": entry["ordinal"],
                    "page": key[0],
                    "line_index": key[1],
                    "raw_anchor": str(anchor.get("raw_anchor") or anchor.get("anchor") or ""),
                    "display_number": display_number,
                    "normalized_anchor": str(anchor.get("normalized_anchor") or anchor.get("repaired_anchor") or anchor.get("raw_anchor") or anchor.get("anchor") or ""),
                    "remainder": _strip_leading_anchors(
                        str(anchor.get("remainder") or entry["text"]).replace(
                            str(anchor.get("raw_anchor") or anchor.get("anchor") or ""), "", 1
                        ).strip()
                    ),
                    "pattern_type": str(anchor.get("pattern_type") or anchor.get("candidate_type") or "override"),
                    "section": str(anchor.get("section") or entry.get("section") or ""),
                    "repaired_anchor": str(anchor.get("repaired_anchor") or ""),
                    "needs_review": bool(anchor.get("needs_review", False)),
                    "bbox": anchor.get("bbox") or entry.get("bbox") or [0, 0, 0, 0],
                    "confidence": float(anchor.get("confidence") or entry.get("confidence") or 0.0),
                }
            )
        anchors = hydrated
    blocks = _extract_blocks(flattened, anchors)

    result = AnswerBlockResult(
        submission_id=submission_id,
        pages=[
            {"page_number": np["page_number"], "text_length": len(np["text"])}
            for np in normalized_pages
        ],
        answer_blocks=blocks,
    )

    return result


def anchor_summary(result: AnswerBlockResult) -> dict[str, Any]:
    """Return a human-readable summary of extracted blocks for debugging."""
    return {
        "submission_id": result.submission_id,
        "page_count": len(result.pages),
        "block_count": len(result.answer_blocks),
        "blocks": [
            {
                "display_number": b.display_number,
                "raw_anchor": b.raw_anchor,
                "repaired_anchor": b.repaired_anchor,
                "text_length": len(b.answer_text),
                "preview": b.answer_text[:80] + "..." if len(b.answer_text) > 80 else b.answer_text,
                "pages": b.page_numbers,
                "confidence": round(b.confidence, 3),
                "extraction_reason": b.extraction_reason,
                "needs_review": b.needs_review,
            }
            for b in result.answer_blocks
        ],
    }
