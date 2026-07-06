import difflib
import re
from dataclasses import dataclass
from typing import Any

from app.models import Question

# confidence tiers
_CONF_NUMBERED_ANCHOR_HIGH = 0.97
_CONF_NUMBERED_ANCHOR_LOW = 0.95
_CONF_QUESTION_ANCHOR_HIGH = 0.92
_CONF_QUESTION_ANCHOR_LOW = 0.85
_CONF_FUZZY_MATCH = 0.80
_CONF_MISSING = 0.08

AnswerMap = dict[int, dict[str, Any]]

# Structured answer block type from the extractor
AnswerBlockInput = dict[str, Any]  # {"display_number": "1", "answer_text": "...", "page_numbers": [1], "confidence": 0.95}


@dataclass
class AnchorMatch:
    question_id: int
    page_number: int
    line_index: int
    remainder: str
    match_kind: str = "numbered"


def match_answers_to_questions(text: str, questions: list[Question]) -> dict[int, str]:
    pages = [{"page": 1, "text": text}]
    result = match_answer_blocks(pages, questions)
    return {question.id: result.get(question.id, {}).get("answer_text", "") for question in questions}


def match_answer_blocks(pages: list[dict[str, Any]], questions: list[Question], answer_blocks: list[AnswerBlockInput] | None = None) -> AnswerMap:
    """
    Match answers to questions.

    Args:
        pages: OCR page dicts (raw text per page).
        questions: Assessment questions.
        answer_blocks: Pre-extracted answer blocks from AnswerBlockExtractor.
                      If provided, these are used FIRST as the primary matching source,
                      with raw OCR text falling back for unmatched questions.

    Returns:
        AnswerMap keyed by question.id.
    """
    ordered = sorted(questions, key=lambda item: item.order_index)
    empty = _empty_map(ordered)
    if not ordered:
        return {}
    if not answer_blocks and not any(str(page.get("text") or "").strip() for page in pages):
        return empty

    # Phase 0: Use pre-extracted answer blocks if available (primary source)
    display_number_map = {str(index): question for index, question in enumerate(ordered, start=1)}
    if answer_blocks:
        block_results = _match_answer_blocks_to_questions(answer_blocks, ordered, display_number_map)
        resolved_ids = {qid for qid, v in block_results.items() if v["answer_text"].strip()}
        unresolved = [q for q in ordered if q.id not in resolved_ids]
    else:
        block_results = {}
        resolved_ids = set()
        unresolved = list(ordered)

    # Phase 1: numbered-anchor matching for unresolved questions
    if unresolved and not answer_blocks:
        numbered_results = _match_numbered_anchors(pages, unresolved)
        for qid, v in numbered_results.items():
            if v["answer_text"].strip() and qid not in resolved_ids:
                block_results[qid] = v
                resolved_ids.add(qid)
        unresolved = [q for q in ordered if q.id not in resolved_ids]

    # Phase 2: question-text matching for still-unresolved
    if unresolved and not answer_blocks:
        question_text_results = _match_by_question_text(pages, unresolved)
        for qid, v in question_text_results.items():
            if v["answer_text"].strip() and qid not in resolved_ids:
                block_results[qid] = v
                resolved_ids.add(qid)
        unresolved = [q for q in ordered if q.id not in resolved_ids]

    # Phase 3: fuzzy matching for still-unresolved
    if unresolved and not answer_blocks:
        fuzzy_results = _match_fuzzy_question_text(pages, unresolved)
        for qid, v in fuzzy_results.items():
            if v["answer_text"].strip() and qid not in resolved_ids:
                block_results[qid] = v
                resolved_ids.add(qid)
        unresolved = [q for q in ordered if q.id not in resolved_ids]

    # Phase 4: sequential fallback for any remaining
    if unresolved and not resolved_ids and len(unresolved) > 1 and not answer_blocks:
        fallback_results = _sequential_fallback(pages, unresolved)
        for qid, v in fallback_results.items():
            if qid not in resolved_ids:
                block_results[qid] = v
                resolved_ids.add(qid)

    # Build final result
    results: AnswerMap = {}
    for question in ordered:
        qid = question.id
        candidate = (
            block_results.get(qid)
            or {"answer_text": "", "confidence": _CONF_MISSING, "page_numbers": [], "match_tier": "missing", "mapping_reason": "no answer block found" if answer_blocks else "no answer mapped"}
        )
        candidate.setdefault("match_tier", "missing")
        candidate.setdefault("mapping_reason", "no answer block found" if answer_blocks else "no answer mapped")
        candidate.setdefault("page_numbers", [])
        results[qid] = candidate
    return results


def _match_answer_blocks_to_questions(answer_blocks: list[AnswerBlockInput], questions: list, display_number_map: dict[str, Any] | None = None) -> AnswerMap:
    """
    Map pre-extracted answer blocks to questions by matching display_number.

    Two strategies:
    1. Numeric matching: block display_number "1" matches question number "1", "MCQ-1", etc.
    2. Sequential fallback: if numeric matching fails and block count == question count,
       match by order_index (1st block -> 1st question, etc.)
    """
    results: AnswerMap = {}
    
    # Build a mapping from question number -> question id
    question_by_number: dict[str, list] = {}
    for q in questions:
        num = str(getattr(q, "number", "") or "").strip()
        if num:
            numeric = extract_numeric_prefix(num)
            if numeric:
                question_by_number.setdefault(numeric, []).append(q)
            question_by_number.setdefault(num, []).append(q)
    if display_number_map:
        for display_number, question in display_number_map.items():
            question_by_number.setdefault(display_number, []).append(question)
    
    for block in answer_blocks:
        display_num = str(block.get("display_number") or "").strip()
        if not display_num:
            continue
        
        answer_text = str(block.get("answer_text") or "").strip()
        page_numbers = block.get("page_numbers", [])
        block_confidence = float(block.get("confidence") or 0.0)
        
        matched_q = None
        for key in [display_num, extract_numeric_prefix(display_num) or ""]:
            if key and key in question_by_number:
                candidates = question_by_number[key]
                if len(candidates) == 1:
                    matched_q = candidates[0]
                    break
                # If multiple questions have the same number, take the one not yet mapped
                for c in candidates:
                    if c.id not in results:
                        matched_q = c
                        break
        
        if matched_q is None:
            continue
        
        confidence = max(block_confidence, 0.90) if answer_text else 0.0
        results[matched_q.id] = {
            "answer_text": answer_text,
            "confidence": confidence,
            "page_numbers": page_numbers if page_numbers else [],
            "match_tier": "answer_block",
            "mapping_reason": f"matched via answer block display_number={display_num}",
            "display_number": display_num,
            "raw_anchor": str(block.get("raw_anchor") or ""),
            "repaired_anchor": str(block.get("repaired_anchor") or ""),
            "needs_review": bool(block.get("needs_review", False)),
            "answer_block": dict(block),
        }
    return results


def extract_numeric_prefix(value: str) -> str | None:
    """Extract the leading numeric part from a string like 'MCQ-1' -> '1', 'VSA-4' -> '4'."""
    m = re.search(r"(\d+)", str(value or ""))
    return m.group(1) if m else None


# Phase 1: numbered-anchor matching


def _match_numbered_anchors(pages, questions):
    anchor_patterns = {q.id: _numbered_anchor_patterns(q.number) for q in questions}
    flattened, anchors = _find_anchors_in_pages(pages, questions, anchor_patterns, match_text=False)
    if not anchors:
        return {}
    return _extract_answer_segments(flattened, anchors, questions, match_kind="numbered")


def _numbered_anchor_patterns(number):
    escaped = re.escape(number.strip())
    labels = r"(?:answer\s*|ans\s*|question\s*|q\s*|प्रश्न\s*|उत्तर\s*|வினா\s*|கேள்வி\s*|பதில்\s*)?"
    return [
        re.compile(rf"^\s*{labels}{escaped}\s*(?:[\)\]\.:\-]|\s|$)\s*(.*)$", re.IGNORECASE),
        re.compile(rf"^\s*{escaped}\s+\b(.*)$", re.IGNORECASE),
    ]
# Phase 2: question-text anchor matching


def _match_by_question_text(pages, questions):
    question_text_map = {}
    for q in questions:
        raw = getattr(q, "text", None) or ""
        if raw.strip():
            question_text_map[q.id] = _normalize_line(raw)
    if not question_text_map:
        return {}
    questions_with_text = [q for q in questions if q.id in question_text_map]
    anchor_patterns = {qid: _question_text_anchor_patterns(qt) for qid, qt in question_text_map.items()}
    flattened, anchors = _find_anchors_in_pages(pages, questions_with_text, anchor_patterns, match_text=True)
    if not anchors:
        return {}
    anchored_ids = {anchor.question_id for anchor in anchors}
    for question in questions_with_text:
        if question.id in anchored_ids:
            continue
        qtext = question_text_map.get(question.id)
        best_score = 0
        best_entry = None
        for entry in flattened:
            score = difflib.SequenceMatcher(None, qtext.lower(), entry["text"].lower()).ratio()
            if score > best_score:
                best_score = score
                best_entry = entry
        if best_score >= 0.6 and best_entry is not None:
            anchors.append(
                AnchorMatch(
                    question_id=question.id,
                    page_number=int(best_entry["page"]),
                    line_index=int(best_entry["line_index"]),
                    remainder="",
                    match_kind="fuzzy",
                )
            )
    return _extract_answer_segments(flattened, anchors, questions_with_text, match_kind="question_text")


def _question_text_anchor_patterns(question_text):
    escaped = re.escape(question_text)
    return [
        re.compile(rf"^\s*(?:\d+[\)\]\.:\-]\s*)?(?:q(?:uestion)?\.?\s*)?{escaped}[\.\?]?\s*$", re.IGNORECASE),
        re.compile(rf"{escaped}", re.IGNORECASE),
    ]


# Phase 3: fuzzy question-text matching


def _match_fuzzy_question_text(pages, questions):
    q_texts = {}
    for q in questions:
        raw = getattr(q, "text", None) or ""
        if raw.strip():
            q_texts[q.id] = _normalize_line(raw)
    if not q_texts:
        return {}
    all_lines = []
    for page in pages:
        pn = int(page.get("page") or 0)
        for li, line in enumerate(str(page.get("text") or "").splitlines()):
            cleaned = line.strip()
            if cleaned:
                all_lines.append({"page": pn, "line_index": li, "text": cleaned})
    if not all_lines:
        return {}
    fuzzy_anchors = []
    for q in questions:
        qtext = q_texts.get(q.id)
        if not qtext:
            continue
        best_score = 0
        best_line = None
        for entry in all_lines:
            score = difflib.SequenceMatcher(None, qtext.lower(), entry["text"].lower()).ratio()
            if score > best_score:
                best_score = score
                best_line = entry
        if best_score >= 0.6 and best_line is not None:
            fuzzy_anchors.append(
                AnchorMatch(
                    question_id=q.id,
                    page_number=int(best_line["page"]),
                    line_index=int(best_line["line_index"]),
                    remainder="",
                    match_kind="fuzzy",
                )
            )
    if not fuzzy_anchors:
        return {}
    flattened = _flatten_pages(pages)
    fake_ordered = sorted(questions, key=lambda q: q.order_index)
    results = _extract_answer_segments(flattened, fuzzy_anchors, fake_ordered, match_kind="fuzzy")
    return results


def _empty_map(questions) -> AnswerMap:
    return {
        question.id: {
            "answer_text": "",
            "confidence": _CONF_MISSING,
            "page_numbers": [],
            "match_tier": "missing",
            "mapping_reason": "no answer mapped",
        }
        for question in questions
    }


def _normalize_line(value: str) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text


def _flatten_pages(pages):
    flattened = []
    ordinal = 0
    for page in pages:
        page_number = int(page.get("page") or page.get("page_number") or 0)
        for line_index, line in enumerate(str(page.get("text") or "").splitlines()):
            text = line.strip()
            if not text:
                continue
            flattened.append(
                {
                    "ordinal": ordinal,
                    "page": page_number,
                    "line_index": line_index,
                    "text": text,
                }
            )
            ordinal += 1
    return flattened


def _find_anchors_in_pages(pages, questions, anchor_patterns, match_text=False):
    flattened = _flatten_pages(pages)
    anchors = []
    seen_question_ids = set()
    question_by_id = {question.id: question for question in questions}
    for entry in flattened:
        for question in questions:
            if question.id in seen_question_ids:
                continue
            patterns = anchor_patterns.get(question.id, [])
            for pattern in patterns:
                match = pattern.search(entry["text"])
                if not match:
                    continue
                if not match_text:
                    question_text = _normalize_line(str(getattr(question_by_id[question.id], "text", "") or ""))
                    line_text = _normalize_line(entry["text"])
                    if question_text and line_text.lower() == question_text.lower():
                        continue
                remainder = ""
                if match.groups():
                    remainder = (match.group(1) or "").strip()
                elif match_text:
                    remainder = entry["text"][match.end():].strip()
                if match_text:
                    qtext = _normalize_line(str(getattr(question_by_id[question.id], "text", "") or ""))
                    if remainder and qtext and _normalize_line(entry["text"]).lower().startswith(qtext.lower()):
                        remainder = _normalize_line(entry["text"])[len(qtext):].strip()
                    remainder = remainder.lstrip(" .:-")
                anchors.append(
                    AnchorMatch(
                        question_id=question.id,
                        page_number=int(entry["page"]),
                        line_index=int(entry["line_index"]),
                        remainder=remainder,
                        match_kind="question_anchor" if match_text else "numbered",
                    )
                )
                seen_question_ids.add(question.id)
                break
    return flattened, anchors


def _extract_answer_segments(flattened, anchors, questions, match_kind):
    if not flattened or not anchors:
        return {}
    position_by_key = {(entry["page"], entry["line_index"]): index for index, entry in enumerate(flattened)}
    ordered_anchors = sorted(anchors, key=lambda anchor: position_by_key.get((anchor.page_number, anchor.line_index), 10**9))
    results: AnswerMap = {}
    for index, anchor in enumerate(ordered_anchors):
        start = position_by_key.get((anchor.page_number, anchor.line_index))
        if start is None:
            continue
        next_start = len(flattened)
        if index + 1 < len(ordered_anchors):
            next_anchor = ordered_anchors[index + 1]
            next_start = position_by_key.get((next_anchor.page_number, next_anchor.line_index), len(flattened))

        lines = []
        if anchor.remainder:
            lines.append(anchor.remainder)
            segment_start = start + 1
        else:
            segment_start = start + 1
        for entry in flattened[segment_start:next_start]:
            lines.append(entry["text"])

        answer_text = _clean_answer_text("\n".join(lines))
        if not answer_text:
            results[anchor.question_id] = {
                "answer_text": "",
                "confidence": _CONF_MISSING,
                "page_numbers": [],
                "match_tier": "missing",
                "mapping_reason": "anchor found but no answer text followed",
            }
            continue

        segment_entries = flattened[start:next_start]
        page_numbers = sorted({int(entry["page"]) for entry in segment_entries if int(entry["page"]) > 0})
        tier = "question_anchor" if match_kind == "question_text" else match_kind
        results[anchor.question_id] = {
            "answer_text": answer_text,
            "confidence": _confidence_for_match(match_kind, bool(anchor.remainder)),
            "page_numbers": page_numbers,
            "match_tier": tier,
            "mapping_reason": _mapping_reason_for_match(match_kind),
        }
    return results


def _clean_answer_text(value: str) -> str:
    lines = [re.sub(r"\s+", " ", line).strip() for line in str(value or "").splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _confidence_for_match(match_kind: str, same_line: bool) -> float:
    if match_kind == "numbered":
        return _CONF_NUMBERED_ANCHOR_HIGH if same_line else _CONF_NUMBERED_ANCHOR_LOW
    if match_kind == "question_text":
        return _CONF_QUESTION_ANCHOR_HIGH if same_line else _CONF_QUESTION_ANCHOR_LOW
    if match_kind == "fuzzy":
        return _CONF_FUZZY_MATCH
    return _CONF_MISSING


def _mapping_reason_for_match(match_kind: str) -> str:
    if match_kind == "numbered":
        return "matched explicit question number anchor"
    if match_kind == "question_text":
        return "matched question text anchor"
    if match_kind == "fuzzy":
        return "matched fuzzy question text anchor"
    return "no answer mapped"


def _sequential_fallback(pages, questions) -> AnswerMap:
    if not questions:
        return {}
    lines = []
    for page in pages:
        page_number = int(page.get("page") or page.get("page_number") or 0)
        for line in str(page.get("text") or "").splitlines():
            cleaned = _clean_answer_text(line)
            if cleaned:
                lines.append({"page": page_number, "text": cleaned})
    if len(lines) < len(questions):
        return {}
    results: AnswerMap = {}
    for question, line in zip(questions, lines):
        results[question.id] = {
            "answer_text": line["text"],
            "confidence": 0.48,
            "page_numbers": [line["page"]] if line["page"] else [],
            "match_tier": "sequential_fallback",
            "mapping_reason": "mapped by answer order because no reliable anchors were found",
        }
    return results
