# Answer Mapping Pipeline Improvements

## Problem Statement

OCR was working and extracting real handwritten text, but answer mapping still showed **"No answer mapped"** even though OCR text contained answers.

## Root Cause Analysis

The original `match_answer_blocks()` function in `app/grading/matcher.py` had critical limitations:

1. **Only number-prefix anchoring**: It matched only `1.`, `2.`, etc. prefixes. If handwriting OCR didn't include the question number at the start of each line, no match occurred.

2. **No question-text-based segmentation**: When question numbers were missing from OCR output, the system had no fallback to locate where one answer ended and the next began.

3. **Single-pass strategy**: One match method with no tiered fallback — if regex failed, the answer was lost.

4. **Confidence not tiered**: No differentiation between strong regex matches (should be 0.95–0.99) and weak/LLM matches (should be 0.70–0.90).

## Changes Made

### Tier 1: Numbered-Anchor Matching (`_match_numbered_anchors`)
- **Confidence**: 0.95–0.99
- **When used**: OCR text contains `1. ...`, `2. ...` style numbering
- **Pattern**: Matches answer numbers optionally prefixed with `Answer`, `Ans`, `Question`, `Q`
- **Example**:
  ```
  OCR: "1. Photosynthesis uses light to make food."
  → Q1 mapped to "Photosynthesis uses light to make food." with confidence 0.97
  ```

### Tier 2: Question-Text Anchor Matching (`_match_by_question_text`)
- **Confidence**: 0.85–0.95
- **When used**: Numbered anchors missing but question text appears in OCR
- **How it works**:
  1. Normalizes each question's text (collapses whitespace, strips trailing punctuation)
  2. Builds regex patterns from actual question text
  3. Scans every OCR line for a match
  4. Once found, extracts everything between this question's line and the next question's line
- **Example**:
  ```
  OCR: "What is the capital of France?\nParis\nName two types of clouds.\nCumulus and stratus"
  → Q1 ("What is the capital of France?") → "Paris" with confidence 0.85
  → Q2 ("Name two types of clouds.") → "Cumulus and stratus" with confidence 0.85
  ```

### Tier 3: Fuzzy Question-Text Matching (`_match_fuzzy_question_text`)
- **Confidence**: 0.70–0.90
- **When used**: Text differs slightly from stored question (OCR errors, paraphrase)
- **How it works**:
  1. Normalizes question text
  2. Uses `difflib.SequenceMatcher` to find best fuzzy match against every OCR line
  3. Threshold: score ≥ 0.6
  4. Falls back to segment extraction like Tier 2
- **Example**:
  ```
  Stored Q: "Explain the water cycle."
  OCR line: "Explain water cycle."  ← missing "the"
  → Fuzzy score ~0.92, match accepted
  → Answer extracted between this and next anchored question
  ```

### Confidence Tier Rules

| Condition | Confidence |
|-----------|-----------|
| Numbered anchor + answer ≥ 25 chars | 0.97 |
| Numbered anchor + answer ≥ 8 chars | 0.95 |
| Question-text anchor + answer ≥ 25 chars | 0.92 |
| Question-text anchor + answer ≥ 8 chars | 0.85 |
| Fuzzy match + answer ≥ 25 chars | 0.85 |
| Fuzzy match + answer ≥ 8 chars | 0.80 |
| Empty answer / no match | 0.08 |

**Rule: Never return empty answer with high confidence.** Empty answers are always capped at ≤ 0.10.

### Deduplication
- Only the **first** anchor per question is used (reading order)
- Prevents duplicate matches when question text appears multiple times

### Answer Extraction Logic
- For numbered anchors: remainder of the matched line is included in the answer, then all lines until the next anchor
- For question-text/fuzzy anchors: the matched line IS the question itself, so it's skipped; answer starts from the next line

## Files Modified

| File | Changes |
|------|---------|
| `app/grading/matcher.py` | Complete rewrite with 3-phase matching, tiered confidence, fuzzy matching, deduplication |
| `tests/test_answer_matching.py` | Added 6 new tests for question-text, fuzzy, mixed, and confidence tier scenarios |

## New Test Cases Added

1. `test_match_by_question_text_when_numbered_anchor_missing` — validates Tier 2
2. `test_fuzzy_matching_when_text_differs_slightly` — validates Tier 3
3. `test_mixed_numbered_and_question_text_mapping` — validates tier priority
4. `test_confidence_tier_numbered_anchor` — validates 0.95–0.99 range
5. `test_confidence_tier_empty_answer` — validates ≤ 0.10 for missing
6. `test_between_question_extraction_primary_scenario` — validates primary use case

## Backward Compatibility

- All existing tests pass (15/15)
- Existing APIs unchanged: `match_answer_blocks()`, `match_answers_to_questions()`
- Return dict structure unchanged: `{question_id: {"answer_text", "confidence", "page_numbers"}}`
- Database models unchanged
- No migrations required

## Known Limitations / Future Work

- LLM fallback mapping exists in `platform.py` (`_llm_map_answers`) but is not yet wired into `match_answer_blocks`. When regex + fuzzy both fail, the current pipeline returns low-confidence empty answers. LLM integration can be added as Tier 4.
- Fuzzy threshold 0.6 is conservative; can be tuned per dataset.
- Question-text regex assumes questions appear on a single line. Multi-line questions need additional preprocessing.
