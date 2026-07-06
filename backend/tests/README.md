# Testing Guide — AI Grade Backend

## Overview

The test suite validates the core components of the AI-powered grading pipeline: **OCR → Answer Extraction → Answer Mapping → Grading → Approval**, along with supporting utilities like lesson planner imports and pipeline monitoring.

## Test Files

| Test File | Covers | Key Behaviours |
|---|---|---|
| `test_answer_block_extractor.py` | `answer_block_extractor.py` `grading/matcher.py` | Anchor-based answer extraction (`1)`, `2)`, `MCQ-1`, multilingual anchors); multi-page continuation; type-prefixed anchors (MCQ, VSA, SA, LA); integration with `match_answer_blocks()` |
| `test_answer_matching.py` | `grading/matcher.py` | 3-tier matching strategy: numbered anchors (0.95–0.99), question-text anchors (0.85–0.95), fuzzy matching (0.70–0.90); board-style subquestions (`1(a)`, `1(b)(i)`); multi-page continuation; multilingual labels (English, Hindi, Tamil) |
| `test_submission_upload_route.py` | `api/routes.py` `services/platform.py` | Submission upload endpoint; CORS headers; 404 for invalid assessment; 422 for missing file; 500 on DB failure; service-layer rollback on commit failure; pipeline logging resilience |
| `test_submission_extract_route.py` | `api/routes.py` `services/platform.py` | `/submission/{id}/extract-answers` endpoint; error propagation (404, 400, 415, 422); successful answer extraction with structured JSON response; `/submission/{id}/ocr-debug` endpoint |
| `test_submission_sequential_routes.py` | `api/routes.py` `services/platform.py` | Sequential pipeline endpoints (`/extract`, `/map`); 404 for missing submission; 422 when OCR not run before mapping; log file listing and reading; OCR debug image serving; file log writer |
| `test_submission_mapping_helpers.py` | `services/platform.py` | Internal helpers: `_normalize_answer_text`, `_extract_candidate_segments`, `_chunk_questions`, `_bounded_mapping_confidence`, `_regex_map_answers`; LLM fallback mapping (Tier 4); LLM doesn't overwrite high-confidence numbered matches; empty LLM → low confidence; multi-page LLM mapping; repeated question text handling; board-style subquestion mapping; MCQ deterministic grading without LLM; approval flow |
| `test_pipeline_monitoring.py` | `services/monitoring_service.py` `services/platform.py` | Pipeline stage tracking (start → complete/fail); duration measurement; metadata/confidence tracking; graceful noop when pipeline tables unavailable; `performance_analytics()` aggregation; API routes for pipeline runs, submission pipeline, and analytics |
| `test_paddle_service.py` | `ocr/paddle_service.py` | `remove_borders()` preserves top margin; `preprocess_image()` returns all required variants (original, grayscale, contrast_enhanced, adaptive_threshold, sharpened) |
| `test_multilingual_prompts.py` | `llm/prompts.py` | Question extraction prompt includes language; rubric prompt includes language; mapping prompt includes language + English/Hindi/Tamil guidance; grading prompt includes language + semantic meaning rule |
| `test_lesson_planner_import.py` | `services/lesson_planner_service.py` | Normalizes sections, answers, case studies, and summary; preview route rejects invalid JSON; preview doesn't require DB; import creates Assessment, AssessmentSection, Question, and Rubric objects; serialization of source_type/language fields; explicit language override |

## Running Tests

```bash
# From the backend/ directory
cd backend

# Run all tests
python -m pytest

# Run with verbose output
python -m pytest -v

# Run a specific test file
python -m pytest tests/test_answer_block_extractor.py -v

# Run a specific test function
python -m pytest tests/test_answer_matching.py::test_match_answers_to_numbered_questions -v

# Run with coverage report
python -m pytest --cov=app --cov-report=term-missing

# Run tests matching a keyword
python -m pytest -k "multilingual"

# Run tests and stop on first failure
python -m pytest -x
```

## Configuration

Test settings are defined in `backend/pytest.ini`:

```ini
[pytest]
pythonpath = .
testpaths = tests
```

- `pythonpath = .` — ensures `app.*` imports resolve from the `backend/` directory
- `testpaths = tests` — limits auto-discovery to the `tests/` directory

## Architecture & Test Patterns

### 1. Mocking Strategy

Most tests avoid database dependencies by using **monkeypatching** or **fake/dummy objects**.

**Monkeypatching route dependencies:**
```python
async def fake_submission_or_404(db, submission_id):
    return SimpleNamespace(id=submission_id)

monkeypatch.setattr("app.api.routes.submission_or_404", fake_submission_or_404)
```

**Fake database objects:**
```python
class FakeDB:
    def __init__(self, scalar_rows=None):
        self.added = []
        self.committed = False

    def add(self, row):
        self.added.append(row)

    async def flush(self):
        for index, row in enumerate(self.added, start=1):
            if getattr(row, "id", None) is None:
                row.id = index

    async def commit(self):
        self.committed = True
```

Different test files define their own `FakeDB` tailored to the queries they need to support:
- `test_submission_upload_route.py` — `add`, `flush`, `commit`, `rollback`, `refresh`, `get`
- `test_pipeline_monitoring.py` — `add`, `flush`, `get`, `scalars` (raises on unexpected calls)
- `test_submission_mapping_helpers.py` — `scalars`, `scalar`, `execute`, `add`, `flush`, `commit`, `rollback`, `refresh`

### 2. API Route Testing

API route tests use **FastAPI's `TestClient`** with monkeypatched route helpers:

```python
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

response = client.post("/submission/upload",
    data={"assessment_id": "3", "student_name": "Avni"},
    files={"file": ("scan1.pdf", b"pdf-bytes", "application/pdf")},
    headers={"Origin": "http://localhost:5173"},
)

assert response.status_code == 200
assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
```

For routes that require a DB session, override the `get_db` dependency:

```python
from app.api.routes import get_db

async def fake_get_db():
    yield FakeDB()

app.dependency_overrides[get_db] = fake_get_db
# ... test ...
app.dependency_overrides.clear()
```

### 3. LLM Mocking

Mapping and grading tests use a `FakeLLM` that returns a fixed payload without making real API calls:

```python
class FakeLLM:
    def __init__(self, payload):
        self.payload = payload
        self.calls = 0

    async def json(self, *args, **kwargs):
        self.calls += 1
        return self.payload

    async def json_with_telemetry(self, *args, **kwargs):
        self.calls += 1
        return self.payload, {"model": "fake-llm", "latency_ms": 12, ...}
```

### 4. Null Monitor for Pipeline Tracking

A `NullMonitor` is used when pipeline monitoring is not the focus of the test:

```python
class NullMonitor:
    async def get_or_create_pipeline(self, db, submission_id, assessment_id):
        return SimpleNamespace(id=1)

    def stage(self, db, pipeline_run_id, stage, **kwargs):
        return _NullStage()
```

### 5. Answer Matching Confidence Tiers

| Tier | Method | Confidence Range | Condition |
|---|---|---|---|
| 1 | Numbered anchor | 0.95–0.99 | OCR has `1.`, `2.`, etc. |
| 2 | Question-text anchor | 0.85–0.95 | OCR contains question text verbatim |
| 3 | Fuzzy match | 0.70–0.90 | OCR text differs slightly from stored question |
| 4 | LLM fallback | varies | Regex + fuzzy both fail; LLM maps semantically |
| — | Missing / empty | ≤ 0.10 | No answer found |

## Test Coverage Summary

Approximately **70+ test functions** across 10 files covering:

- **Answer Extraction**: numbered, dotted, type-prefixed, multilingual, multi-page, empty
- **Answer Matching**: numbered anchors, question-text, fuzzy, mixed, board-style subquestions, multi-page, blank answers, sequential fallback, missing detection, multilingual labels
- **API Routes**: upload (valid, invalid, missing file, DB failure), extract (success, missing, missing file, unsupported type, empty OCR), map (success, pre-OCR), pipeline runs, analytics, logs, OCR debug
- **Service Layer**: upload pipeline (rollback, readback, commit failure, pipeline logging failure), mapping helpers (normalize, extract segments, chunking, confidence bounding, regex mapping, LLM fallback), grading (deterministic MCQ, LLM-based short/long), approval
- **Pipeline Monitoring**: stage lifecycle, performance aggregation, graceful degradation without tables
- **OCR Service**: border removal, preprocessing variants
- **LLM Prompts**: language inclusion in all prompt templates
- **Lesson Planner**: preview normalization, import object creation, serialization

## Key Behaviours Validated

1. **Answer blocks take priority** — structured blocks override raw OCR text when both are available
2. **No fabricated answers** — if only the first answer is present, later ones are flagged as missing
3. **No duplicate pages** — page numbers are deduplicated and sorted
4. **Unanchored text** — maps sequentially with low confidence (0.40–0.55) as `sequential_fallback`
5. **Multi-page continuation** — text after a numbered anchor on the next page stays with the same question
6. **LLM doesn't overwrite** — a high-confidence numbered match (≥0.95) prevents LLM fallback from running
7. **Empty answers → low confidence** — even if LLM returns high confidence, empty text is capped ≤ 0.10
8. **MCQ grading is deterministic** — correct_option matching happens without LLM calls
9. **Pipeline monitoring is optional** — service succeeds even if pipeline logging fails or tables are unavailable
10. **CORS headers** — all API responses include `access-control-allow-origin`