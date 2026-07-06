from types import SimpleNamespace

from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api.routes import get_db
from app.main import app
from app.services.platform import ExtractionError


def test_extract_answers_missing_submission_returns_json(monkeypatch) -> None:
    async def fake_submission_or_404(db, submission_id):  # noqa: ANN001
        raise HTTPException(status_code=404, detail="Submission not found")

    monkeypatch.setattr("app.api.routes.submission_or_404", fake_submission_or_404)
    client = TestClient(app)

    response = client.post("/submission/999/extract-answers", headers={"Origin": "http://localhost:5173"})

    assert response.status_code == 404
    assert response.json() == {"detail": "Submission not found"}
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_extract_answers_missing_file_returns_json(monkeypatch) -> None:
    async def fake_submission_or_404(db, submission_id):  # noqa: ANN001
        return SimpleNamespace(id=submission_id)

    async def fake_extract_answers(self, db, submission):  # noqa: ANN001
        raise ExtractionError(status_code=400, phase="File verification", detail="Submission file is missing on disk.")

    monkeypatch.setattr("app.api.routes.submission_or_404", fake_submission_or_404)
    monkeypatch.setattr("app.api.routes.SubmissionService.extract_answers", fake_extract_answers)
    client = TestClient(app)

    response = client.post("/submission/3/extract-answers", headers={"Origin": "http://localhost:5173"})

    assert response.status_code == 400
    assert response.json() == {"detail": "Submission file is missing on disk."}
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_extract_answers_unsupported_type_returns_json(monkeypatch) -> None:
    async def fake_submission_or_404(db, submission_id):  # noqa: ANN001
        return SimpleNamespace(id=submission_id)

    async def fake_extract_answers(self, db, submission):  # noqa: ANN001
        raise ExtractionError(
            status_code=415,
            phase="File verification",
            detail="Unsupported submission file type. Only PDF, PNG, JPG, and JPEG are supported.",
        )

    monkeypatch.setattr("app.api.routes.submission_or_404", fake_submission_or_404)
    monkeypatch.setattr("app.api.routes.SubmissionService.extract_answers", fake_extract_answers)
    client = TestClient(app)

    response = client.post("/submission/3/extract-answers", headers={"Origin": "http://localhost:5173"})

    assert response.status_code == 415
    assert response.json()["detail"].startswith("Unsupported submission file type")


def test_extract_answers_ocr_empty_returns_json(monkeypatch) -> None:
    async def fake_submission_or_404(db, submission_id):  # noqa: ANN001
        return SimpleNamespace(id=submission_id)

    async def fake_extract_answers(self, db, submission):  # noqa: ANN001
        raise ExtractionError(status_code=422, phase="Running OCR", detail="OCR text is empty for this submission.")

    monkeypatch.setattr("app.api.routes.submission_or_404", fake_submission_or_404)
    monkeypatch.setattr("app.api.routes.SubmissionService.extract_answers", fake_extract_answers)
    client = TestClient(app)

    response = client.post("/submission/3/extract-answers", headers={"Origin": "http://localhost:5173"})

    assert response.status_code == 422
    assert response.json() == {"detail": "OCR text is empty for this submission."}


def test_extract_answers_success_returns_structured_json(monkeypatch) -> None:
    async def fake_submission_or_404(db, submission_id):  # noqa: ANN001
        return SimpleNamespace(id=submission_id)

    async def fake_extract_answers(self, db, submission):  # noqa: ANN001
        return {
            "submission_id": submission.id,
            "status": "answers_matched",
            "answers": [
                {
                    "id": 1,
                    "submission_id": submission.id,
                    "question_id": 10,
                    "question_number": "1",
                    "question_text": "What is photosynthesis?",
                    "answer_text": "Student answer",
                    "mapping_confidence": 0.8,
                    "page_references": [1],
                    "match_tier": "llm",
                    "mapping_reason": "semantic match from OCR text",
                }
            ],
        }

    monkeypatch.setattr("app.api.routes.submission_or_404", fake_submission_or_404)
    monkeypatch.setattr("app.api.routes.SubmissionService.extract_answers", fake_extract_answers)
    client = TestClient(app)

    response = client.post("/submission/3/extract-answers", headers={"Origin": "http://localhost:5173"})

    assert response.status_code == 200
    assert response.json() == {
        "submission_id": 3,
        "status": "answers_matched",
        "answers": [
                {
                    "id": 1,
                    "submission_id": 3,
                    "question_id": 10,
                    "question_number": "1",
                    "display_number": None,
                    "question_text": "What is photosynthesis?",
                    "raw_answer_text": "",
                    "answer_text": "Student answer",
                    "confidence": None,
                "mapping_confidence": 0.8,
                "page_numbers": [],
                "page_references": [1],
                "match_tier": "llm",
                "mapping_reason": "semantic match from OCR text",
            }
        ],
    }


def test_submission_ocr_debug_returns_page_summary(monkeypatch) -> None:
    class FakeScalarResult:
        def __init__(self, rows):
            self._rows = rows

        def all(self):
            return self._rows

    class FakeDB:
        async def scalars(self, query):  # noqa: ANN001
            return FakeScalarResult(
                [
                    SimpleNamespace(
                        page_number=1,
                        text="Detected answer text",
                        confidence=0.92,
                        layout_json={
                            "text_length": 20,
                            "preprocessing": "adaptive_threshold",
                            "source_image_path": "/tmp/page1.png",
                            "processed_image_path": "/tmp/page1_adaptive.png",
                            "ocr_runs": [{"preprocessing": "adaptive_threshold", "confidence": 0.92, "text_length": 20}],
                            "reconstructed_lines": [{"id": 1, "text": "Detected answer text", "bbox": [0, 0, 10, 10], "confidence": 0.92, "reading_order": 1, "source_block_orders": [1]}],
                            "layout_blocks": [{"id": 1, "block_type": "paragraph", "line_ids": [1], "reconstructed_text": "Detected answer text", "bbox": [0, 0, 10, 10], "confidence": 0.92, "reading_order": 1, "metadata": {}}],
                            "layout_page": {"page_number": 1, "lines": [], "blocks": [], "reading_order": [1]},
                            "projected_raw_text": "Detected answer text",
                            "projected_cleaned_text": "Detected answer text",
                            "layout_metrics": {"layout_continuity_score": 1.0},
                            "cleanup_mode": "page_minimal",
                        },
                    )
                ]
            )

    async def fake_submission_or_404(db, submission_id):  # noqa: ANN001
        return SimpleNamespace(id=submission_id)

    async def fake_get_db():  # noqa: ANN001
        yield FakeDB()

    monkeypatch.setattr("app.api.routes.submission_or_404", fake_submission_or_404)
    app.dependency_overrides.clear()
    app.dependency_overrides[get_db] = fake_get_db
    client = TestClient(app)

    response = client.get("/submission/3/ocr-debug", headers={"Origin": "http://localhost:5173"})

    app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json() == {
        "submission_id": 3,
        "pages": [
                    {
                        "page": 1,
                        "ocr_text": "Detected answer text",
                        "cleaned_text": "Detected answer text",
                        "text_length": 20,
                        "average_confidence": 0.92,
                    "preprocessing": "adaptive_threshold",
                    "rotation": 0,
                    "selected_variant": "adaptive_threshold",
                    "detected_anchors": [],
                    "original_image_path": "/tmp/page1.png",
                    "processed_image_path": "/tmp/page1_adaptive.png",
                    "original_image_url": "/api/submission/3/ocr-debug-image?page=1&kind=source",
                        "processed_image_url": "/api/submission/3/ocr-debug-image?page=1&kind=processed",
                        "variants": [{"preprocessing": "adaptive_threshold", "confidence": 0.92, "text_length": 20}],
                        "answer_blocks": [],
                        "raw_answer_blocks": [],
                        "cleanup_corrections": [],
                        "merged_anchors": [],
                        "repaired_anchors": [],
                        "rejected_anchors": [],
                        "reconstructed_lines": [{"id": 1, "text": "Detected answer text", "bbox": [0, 0, 10, 10], "confidence": 0.92, "reading_order": 1, "source_block_orders": [1]}],
                        "layout_blocks": [{"id": 1, "block_type": "paragraph", "line_ids": [1], "reconstructed_text": "Detected answer text", "bbox": [0, 0, 10, 10], "confidence": 0.92, "reading_order": 1, "metadata": {}}],
                        "layout_page": {"page_number": 1, "lines": [], "blocks": [], "reading_order": [1]},
                        "projected_raw_text": "Detected answer text",
                        "projected_cleaned_text": "Detected answer text",
                        "layout_metrics": {"layout_continuity_score": 1.0},
                        "merged_blocks": [],
                        "region_runs": [],
                        "merge_diagnostics": {},
                        "region_coverage": {},
                        "vision_assist_used": False,
                        "vision_regions": [],
                        "vision_merge_diagnostics": {},
                        "timing_breakdown": {},
                        "candidate_run_count": 0,
                        "fallback_used": False,
                        "diagram_regions": [],
                        "cleanup_mode": "page_minimal",
                    }
                ],
            }
