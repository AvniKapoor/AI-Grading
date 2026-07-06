import logging
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.main import app
from app.ocr.diagnostics import get_correlation_id, get_request_type


def test_ocr_lab_extract_single_file(monkeypatch) -> None:
    async def fake_extract_batch(self, files, language, subject=None):  # noqa: ANN001
        assert len(files) == 1
        return {
            "status": "completed",
            "language": language or "en",
            "selected_subject": subject,
            "run_count": 1,
            "success_count": 1,
            "failure_count": 0,
            "runs": [
                {
                    "run_id": "run-1",
                    "filename": files[0].filename,
                    "status": "completed",
                    "language": language or "en",
                    "selected_subject": subject,
                    "detected_language": "en",
                    "page_count": 1,
                    "ocr_confidence": 0.91,
                    "duration_ms": 120,
                    "error": None,
                    "pages": [
                        {
                            "page": 1,
                            "ocr_text": "விடை",
                            "cleaned_text": "விடை",
                            "text_length": 4,
                            "average_confidence": 0.91,
                            "preprocessing": "grayscale",
                            "rotation": 0,
                            "selected_variant": "grayscale",
                            "detected_anchors": ["1"],
                            "original_image_url": "/api/ocr-lab/image/run-1?page=1&kind=source",
                            "processed_image_url": "/api/ocr-lab/image/run-1?page=1&kind=processed",
                            "original_image_path": "uploads/sheet1.png",
                            "processed_image_path": "processed/sheet1_page_1_grayscale.png",
                            "variants": [
                                {
                                    "preprocessing": "grayscale",
                                    "confidence": 0.91,
                                    "text_length": 4,
                                    "selected_language": "ta",
                                    "detected_language": "ta",
                                    "script_char_count": 4,
                                    "script_ratio": 1.0,
                                    "lexical_char_count": 4,
                                    "lexical_ratio": 1.0,
                                    "anchor_only": False,
                                    "selection_debug": {"mode": "language_aware"},
                                }
                            ],
                            "answer_blocks": [],
                            "raw_answer_blocks": [],
                            "cleanup_corrections": [],
                            "merged_anchors": [],
                            "repaired_anchors": [],
                            "rejected_anchors": [],
                            "reconstructed_lines": [{"id": 1, "text": "விடை", "bbox": [0, 0, 10, 10], "confidence": 0.91, "reading_order": 1, "source_block_orders": [1]}],
                            "layout_blocks": [{"id": 1, "block_type": "paragraph", "line_ids": [1], "reconstructed_text": "விடை", "bbox": [0, 0, 10, 10], "confidence": 0.91, "reading_order": 1, "metadata": {}}],
                            "layout_page": {"page_number": 1, "lines": [], "blocks": [], "reading_order": [1]},
                            "projected_raw_text": "விடை",
                            "projected_cleaned_text": "விடை",
                            "layout_metrics": {"layout_continuity_score": 1.0},
                            "cleanup_mode": "page_minimal",
                            "selected_language": "ta",
                            "selected_subject": subject,
                            "detected_language": "ta",
                            "structured_json": {"full_text": "விடை"},
                            "questions": [],
                            "answers": [],
                            "tables": [],
                            "equations": [],
                            "chemical_equations": [],
                            "scientific_notation": [],
                            "diagrams": [],
                            "crop_regions": [],
                            "ocr_engine": "qwen3-vl:8b",
                        }
                    ],
                }
            ],
        }

    monkeypatch.setattr("app.api.routes.OCRLabService.extract_batch", fake_extract_batch)
    client = TestClient(app)
    response = client.post(
        "/ocr-lab/extract",
        files=[("files", ("sheet1.png", BytesIO(b"img"), "image/png"))],
        data={"language": "ta"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["run_count"] == 1
    assert body["success_count"] == 1
    assert body["runs"][0]["filename"] == "sheet1.png"
    assert body["runs"][0]["language"] == "ta"
    assert body["runs"][0]["selected_subject"] is None
    assert body["runs"][0]["pages"][0]["selected_language"] == "ta"
    assert body["runs"][0]["pages"][0]["variants"][0]["script_char_count"] == 4
    assert body["runs"][0]["pages"][0]["variants"][0]["selection_debug"]["mode"] == "language_aware"
    assert body["runs"][0]["pages"][0]["cleanup_mode"] == "page_minimal"
    assert body["runs"][0]["pages"][0]["reconstructed_lines"][0]["text"] == "விடை"
    assert body["runs"][0]["pages"][0]["layout_blocks"][0]["block_type"] == "paragraph"


def test_ocr_lab_extract_passes_subject(monkeypatch) -> None:
    async def fake_extract_batch(self, files, language, subject=None):  # noqa: ANN001
        assert subject == "Physics"
        return {
            "status": "completed",
            "language": language or "en",
            "selected_subject": subject,
            "run_count": 1,
            "success_count": 1,
            "failure_count": 0,
            "runs": [{
                "run_id": "run-1",
                "filename": files[0].filename,
                "status": "completed",
                "language": language or "en",
                "selected_subject": subject,
                "detected_language": "en",
                "page_count": 1,
                "ocr_confidence": 0.9,
                "duration_ms": 100,
                "error": None,
                "pages": [{
                    "page": 1,
                    "ocr_text": "Physics",
                    "cleaned_text": "Physics",
                    "text_length": 7,
                    "average_confidence": 0.9,
                    "preprocessing": "qwen",
                    "rotation": 0,
                    "selected_variant": "qwen",
                    "detected_anchors": [],
                    "original_image_url": "/api/ocr-lab/image/run-1?page=1&kind=source",
                    "processed_image_url": "/api/ocr-lab/image/run-1?page=1&kind=processed",
                    "original_image_path": "uploads/physics.png",
                    "processed_image_path": "processed/physics.png",
                    "variants": [],
                    "answer_blocks": [],
                    "raw_answer_blocks": [],
                    "cleanup_corrections": [],
                    "merged_anchors": [],
                    "repaired_anchors": [],
                    "rejected_anchors": [],
                    "reconstructed_lines": [],
                    "layout_blocks": [],
                    "layout_page": {},
                    "projected_raw_text": "Physics",
                    "projected_cleaned_text": "Physics",
                    "layout_metrics": {},
                    "cleanup_mode": "json_projection",
                    "selected_language": "en",
                    "selected_subject": subject,
                    "detected_language": "en",
                    "structured_json": {"full_text": "Physics"},
                    "questions": [],
                    "answers": [],
                    "tables": [],
                    "equations": [],
                    "chemical_equations": [],
                    "scientific_notation": [],
                    "diagrams": [],
                    "crop_regions": [],
                    "ocr_engine": "ydeepak2310/sarvam-30b-IQ2_M:latest",
                }],
            }],
        }

    monkeypatch.setattr("app.api.routes.OCRLabService.extract_batch", fake_extract_batch)
    client = TestClient(app)
    response = client.post(
        "/ocr-lab/extract",
        files=[("files", ("physics.png", BytesIO(b"img"), "image/png"))],
        data={"language": "en", "subject": "Physics"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["selected_subject"] == "Physics"
    assert body["runs"][0]["selected_subject"] == "Physics"
    assert body["runs"][0]["pages"][0]["selected_subject"] == "Physics"


def test_ocr_lab_extract_multiple_files_partial_failure(monkeypatch) -> None:
    async def fake_extract_batch(self, files, language, subject=None):  # noqa: ANN001
        return {
            "status": "partial_success",
            "language": language or "mixed",
            "run_count": 2,
            "success_count": 1,
            "failure_count": 1,
            "runs": [
                {
                    "run_id": "ok-1",
                    "filename": files[0].filename,
                    "status": "completed",
                    "language": language or "mixed",
                    "detected_language": "hi",
                    "page_count": 2,
                    "ocr_confidence": 0.89,
                    "duration_ms": 200,
                    "error": None,
                    "pages": [],
                },
                {
                    "run_id": "bad-1",
                    "filename": files[1].filename,
                    "status": "failed",
                    "language": language or "mixed",
                    "detected_language": None,
                    "page_count": 0,
                    "ocr_confidence": None,
                    "duration_ms": 10,
                    "error": "Unsupported file",
                    "pages": [],
                },
            ],
        }

    monkeypatch.setattr("app.api.routes.OCRLabService.extract_batch", fake_extract_batch)
    client = TestClient(app)
    response = client.post(
        "/ocr-lab/extract",
        files=[
            ("files", ("sheet1.pdf", BytesIO(b"pdf"), "application/pdf")),
            ("files", ("sheet2.txt", BytesIO(b"txt"), "text/plain")),
        ],
        data={"language": "mixed"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "partial_success"
    assert body["failure_count"] == 1
    assert body["runs"][1]["status"] == "failed"
    assert body["runs"][1]["error"] == "Unsupported file"


def test_ocr_lab_image_not_found(monkeypatch) -> None:
    def fake_resolve_image(self, run_id, page, kind):  # noqa: ANN001
        raise FileNotFoundError("OCR lab run not found")

    monkeypatch.setattr("app.api.routes.OCRLabService.resolve_image", fake_resolve_image)
    client = TestClient(app)
    response = client.get("/ocr-lab/image/missing?page=1&kind=processed")
    assert response.status_code == 404
    assert response.json() == {"detail": "OCR lab run not found"}


def test_ocr_lab_extract_requires_at_least_one_file() -> None:
    client = TestClient(app)
    response = client.post("/ocr-lab/extract", data={"language": "ta"})

    assert response.status_code == 400
    assert response.json() == {"detail": 'At least one file is required in "files" or "file".'}


def test_ocr_lab_extract_accepts_single_file_field(monkeypatch) -> None:
    async def fake_extract_batch(self, files, language, subject=None):  # noqa: ANN001
        assert len(files) == 1
        assert files[0].filename == "sheet1.png"
        return {
            "status": "completed",
            "language": language or "en",
            "run_count": 1,
            "success_count": 1,
            "failure_count": 0,
            "runs": [],
        }

    monkeypatch.setattr("app.api.routes.OCRLabService.extract_batch", fake_extract_batch)
    client = TestClient(app)
    response = client.post(
        "/ocr-lab/extract",
        files=[("file", ("sheet1.png", BytesIO(b"img"), "image/png"))],
        data={"language": "ta"},
    )

    assert response.status_code == 200


def test_ocr_lab_image_returns_file(monkeypatch, tmp_path: Path) -> None:
    image_path = tmp_path / "page.png"
    image_path.write_bytes(b"fake-image")

    def fake_resolve_image(self, run_id, page, kind):  # noqa: ANN001
        return image_path

    monkeypatch.setattr("app.api.routes.OCRLabService.resolve_image", fake_resolve_image)
    client = TestClient(app)
    response = client.get("/ocr-lab/image/run-1?page=1&kind=source")
    assert response.status_code == 200
    assert response.content == b"fake-image"


def test_ocr_lab_route_propagates_one_correlation_id(monkeypatch, caplog) -> None:
    async def fake_extract_batch(self, files, language, subject=None):  # noqa: ANN001
        logging.getLogger("app.api.routes").info(
            "test_ocr_lab_context correlation_id=%s request_type=%s files=%s language=%s",
            get_correlation_id(),
            get_request_type(),
            len(files),
            language,
        )
        return {
            "status": "completed",
            "language": language or "en",
            "run_count": 1,
            "success_count": 1,
            "failure_count": 0,
            "runs": [],
        }

    monkeypatch.setattr("app.api.routes.OCRLabService.extract_batch", fake_extract_batch)
    client = TestClient(app)
    with caplog.at_level(logging.INFO):
        response = client.post(
            "/ocr-lab/extract",
            files=[("files", ("sheet1.png", BytesIO(b"img"), "image/png"))],
            data={"language": "ta"},
        )
    assert response.status_code == 200
    request_logs = [record.message for record in caplog.records if "correlation_id=" in record.message]
    assert any("ocr.request_received" in message for message in request_logs)
    assert any("test_ocr_lab_context correlation_id=" in message for message in request_logs)
