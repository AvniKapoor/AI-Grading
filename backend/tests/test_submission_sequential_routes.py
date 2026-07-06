from pathlib import Path
from types import SimpleNamespace

from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.main import app
from app.services.platform import SubmissionService


def test_extract_alias_route_returns_structured_ocr_payload(monkeypatch) -> None:
    async def fake_submission_or_404(db, submission_id):  # noqa: ANN001
        return SimpleNamespace(id=submission_id)

    async def fake_extract_ocr(self, db, submission):  # noqa: ANN001
        return {
            "submission_id": submission.id,
            "status": "ocr_complete",
            "page_count": 1,
            "ocr_confidence": 0.98,
            "duration_ms": 1200,
            "pages": [
                {
                    "page": 1,
                    "ocr_text": "Detected answer",
                    "text_length": 15,
                    "average_confidence": 0.98,
                    "preprocessing": "adaptive_threshold",
                    "original_image_url": "/api/submission/7/ocr-debug-image?page=1&kind=source",
                    "processed_image_url": "/api/submission/7/ocr-debug-image?page=1&kind=processed",
                    "original_image_path": "/tmp/page1.png",
                    "processed_image_path": "/tmp/page1_adaptive.png",
                    "variants": [],
                }
            ],
        }

    monkeypatch.setattr("app.api.routes.submission_or_404", fake_submission_or_404)
    monkeypatch.setattr("app.api.routes.SubmissionService.extract_ocr", fake_extract_ocr)
    client = TestClient(app)

    response = client.post("/submission/7/extract", headers={"Origin": "http://localhost:5173"})

    assert response.status_code == 200
    assert response.json()["submission_id"] == 7
    assert response.json()["status"] == "ocr_complete"
    assert response.json()["page_count"] == 1
    assert response.json()["pages"][0]["processed_image_url"].endswith("kind=processed")


def test_extract_route_missing_submission_returns_404(monkeypatch) -> None:
    async def fake_submission_or_404(db, submission_id):  # noqa: ANN001
        raise HTTPException(status_code=404, detail="Submission not found")

    monkeypatch.setattr("app.api.routes.submission_or_404", fake_submission_or_404)
    client = TestClient(app)

    response = client.post("/submission/999/extract", headers={"Origin": "http://localhost:5173"})

    assert response.status_code == 404
    assert response.json() == {"detail": "Submission not found"}


def test_map_route_without_ocr_rows_returns_422(monkeypatch) -> None:
    async def fake_submission_or_404(db, submission_id):  # noqa: ANN001
        return SimpleNamespace(id=submission_id)

    async def fake_map_answers(self, db, submission):  # noqa: ANN001
        raise RuntimeError("OCR results are required before answer mapping.")

    monkeypatch.setattr("app.api.routes.submission_or_404", fake_submission_or_404)
    monkeypatch.setattr("app.api.routes.SubmissionService.map_answers", fake_map_answers)
    client = TestClient(app)

    response = client.post("/submission/11/map", headers={"Origin": "http://localhost:5173"})

    assert response.status_code == 422
    assert response.json() == {"detail": "OCR results are required before answer mapping."}


def test_map_route_returns_structured_answers(monkeypatch) -> None:
    async def fake_submission_or_404(db, submission_id):  # noqa: ANN001
        return SimpleNamespace(id=submission_id)

    async def fake_map_answers(self, db, submission):  # noqa: ANN001
        return {
            "submission_id": submission.id,
            "status": "answers_matched",
            "answers": [
                {
                    "id": 3,
                    "submission_id": submission.id,
                    "question_id": 1,
                    "question_number": "1",
                    "display_number": "1",
                    "question_text": "Define cell",
                    "answer_text": "Cell is the basic unit of life.",
                    "confidence": 0.97,
                    "mapping_confidence": 0.97,
                    "page_numbers": [1],
                    "page_references": [1],
                    "match_tier": "numbered",
                    "mapping_reason": "numbered answer anchor",
                }
            ],
        }

    monkeypatch.setattr("app.api.routes.submission_or_404", fake_submission_or_404)
    monkeypatch.setattr("app.api.routes.SubmissionService.map_answers", fake_map_answers)
    client = TestClient(app)

    response = client.post("/submission/4/map", headers={"Origin": "http://localhost:5173"})

    assert response.status_code == 200
    assert response.json()["answers"][0]["display_number"] == "1"
    assert response.json()["answers"][0]["page_numbers"] == [1]


def test_log_file_apis_list_and_read(tmp_path: Path) -> None:
    service = SubmissionService()
    service.settings.report_dir = tmp_path
    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "app.log").write_text('{"event":"upload"}\n', encoding="utf-8")
    (log_dir / "ocr.log").write_text('{"stage":"ocr"}\n', encoding="utf-8")

    client = TestClient(app)

    original_init = SubmissionService.__init__

    def fake_init(self, settings=None, ocr=None, llm=None):  # noqa: ANN001
        original_init(self, settings=service.settings, ocr=ocr, llm=llm)

    try:
        SubmissionService.__init__ = fake_init  # type: ignore[method-assign]
        list_response = client.get("/logs", headers={"Origin": "http://localhost:5173"})
        detail_response = client.get("/logs/ocr.log", headers={"Origin": "http://localhost:5173"})
    finally:
        SubmissionService.__init__ = original_init  # type: ignore[method-assign]

    assert list_response.status_code == 200
    assert {row["name"] for row in list_response.json()} >= {"app.log", "ocr.log"}
    assert detail_response.status_code == 200
    assert '"stage":"ocr"' in detail_response.json()["content"]


def test_submission_ocr_debug_image_returns_file(tmp_path: Path, monkeypatch) -> None:
    image_path = tmp_path / "page1.png"
    image_path.write_bytes(b"fake-image")

    class FakeScalarResult:
        def __init__(self, row):
            self._row = row

    class FakeDB:
        async def scalar(self, query):  # noqa: ANN001
            return SimpleNamespace(
                page_number=1,
                layout_json={"source_image_path": str(image_path), "processed_image_path": str(image_path)},
            )

    async def fake_submission_or_404(db, submission_id):  # noqa: ANN001
        return SimpleNamespace(id=submission_id)

    from app.api.routes import get_db

    async def fake_get_db():  # noqa: ANN001
        yield FakeDB()

    monkeypatch.setattr("app.api.routes.submission_or_404", fake_submission_or_404)
    app.dependency_overrides.clear()
    app.dependency_overrides[get_db] = fake_get_db
    client = TestClient(app)

    response = client.get("/submission/3/ocr-debug-image?page=1&kind=processed", headers={"Origin": "http://localhost:5173"})

    app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.content == b"fake-image"


def test_file_log_writer_creates_ocr_and_mapping_logs(tmp_path: Path) -> None:
    service = SubmissionService()
    service.settings.report_dir = tmp_path

    service._write_file_log("ocr", {"submission_id": 1, "duration_ms": 100, "error": None})
    service._write_file_log("mapping", {"submission_id": 1, "duration_ms": 150, "error": None})

    ocr_log = tmp_path / "logs" / "ocr.log"
    mapping_log = tmp_path / "logs" / "mapping.log"
    pipeline_log = tmp_path / "logs" / "pipeline.jsonl"

    assert ocr_log.exists()
    assert mapping_log.exists()
    assert pipeline_log.exists()
    assert '"stage": "ocr"' in ocr_log.read_text(encoding="utf-8")
    assert '"stage": "mapping"' in mapping_log.read_text(encoding="utf-8")
