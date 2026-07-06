from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api.routes import get_db
from app.main import app
from app.models import SubmissionStatus
from app.services.platform import SubmissionService


def test_submission_upload_valid_returns_structured_json(monkeypatch) -> None:
    async def fake_assessment_or_404(db, assessment_id):  # noqa: ANN001
        return SimpleNamespace(id=assessment_id, language="en")

    async def fake_upload(self, db, assessment, student_name, student_identifier, file, language):  # noqa: ANN001
        return {
            "id": 12,
            "assessment_id": assessment.id,
            "student_name": student_name,
            "student_identifier": student_identifier,
            "language": "en",
            "detected_language": None,
            "original_file_path": "uploads/scan1.pdf",
            "original_filename": file.filename,
            "status": "uploaded",
            "extracted_text": "",
            "created_at": "2026-06-29T00:00:00",
        }

    monkeypatch.setattr("app.api.routes.assessment_or_404", fake_assessment_or_404)
    monkeypatch.setattr("app.api.routes.SubmissionService.upload", fake_upload)
    client = TestClient(app)

    response = client.post(
        "/submission/upload",
        data={"assessment_id": "3", "student_name": "Avni", "student_identifier": "11", "language": "en"},
        files={"file": ("scan1.pdf", b"pdf-bytes", "application/pdf")},
        headers={"Origin": "http://localhost:5173"},
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert response.json()["id"] == 12
    assert response.json()["assessment_id"] == 3
    assert response.json()["student_name"] == "Avni"
    assert response.json()["original_filename"] == "scan1.pdf"


def test_submission_upload_invalid_assessment_returns_json(monkeypatch) -> None:
    async def fake_assessment_or_404(db, assessment_id):  # noqa: ANN001
        raise HTTPException(status_code=404, detail="Assessment not found")

    monkeypatch.setattr("app.api.routes.assessment_or_404", fake_assessment_or_404)
    client = TestClient(app)

    response = client.post(
        "/submission/upload",
        data={"assessment_id": "999", "student_name": "Avni"},
        files={"file": ("scan1.pdf", b"pdf-bytes", "application/pdf")},
        headers={"Origin": "http://localhost:5173"},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Assessment not found"}
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_submission_upload_missing_file_returns_422() -> None:
    client = TestClient(app)

    response = client.post(
        "/submission/upload",
        data={"assessment_id": "3", "student_name": "Avni"},
        headers={"Origin": "http://localhost:5173"},
    )

    assert response.status_code == 422
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_submission_upload_db_failure_returns_json(monkeypatch) -> None:
    async def fake_assessment_or_404(db, assessment_id):  # noqa: ANN001
        return SimpleNamespace(id=assessment_id, language="en")

    async def fake_upload(self, db, assessment, student_name, student_identifier, file, language):  # noqa: ANN001
        raise RuntimeError("Unable to save student submission.")

    monkeypatch.setattr("app.api.routes.assessment_or_404", fake_assessment_or_404)
    monkeypatch.setattr("app.api.routes.SubmissionService.upload", fake_upload)
    client = TestClient(app)

    response = client.post(
        "/submission/upload",
        data={"assessment_id": "3", "student_name": "Avni"},
        files={"file": ("scan1.pdf", b"pdf-bytes", "application/pdf")},
        headers={"Origin": "http://localhost:5173"},
    )

    assert response.status_code == 500
    assert response.json() == {"detail": "Unable to save student submission."}
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


class _NullStage:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def complete(self, **kwargs):  # noqa: ANN003
        return None


class NullMonitor:
    async def get_or_create_pipeline(self, db, submission_id, assessment_id):  # noqa: ANN001
        return SimpleNamespace(id=1)

    def stage(self, db, pipeline_run_id, stage, **kwargs):  # noqa: ANN001, ANN003
        return _NullStage()


class BrokenMonitor:
    async def get_or_create_pipeline(self, db, submission_id, assessment_id):  # noqa: ANN001
        raise RuntimeError("pipeline unavailable")


class RollbackingMonitor:
    async def get_or_create_pipeline(self, db, submission_id, assessment_id):  # noqa: ANN001
        await db.rollback()
        return None


class FakeDB:
    def __init__(self, commit_should_fail: bool = False, get_returns_none: bool = False):
        self.added = []
        self.flushed = False
        self.committed = False
        self.rolled_back = False
        self.refreshed = False
        self.commit_should_fail = commit_should_fail
        self.get_returns_none = get_returns_none

    def add(self, row):  # noqa: ANN001
        self.added.append(row)

    async def flush(self):
        self.flushed = True
        for index, row in enumerate(self.added, start=1):
            if getattr(row, "id", None) is None:
                row.id = index

    async def commit(self):
        if self.commit_should_fail:
            raise RuntimeError("db commit failed")
        self.committed = True

    async def rollback(self):
        self.rolled_back = True

    async def refresh(self, row):  # noqa: ANN001
        self.refreshed = True
        raise AssertionError("refresh should not be called")

    async def get(self, model, row_id):  # noqa: ANN001
        if self.get_returns_none:
            return None
        for row in self.added:
            if getattr(row, "id", None) == row_id:
                return row
        return None


def test_submission_service_upload_returns_dict_without_refresh(monkeypatch, tmp_path: Path) -> None:
    service = SubmissionService()
    service.monitor = NullMonitor()
    fake_db = FakeDB()

    monkeypatch.setattr("app.services.platform.save_upload", lambda upload, directory, max_bytes=None: tmp_path / "scan1.pdf")

    upload = SimpleNamespace(filename="scan1.pdf", content_type="application/pdf", file=BytesIO(b"pdf-bytes"))
    assessment = SimpleNamespace(id=5, language="en")

    import asyncio

    result = asyncio.run(service.upload(fake_db, assessment, "Avni", None, upload, "en"))

    assert isinstance(result, dict)
    assert result["assessment_id"] == 5
    assert result["student_name"] == "Avni"
    assert result["original_filename"] == "scan1.pdf"
    assert result["status"] == SubmissionStatus.uploaded.value
    assert fake_db.flushed is True
    assert fake_db.committed is True
    assert fake_db.refreshed is False


def test_submission_service_upload_assigns_default_student_identifier(monkeypatch, tmp_path: Path) -> None:
    service = SubmissionService()
    service.monitor = NullMonitor()
    fake_db = FakeDB()

    monkeypatch.setattr("app.services.platform.save_upload", lambda upload, directory, max_bytes=None: tmp_path / "scan1.pdf")

    upload = SimpleNamespace(filename="scan1.pdf", content_type="application/pdf", file=BytesIO(b"pdf-bytes"))
    assessment = SimpleNamespace(id=5, language="en")

    import asyncio

    result = asyncio.run(service.upload(fake_db, assessment, "Avni Sharma", "", upload, "en"))

    assert result["student_identifier"] == "avni-sharma"


def test_submission_service_upload_rolls_back_on_commit_failure(monkeypatch, tmp_path: Path) -> None:
    service = SubmissionService()
    service.monitor = NullMonitor()
    fake_db = FakeDB(commit_should_fail=True)

    monkeypatch.setattr("app.services.platform.save_upload", lambda upload, directory, max_bytes=None: tmp_path / "scan1.pdf")

    upload = SimpleNamespace(filename="scan1.pdf", content_type="application/pdf", file=BytesIO(b"pdf-bytes"))
    assessment = SimpleNamespace(id=5, language="en")

    import asyncio

    try:
        asyncio.run(service.upload(fake_db, assessment, "Avni", "11", upload, "en"))
        assert False, "expected RuntimeError"
    except RuntimeError as exc:
        assert str(exc) == "Unable to save student submission."

    assert fake_db.rolled_back is True


def test_submission_service_upload_fails_if_readback_missing(monkeypatch, tmp_path: Path) -> None:
    service = SubmissionService()
    service.monitor = NullMonitor()
    fake_db = FakeDB(get_returns_none=True)

    monkeypatch.setattr("app.services.platform.save_upload", lambda upload, directory, max_bytes=None: tmp_path / "scan1.pdf")

    upload = SimpleNamespace(filename="scan1.pdf", content_type="application/pdf", file=BytesIO(b"pdf-bytes"))
    assessment = SimpleNamespace(id=5, language="en")

    import asyncio

    try:
        asyncio.run(service.upload(fake_db, assessment, "Avni", "11", upload, "en"))
        assert False, "expected RuntimeError"
    except RuntimeError as exc:
        assert str(exc) == "Unable to save student submission."


def test_submission_service_upload_succeeds_when_pipeline_logging_fails(monkeypatch, tmp_path: Path) -> None:
    service = SubmissionService()
    service.monitor = BrokenMonitor()
    fake_db = FakeDB()

    monkeypatch.setattr("app.services.platform.save_upload", lambda upload, directory, max_bytes=None: tmp_path / "scan1.pdf")

    upload = SimpleNamespace(filename="scan1.pdf", content_type="application/pdf", file=BytesIO(b"pdf-bytes"))
    assessment = SimpleNamespace(id=5, language="en")

    import asyncio

    result = asyncio.run(service.upload(fake_db, assessment, "Avni", "11", upload, "en"))

    assert result["id"] == 1
    assert result["assessment_id"] == 5
    assert fake_db.committed is True


def test_submission_service_upload_uses_primitive_metadata_after_pipeline_rollback(monkeypatch, tmp_path: Path) -> None:
    service = SubmissionService()
    service.monitor = RollbackingMonitor()
    fake_db = FakeDB()

    monkeypatch.setattr("app.services.platform.save_upload", lambda upload, directory, max_bytes=None: tmp_path / "scan1.pdf")

    upload = SimpleNamespace(filename="scan1.pdf", content_type="application/pdf", file=BytesIO(b"pdf-bytes"))
    assessment = SimpleNamespace(id=5, language="en")

    import asyncio

    result = asyncio.run(service.upload(fake_db, assessment, "Avni", "11", upload, "en"))

    assert result["original_filename"] == "scan1.pdf"
    assert result["assessment_id"] == 5
