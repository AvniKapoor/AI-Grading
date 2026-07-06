import asyncio
from datetime import datetime, timedelta
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app.api.routes import get_db
from app.main import app
from app.models import PipelineRun, PipelineStageLog
from app.services.monitoring_service import PipelineMonitor
from app.services.platform import SubmissionService


class FakeDB:
    def __init__(self):
        self.rows: dict[type, dict[int, object]] = {}
        self.counters: dict[type, int] = {}

    def add(self, row):
        model = type(row)
        if getattr(row, "id", None) is None:
            next_id = self.counters.get(model, 0) + 1
            self.counters[model] = next_id
            row.id = next_id
        self.rows.setdefault(model, {})[row.id] = row

    async def flush(self):
        return None

    async def get(self, model, row_id):
        return self.rows.get(model, {}).get(row_id)

    async def scalars(self, query):  # noqa: ANN001
        raise AssertionError("pipeline DB query should not run when pipeline tables are unavailable")


def test_pipeline_monitor_tracks_stage_completion_and_failure() -> None:
    async def run() -> None:
        db = FakeDB()
        monitor = PipelineMonitor()
        monitor._pipeline_tables_available = True

        pipeline = await monitor.start_pipeline(db, submission_id=12, assessment_id=8)
        assert pipeline is not None
        assert pipeline.status == "in_progress"

        stage_id = await monitor.start_stage(db, pipeline.id, "ocr", model="paddleocr", metadata={"page_count": 2})
        stage = await db.get(PipelineStageLog, stage_id)
        assert stage is not None
        stage.started_at = datetime.utcnow() - timedelta(milliseconds=25)
        await monitor.complete_stage(db, stage_id, confidence=0.92, metadata={"text_length": 240})
        assert stage.status == "completed"
        assert stage.duration_ms is not None
        assert stage.duration_ms >= 20
        assert stage.confidence == 0.92
        assert stage.metadata_json["page_count"] == 2
        assert stage.metadata_json["text_length"] == 240

        failed_stage_id = await monitor.start_stage(db, pipeline.id, "llm_grading", model="fake-llm")
        failed_stage = await db.get(PipelineStageLog, failed_stage_id)
        assert failed_stage is not None
        failed_stage.started_at = datetime.utcnow() - timedelta(milliseconds=10)
        await monitor.fail_stage(db, failed_stage_id, "grading failed")
        assert failed_stage.status == "failed"
        assert failed_stage.error_message == "grading failed"

    asyncio.run(run())


def test_pipeline_monitor_noops_when_pipeline_tables_are_unavailable() -> None:
    async def run() -> None:
        db = FakeDB()
        monitor = PipelineMonitor()
        monitor._pipeline_tables_available = False

        pipeline = await monitor.get_or_create_pipeline(db, submission_id=12, assessment_id=8)
        stage_id = await monitor.start_stage(db, None, "ocr")
        await monitor.complete_stage(db, None)
        await monitor.fail_stage(db, None, "failed")
        await monitor.complete_pipeline(db, None)

        assert pipeline is None
        assert stage_id is None

    asyncio.run(run())


def test_performance_analytics_aggregates_stage_metrics() -> None:
    service = SubmissionService()

    async def fake_list_pipeline_runs(db):  # noqa: ANN001
        now = datetime.utcnow()
        return [
            {
                "id": 1,
                "submission_id": 10,
                "assessment_id": 5,
                "submission_name": "Asha",
                "assessment_title": "Science Unit 1",
                "status": "completed",
                "started_at": now,
                "finished_at": now,
                "total_duration_ms": 900,
                "overall_confidence": 0.8,
                "ocr_time_ms": 200,
                "mapping_time_ms": 300,
                "grading_time_ms": 400,
                "error_message": None,
            },
            {
                "id": 2,
                "submission_id": 11,
                "assessment_id": 5,
                "submission_name": "Ravi",
                "assessment_title": "Science Unit 1",
                "status": "failed",
                "started_at": now,
                "finished_at": None,
                "total_duration_ms": 1200,
                "overall_confidence": 0.4,
                "ocr_time_ms": 500,
                "mapping_time_ms": 200,
                "grading_time_ms": None,
                "error_message": "OCR failed",
            },
        ]

    async def fake_get_pipeline_run(db, pipeline_run_id):  # noqa: ANN001
        if pipeline_run_id == 1:
            return {
                "id": 1,
                "stage_logs": [
                    {"stage": "ocr", "confidence": 0.9},
                    {"stage": "answer_mapping", "confidence": 0.8},
                    {"stage": "llm_grading", "confidence": 0.7},
                ],
            }
        return {
            "id": 2,
            "stage_logs": [
                {"stage": "ocr", "confidence": 0.5},
                {"stage": "answer_mapping", "confidence": 0.3},
            ],
        }

    service.list_pipeline_runs = fake_list_pipeline_runs  # type: ignore[method-assign]
    service.get_pipeline_run = fake_get_pipeline_run  # type: ignore[method-assign]

    result = asyncio.run(service.performance_analytics(SimpleNamespace()))

    assert result["average_ocr_time_ms"] == 350.0
    assert result["average_mapping_time_ms"] == 250.0
    assert result["average_grading_time_ms"] == 400.0
    assert result["success_rate"] == 0.5
    assert result["failure_rate"] == 0.5
    assert result["ocr_confidence"] == 0.7
    assert result["mapping_confidence"] == 0.55
    assert result["grading_confidence"] == 0.7
    assert result["slowest_submissions"][0]["submission_id"] == 11
    assert result["recent_failures"][0]["error_message"] == "OCR failed"


def test_pipeline_routes_return_structured_json(monkeypatch) -> None:
    async def fake_get_db():  # noqa: ANN001
        yield SimpleNamespace()

    async def fake_list_pipeline_runs(self, db):  # noqa: ANN001
        return [
            {
                "id": 7,
                "submission_id": 3,
                "assessment_id": 2,
                "submission_name": "Mina",
                "assessment_title": "Sample Assessment",
                "status": "completed",
                "started_at": datetime.utcnow(),
                "finished_at": datetime.utcnow(),
                "total_duration_ms": 1200,
                "overall_confidence": 0.88,
                "ocr_time_ms": 400,
                "mapping_time_ms": 300,
                "grading_time_ms": 500,
            }
        ]

    async def fake_get_pipeline_run(self, db, pipeline_run_id):  # noqa: ANN001
        return {
            "id": pipeline_run_id,
            "submission_id": 3,
            "assessment_id": 2,
            "submission_name": "Mina",
            "assessment_title": "Sample Assessment",
            "status": "completed",
            "started_at": datetime.utcnow(),
            "finished_at": datetime.utcnow(),
            "total_duration_ms": 1200,
            "overall_confidence": 0.88,
            "ocr_model": "paddleocr",
            "llm_model": "fake-llm",
            "error_message": None,
            "stage_logs": [
                {
                    "id": 1,
                    "stage": "ocr",
                    "model": "paddleocr",
                    "status": "completed",
                    "started_at": datetime.utcnow(),
                    "finished_at": datetime.utcnow(),
                    "duration_ms": 400,
                    "confidence": 0.9,
                    "metadata_json": {"page_count": 2},
                    "error_message": None,
                }
            ],
        }

    async def fake_get_submission_pipeline(self, db, submission_id):  # noqa: ANN001
        return await fake_get_pipeline_run(self, db, 9)

    async def fake_performance_analytics(self, db):  # noqa: ANN001
        return {
            "average_ocr_time_ms": 400,
            "average_mapping_time_ms": 300,
            "average_grading_time_ms": 500,
            "average_pipeline_time_ms": 1200,
            "success_rate": 1.0,
            "failure_rate": 0.0,
            "ocr_confidence": 0.9,
            "mapping_confidence": 0.8,
            "grading_confidence": 0.7,
            "slowest_submissions": [],
            "fastest_submissions": [],
            "recent_failures": [],
        }

    async def fake_submission_or_404(db, submission_id):  # noqa: ANN001
        return SimpleNamespace(id=submission_id)

    app.dependency_overrides.clear()
    app.dependency_overrides[get_db] = fake_get_db
    monkeypatch.setattr("app.api.routes.SubmissionService.list_pipeline_runs", fake_list_pipeline_runs)
    monkeypatch.setattr("app.api.routes.SubmissionService.get_pipeline_run", fake_get_pipeline_run)
    monkeypatch.setattr("app.api.routes.SubmissionService.get_submission_pipeline", fake_get_submission_pipeline)
    monkeypatch.setattr("app.api.routes.SubmissionService.performance_analytics", fake_performance_analytics)
    monkeypatch.setattr("app.api.routes.submission_or_404", fake_submission_or_404)

    client = TestClient(app)

    list_response = client.get("/pipeline-runs")
    detail_response = client.get("/pipeline-runs/7")
    submission_response = client.get("/submission/3/pipeline")
    analytics_response = client.get("/analytics/performance")

    app.dependency_overrides.clear()

    assert list_response.status_code == 200
    assert list_response.json()[0]["submission_name"] == "Mina"
    assert detail_response.status_code == 200
    assert detail_response.json()["stage_logs"][0]["stage"] == "ocr"
    assert submission_response.status_code == 200
    assert submission_response.json()["id"] == 9
    assert analytics_response.status_code == 200
    assert analytics_response.json()["average_pipeline_time_ms"] == 1200
