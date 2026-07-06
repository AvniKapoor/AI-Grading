import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import inspect, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.database import get_engine
from app.models import PipelineRun, PipelineStageLog

logger = logging.getLogger(__name__)


@dataclass
class StageContext:
    monitor: "PipelineMonitor"
    db: AsyncSession
    stage_log_id: int | None
    stage: str

    async def complete(
        self,
        *,
        confidence: float | None = None,
        metadata: dict[str, Any] | None = None,
        model: str | None = None,
        status: str = "completed",
    ) -> None:
        await self.monitor.complete_stage(
            self.db,
            self.stage_log_id,
            confidence=confidence,
            metadata=metadata,
            model=model,
            status=status,
        )

    async def fail(self, message: str, *, metadata: dict[str, Any] | None = None, model: str | None = None) -> None:
        await self.monitor.fail_stage(self.db, self.stage_log_id, message, metadata=metadata, model=model)


class PipelineMonitor:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._pipeline_tables_available: bool | None = None

    async def _tables_available(self) -> bool:
        if self._pipeline_tables_available is not None:
            return self._pipeline_tables_available
        try:
            async with get_engine().connect() as conn:
                table_names = await conn.run_sync(lambda sync_conn: set(inspect(sync_conn).get_table_names()))
            self._pipeline_tables_available = {"pipeline_runs", "pipeline_stage_logs"}.issubset(table_names)
        except Exception:
            logger.exception("pipeline_monitor_table_check_failed")
            self._pipeline_tables_available = False
        return self._pipeline_tables_available

    async def get_or_create_pipeline(self, db: AsyncSession, submission_id: int, assessment_id: int) -> PipelineRun | None:
        if not await self._tables_available():
            return None
        try:
            existing = (
                await db.scalars(
                    select(PipelineRun)
                    .where(PipelineRun.submission_id == submission_id)
                    .order_by(PipelineRun.created_at.desc(), PipelineRun.id.desc())
                )
            ).first()
            if existing is not None:
                return existing
            return await self.start_pipeline(db, submission_id=submission_id, assessment_id=assessment_id)
        except Exception as exc:
            logger.exception("pipeline_monitor_get_or_create_failed", extra={"submission_id": submission_id, "assessment_id": assessment_id})
            logger.debug("pipeline_monitor_get_or_create_error=%s", exc)
            return None

    async def start_pipeline(self, db: AsyncSession, submission_id: int, assessment_id: int) -> PipelineRun | None:
        if not await self._tables_available():
            return None
        try:
            run = PipelineRun(
                submission_id=submission_id,
                assessment_id=assessment_id,
                status="in_progress",
                ocr_model="paddleocr",
                llm_model=self._default_llm_model(),
            )
            db.add(run)
            await db.flush()
            return run
        except Exception:
            logger.exception("pipeline_monitor_start_pipeline_failed", extra={"submission_id": submission_id, "assessment_id": assessment_id})
            return None

    async def start_stage(
        self,
        db: AsyncSession,
        pipeline_run_id: int | None,
        stage: str,
        *,
        model: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int | None:
        if pipeline_run_id is None:
            return None
        if not await self._tables_available():
            return None
        try:
            row = PipelineStageLog(
                pipeline_run_id=pipeline_run_id,
                stage=stage,
                model=model,
                status="in_progress",
                metadata_json=metadata or {},
            )
            db.add(row)
            await db.flush()
            return row.id
        except Exception:
            logger.exception("pipeline_monitor_start_stage_failed", extra={"pipeline_run_id": pipeline_run_id, "stage": stage})
            return None

    async def complete_stage(
        self,
        db: AsyncSession,
        stage_log_id: int | None,
        *,
        confidence: float | None = None,
        metadata: dict[str, Any] | None = None,
        model: str | None = None,
        status: str = "completed",
    ) -> None:
        if stage_log_id is None:
            return
        if not await self._tables_available():
            return
        try:
            row = await db.get(PipelineStageLog, stage_log_id)
            if row is None:
                return
            finished_at = datetime.utcnow()
            row.finished_at = finished_at
            row.duration_ms = self._duration_ms(row.started_at, finished_at)
            row.status = status
            row.confidence = confidence if confidence is not None else row.confidence
            row.model = model or row.model
            row.metadata_json = self._merge_metadata(row.metadata_json, metadata)
        except Exception:
            logger.exception("pipeline_monitor_complete_stage_failed", extra={"stage_log_id": stage_log_id})

    async def fail_stage(
        self,
        db: AsyncSession,
        stage_log_id: int | None,
        message: str,
        *,
        metadata: dict[str, Any] | None = None,
        model: str | None = None,
    ) -> None:
        if stage_log_id is None:
            return
        if not await self._tables_available():
            return
        try:
            row = await db.get(PipelineStageLog, stage_log_id)
            if row is None:
                return
            finished_at = datetime.utcnow()
            row.finished_at = finished_at
            row.duration_ms = self._duration_ms(row.started_at, finished_at)
            row.status = "failed"
            row.error_message = message
            row.model = model or row.model
            row.metadata_json = self._merge_metadata(row.metadata_json, metadata)
        except Exception:
            logger.exception("pipeline_monitor_fail_stage_failed", extra={"stage_log_id": stage_log_id})

    async def complete_pipeline(
        self,
        db: AsyncSession,
        pipeline_run_id: int | None,
        *,
        overall_confidence: float | None = None,
        error_message: str | None = None,
        status: str = "completed",
    ) -> None:
        if pipeline_run_id is None:
            return
        if not await self._tables_available():
            return
        try:
            row = await db.get(PipelineRun, pipeline_run_id)
            if row is None:
                return
            finished_at = datetime.utcnow()
            row.finished_at = finished_at
            row.total_duration_ms = self._duration_ms(row.started_at, finished_at)
            row.status = status
            row.overall_confidence = overall_confidence if overall_confidence is not None else row.overall_confidence
            row.error_message = error_message
        except Exception:
            logger.exception("pipeline_monitor_complete_pipeline_failed", extra={"pipeline_run_id": pipeline_run_id})

    async def fail_pipeline(self, db: AsyncSession, pipeline_run_id: int | None, message: str) -> None:
        await self.complete_pipeline(db, pipeline_run_id, status="failed", error_message=message)

    @asynccontextmanager
    async def stage(
        self,
        db: AsyncSession,
        pipeline_run_id: int | None,
        stage: str,
        *,
        model: str | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        stage_log_id = await self.start_stage(db, pipeline_run_id, stage, model=model, metadata=metadata)
        context = StageContext(self, db, stage_log_id, stage)
        try:
            yield context
        except Exception as exc:
            await context.fail(str(exc), metadata=metadata, model=model)
            raise

    def _duration_ms(self, started_at: datetime | None, finished_at: datetime) -> int | None:
        if started_at is None:
            return None
        return max(0, int((finished_at - started_at).total_seconds() * 1000))

    def _merge_metadata(self, current: dict[str, Any] | None, update: dict[str, Any] | None) -> dict[str, Any]:
        merged = dict(current or {})
        if update:
            merged.update(update)
        return merged

    def _default_llm_model(self) -> str | None:
        provider = self.settings.llm_provider.lower()
        if provider == "openai":
            return self.settings.openai_model
        if provider == "ollama":
            return self.settings.ollama_model
        return None
