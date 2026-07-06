from __future__ import annotations

from typing import Any

from app.document_ai.models import DocumentPage, SubjectAnalysis


class PhysicsAnalyzer:
    def analyze(self, page: DocumentPage, legacy_payload: dict[str, Any]) -> SubjectAnalysis:
        extraction = legacy_payload.get("physics_extraction", {}) if isinstance(legacy_payload, dict) else {}
        return SubjectAnalysis(
            subject="Physics",
            confidence=0.9 if extraction else 0.0,
            entities=list(extraction.get("diagrams", [])) if isinstance(extraction, dict) else [],
            warnings=list(extraction.get("warnings", [])) if isinstance(extraction, dict) else [],
            metadata={"graphs": extraction.get("graphs", [])} if isinstance(extraction, dict) else {},
        )
