from __future__ import annotations

from typing import Any

from app.document_ai.models import DocumentPage, SubjectAnalysis


class MathematicsAnalyzer:
    def analyze(self, page: DocumentPage, legacy_payload: dict[str, Any]) -> SubjectAnalysis:
        extraction = legacy_payload.get("mathematics_extraction", {}) if isinstance(legacy_payload, dict) else {}
        entities = []
        for item in extraction.get("matrix_expressions", []) if isinstance(extraction, dict) else []:
            if isinstance(item, dict):
                entities.append({"type": "matrix_expression", "value": item.get("text", "")})
        for item in extraction.get("trigonometry_steps", []) if isinstance(extraction, dict) else []:
            if isinstance(item, dict):
                entities.append({"type": "trigonometry_step", "value": item.get("text", "")})
        return SubjectAnalysis(
            subject="Mathematics",
            confidence=0.9 if extraction else 0.0,
            entities=entities,
            warnings=list(extraction.get("warnings", [])) if isinstance(extraction, dict) else [],
            metadata={"question_type": extraction.get("question_type", ""), "topic": extraction.get("topic", "")} if isinstance(extraction, dict) else {},
        )
