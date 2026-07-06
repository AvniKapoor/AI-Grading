from __future__ import annotations

from typing import Any

from app.document_ai.models import DocumentPage, SubjectAnalysis


class ComputerScienceAnalyzer:
    def analyze(self, page: DocumentPage, legacy_payload: dict[str, Any]) -> SubjectAnalysis:
        entities = []
        for block in page.blocks:
            if block.block_type in {"code", "table", "flowchart"}:
                entities.append({"type": block.block_type, "text": block.unicode_text})
        return SubjectAnalysis(
            subject="Computer Science",
            confidence=0.7 if entities else 0.0,
            entities=entities,
            warnings=list(legacy_payload.get("extraction_warnings", [])) if isinstance(legacy_payload, dict) else [],
            metadata={"block_count": len(entities)},
        )
