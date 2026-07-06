from __future__ import annotations

from typing import Any

from app.document_ai.models import DocumentPage, SubjectAnalysis


class SocialScienceAnalyzer:
    def __init__(self, subject: str) -> None:
        self.subject = subject

    def analyze(self, page: DocumentPage, legacy_payload: dict[str, Any]) -> SubjectAnalysis:
        entities = []
        for block in page.blocks:
            if block.block_type in {"heading", "paragraph", "list", "table"}:
                entities.append({"type": block.block_type, "text": block.unicode_text})
        return SubjectAnalysis(
            subject=self.subject,
            confidence=0.65 if entities else 0.0,
            entities=entities,
            warnings=list(legacy_payload.get("extraction_warnings", [])) if isinstance(legacy_payload, dict) else [],
            metadata={"block_count": len(entities)},
        )
