from __future__ import annotations

from typing import Any

from app.document_ai.models import DocumentPage, SubjectAnalysis


class ChemistryAnalyzer:
    def analyze(self, page: DocumentPage, legacy_payload: dict[str, Any]) -> SubjectAnalysis:
        extraction = legacy_payload.get("chemistry_extraction", {}) if isinstance(legacy_payload, dict) else {}
        entities = []
        for item in extraction.get("chemical_formulae", []) if isinstance(extraction, dict) else []:
            entities.append({"type": "chemical_formula", "value": item})
        for item in extraction.get("molecular_structures", []) if isinstance(extraction, dict) else []:
            if isinstance(item, dict):
                entities.append({"type": "molecular_structure", "title": item.get("title", ""), "formula": item.get("formula_if_written", "")})
        return SubjectAnalysis(
            subject="Chemistry",
            confidence=0.9 if extraction else 0.0,
            entities=entities,
            warnings=list(extraction.get("warnings", [])) if isinstance(extraction, dict) else [],
            metadata={"question_type": extraction.get("question_type", "")} if isinstance(extraction, dict) else {},
        )
