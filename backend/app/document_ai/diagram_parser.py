from __future__ import annotations

from typing import Any

from app.document_ai.models import DocumentBlock, DocumentPage


class DiagramParser:
    def parse(self, page: DocumentPage, diagrams: list[dict[str, Any]]) -> DocumentPage:
        existing_ids = {block.id for block in page.blocks}
        next_index = len(existing_ids) + 1
        for diagram in diagrams:
            block_id = str(diagram.get("diagram_id") or f"d{next_index}")
            next_index += 1
            block = DocumentBlock(
                id=block_id,
                block_type="diagram",
                text=str(diagram.get("caption") or diagram.get("description") or diagram.get("type") or ""),
                latex_text=str(diagram.get("caption") or diagram.get("description") or diagram.get("type") or ""),
                unicode_text=str(diagram.get("caption") or diagram.get("description") or diagram.get("type") or ""),
                confidence=float(diagram.get("confidence") or 0.0),
                reading_order=len(page.blocks) + 1,
                extra={
                    "diagram_type": str(diagram.get("type") or ""),
                    "labels": [str(label) for label in diagram.get("labels", []) if str(label).strip()],
                    "relationships": diagram.get("relationships", []),
                },
            )
            page.blocks.append(block)
        return page
