from __future__ import annotations

from typing import Any

from app.document_ai.models import BoundingBox, DocumentBlock, DocumentLine, DocumentPage
from app.document_ai.unicode_normalizer import normalize_unicode_text


def _bbox_from_list(value: Any) -> BoundingBox | None:
    if isinstance(value, (list, tuple)) and len(value) >= 4:
        try:
            x1, y1, x2, y2 = [float(item) for item in value[:4]]
            return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)
        except (TypeError, ValueError):
            return None
    return None


class DocumentBuilder:
    def build_page(
        self,
        *,
        page_number: int,
        full_text: str,
        blocks: list[dict[str, Any]],
        width: int | None = None,
        height: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DocumentPage:
        lines: list[DocumentLine] = []
        for index, raw_line in enumerate([line for line in full_text.splitlines() if line.strip()], start=1):
            lines.append(
                DocumentLine(
                    id=f"l{index}",
                    text=raw_line,
                    latex_text=raw_line,
                    unicode_text=normalize_unicode_text(raw_line),
                    reading_order=index,
                )
            )

        canonical_blocks: list[DocumentBlock] = []
        for index, block in enumerate(blocks, start=1):
            text = str(block.get("text") or "")
            bbox = _bbox_from_list(block.get("bbox"))
            canonical_blocks.append(
                DocumentBlock(
                    id=str(block.get("block_id") or f"b{index}"),
                    block_type=str(block.get("type") or "unknown"),
                    text=text,
                    latex_text=text,
                    unicode_text=normalize_unicode_text(text),
                    bbox=bbox,
                    line_ids=[line.id for line in lines if line.text == text] or [],
                    confidence=float(block.get("confidence") or 0.0),
                    reading_order=int(block.get("order") or index),
                    extra={},
                )
            )

        return DocumentPage(
            page_number=page_number,
            width=width,
            height=height,
            lines=lines,
            blocks=canonical_blocks,
            metadata=metadata or {},
        )
