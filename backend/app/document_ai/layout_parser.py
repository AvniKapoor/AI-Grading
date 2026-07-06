from __future__ import annotations

from app.document_ai.models import DocumentPage


class LayoutParser:
    def parse(self, page: DocumentPage) -> DocumentPage:
        for block in page.blocks:
            if block.block_type == "title":
                block.block_type = "heading"
                block.extra["heading_level"] = "document"
            elif block.block_type == "bullet":
                block.block_type = "list"
            elif block.block_type == "unknown" and len(block.text.split()) <= 8 and block.text.strip().endswith(":"):
                block.block_type = "heading"
                block.extra["heading_level"] = "section"
        return page
