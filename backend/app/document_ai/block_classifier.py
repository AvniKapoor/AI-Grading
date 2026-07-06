from __future__ import annotations

from app.document_ai.models import DocumentBlock, DocumentPage


class BlockClassifier:
    def classify(self, page: DocumentPage) -> DocumentPage:
        classified_blocks: list[DocumentBlock] = []
        for block in page.blocks:
            block_type = block.block_type
            text = block.unicode_text.strip()
            lower = text.lower()

            if block_type in {"diagram", "chemical_formula", "chemical_equation", "mathematical_equation", "heading", "list"}:
                classified_blocks.append(block)
                continue

            if text.startswith(("Q.", "Q ", "Question", "प्रश्न", "1.", "2.", "3.")) and "?" in text:
                block_type = "question"
            elif text.startswith(("Ans", "Answer", "उत्तर")):
                block_type = "answer"
            elif "\t" in block.text or lower.startswith(("def ", "class ", "public ", "if ", "for ", "while ")):
                block_type = "code"
            elif "|" in text and text.count("|") >= 2:
                block_type = "table"
            elif "flowchart" in lower:
                block_type = "flowchart"
            elif text.endswith(":") and len(text.split()) <= 8:
                block_type = "heading"

            classified_blocks.append(block.model_copy(update={"block_type": block_type}))
        return page.model_copy(update={"blocks": classified_blocks})
