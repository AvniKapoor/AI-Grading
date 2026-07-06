from __future__ import annotations

import re

from app.document_ai.models import DocumentPage


CHEMICAL_FORMULA_RE = re.compile(r"(?:[A-Z][a-z]?(?:[0-9₀₁₂₃₄₅₆₇₈₉]+)?){2,}")


class EquationParser:
    def parse(self, page: DocumentPage) -> DocumentPage:
        for block in page.blocks:
            if block.block_type == "heading":
                continue
            lowered = block.unicode_text.lower()
            if block.block_type in {"equation", "chemical_equation", "mathematical_equation"}:
                continue
            if any(symbol in block.unicode_text for symbol in ("=", "→", "⇌", "√", "∫", "sin", "cos", "tan")):
                if "→" in block.unicode_text or "⇌" in block.unicode_text:
                    block.block_type = "chemical_equation"
                else:
                    block.block_type = "mathematical_equation"
            elif CHEMICAL_FORMULA_RE.fullmatch(block.unicode_text.strip()):
                block.block_type = "chemical_formula"
            elif any(token in lowered for token in ("matrix", "det", "|a|")):
                block.block_type = "mathematical_equation"
        return page
