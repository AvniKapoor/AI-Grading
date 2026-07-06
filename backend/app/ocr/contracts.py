from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass
class OCRWord:
    id: int
    text: str
    confidence: float
    bbox: list[float]


@dataclass
class OCRLine:
    id: int
    text: str
    confidence: float
    bbox: list[float]
    words: list[OCRWord] = field(default_factory=list)


@dataclass
class OCRPage:
    page_number: int
    width: int
    height: int
    rotation: int
    confidence: float
    lines: list[OCRLine] = field(default_factory=list)
    words: list[OCRWord] = field(default_factory=list)


@dataclass
class LayoutLine:
    id: int
    text: str
    confidence: float
    bbox: list[float]
    reading_order: int
    source_block_orders: list[int] = field(default_factory=list)
    writing_direction: str = "ltr"
    left_edge: float = 0.0
    right_edge: float = 0.0
    width_ratio: float = 0.0
    avg_height: float = 0.0
    baseline_center: float = 0.0
    indent_level: float = 0.0
    script_hint: str | None = None


@dataclass
class LayoutBlock:
    id: int
    bbox: list[float]
    confidence: float
    block_type: str
    line_ids: list[int] = field(default_factory=list)
    reconstructed_text: str = ""
    reading_order: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LayoutPage:
    page_number: int
    lines: list[LayoutLine] = field(default_factory=list)
    blocks: list[LayoutBlock] = field(default_factory=list)
    reading_order: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_number": self.page_number,
            "lines": [
                {
                    "id": line.id,
                    "text": line.text,
                    "confidence": line.confidence,
                    "bbox": line.bbox,
                    "reading_order": line.reading_order,
                    "source_block_orders": line.source_block_orders,
                    "writing_direction": line.writing_direction,
                    "left_edge": line.left_edge,
                    "right_edge": line.right_edge,
                    "width_ratio": line.width_ratio,
                    "avg_height": line.avg_height,
                    "baseline_center": line.baseline_center,
                    "indent_level": line.indent_level,
                    "script_hint": line.script_hint,
                }
                for line in self.lines
            ],
            "blocks": [
                {
                    "id": block.id,
                    "bbox": block.bbox,
                    "confidence": block.confidence,
                    "block_type": block.block_type,
                    "line_ids": block.line_ids,
                    "reconstructed_text": block.reconstructed_text,
                    "reading_order": block.reading_order,
                    "metadata": block.metadata,
                }
                for block in self.blocks
            ],
            "reading_order": self.reading_order,
        }


@dataclass
class OCRDocument:
    pages: list[OCRPage]
    provider_name: str = "unknown"
    source_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider_name": self.provider_name,
            "source_path": self.source_path,
            "pages": [
                {
                    "page_number": page.page_number,
                    "width": page.width,
                    "height": page.height,
                    "rotation": page.rotation,
                    "confidence": page.confidence,
                    "lines": [
                        {
                            "id": line.id,
                            "text": line.text,
                            "confidence": line.confidence,
                            "bbox": line.bbox,
                            "words": [
                                {"id": word.id, "text": word.text, "confidence": word.confidence, "bbox": word.bbox}
                                for word in line.words
                            ],
                        }
                        for line in page.lines
                    ],
                    "words": [{"id": word.id, "text": word.text, "confidence": word.confidence, "bbox": word.bbox} for word in page.words],
                }
                for page in self.pages
            ],
        }


class OCRProvider(Protocol):
    name: str

    def extract(self, image_path: Path, page_number: int, language: str | None = None) -> OCRPage:
        ...
