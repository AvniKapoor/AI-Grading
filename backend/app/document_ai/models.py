from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DocumentToken(BaseModel):
    text: str
    bbox: BoundingBox | None = None
    confidence: float | None = None


class DocumentLine(BaseModel):
    id: str
    text: str
    latex_text: str = ""
    unicode_text: str
    bbox: BoundingBox | None = None
    confidence: float | None = None
    tokens: list[DocumentToken] = Field(default_factory=list)
    reading_order: int | None = None


class DocumentBlock(BaseModel):
    id: str
    block_type: str
    text: str
    latex_text: str = ""
    unicode_text: str
    bbox: BoundingBox | None = None
    line_ids: list[str] = Field(default_factory=list)
    confidence: float | None = None
    reading_order: int | None = None
    children: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


class DocumentPage(BaseModel):
    page_number: int
    width: int | None = None
    height: int | None = None
    rotation: int | None = 0
    lines: list[DocumentLine] = Field(default_factory=list)
    blocks: list[DocumentBlock] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SubjectScore(BaseModel):
    subject: str
    confidence: float
    evidence: list[str] = Field(default_factory=list)


class SubjectAnalysis(BaseModel):
    subject: str
    confidence: float
    entities: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CanonicalDocumentExtraction(BaseModel):
    pages: list[DocumentPage]
    full_text: str
    latex_text: str = ""
    unicode_text: str
    subjects: list[SubjectScore] = Field(default_factory=list)
    analyses: dict[str, SubjectAnalysis] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    debug: dict[str, Any] = Field(default_factory=dict)
