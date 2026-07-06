from __future__ import annotations

from typing import Any

from app.document_ai.analyzers import (
    BiologyAnalyzer,
    ChemistryAnalyzer,
    ComputerScienceAnalyzer,
    LanguageAnalyzer,
    MathematicsAnalyzer,
    PhysicsAnalyzer,
    SocialScienceAnalyzer,
)
from app.document_ai.block_classifier import BlockClassifier
from app.document_ai.document_builder import DocumentBuilder
from app.document_ai.diagram_parser import DiagramParser
from app.document_ai.equation_parser import EquationParser
from app.document_ai.image_preparation import ImagePreparation
from app.document_ai.layout_parser import LayoutParser
from app.document_ai.models import CanonicalDocumentExtraction
from app.document_ai.response_builder import ResponseBuilder
from app.document_ai.subject_classifier import SubjectClassifier
from app.document_ai.unicode_normalizer import normalize_unicode_text
from app.document_ai.vision_ocr import VisionOCR


class DocumentAIPipeline:
    def __init__(self) -> None:
        self.builder = DocumentBuilder()
        self.image_preparation = ImagePreparation()
        self.vision_ocr = VisionOCR()
        self.layout_parser = LayoutParser()
        self.block_classifier = BlockClassifier()
        self.equation_parser = EquationParser()
        self.diagram_parser = DiagramParser()
        self.subject_classifier = SubjectClassifier()
        self.response_builder = ResponseBuilder()
        self.analyzers = {
            "Chemistry": ChemistryAnalyzer(),
            "Mathematics": MathematicsAnalyzer(),
            "Biology": BiologyAnalyzer(),
            "Physics": PhysicsAnalyzer(),
            "Computer Science": ComputerScienceAnalyzer(),
            "English": LanguageAnalyzer("English"),
            "Hindi": LanguageAnalyzer("Hindi"),
            "Tamil": LanguageAnalyzer("Tamil"),
            "Social Science": SocialScienceAnalyzer("Social Science"),
            "Economics": SocialScienceAnalyzer("Economics"),
            "Geography": SocialScienceAnalyzer("Geography"),
            "History": SocialScienceAnalyzer("History"),
            "Political Science": SocialScienceAnalyzer("Political Science"),
        }

    def build_from_legacy(
        self,
        *,
        page_number: int,
        legacy_payload: dict[str, Any],
        width: int | None = None,
        height: int | None = None,
    ) -> dict[str, Any]:
        full_text = str(legacy_payload.get("full_text") or "")
        image_meta = self.image_preparation.prepare(
            original_width=width or 0,
            original_height=height or 0,
        ) if width is not None and height is not None else {}
        vision_meta = self.vision_ocr.build_primitives(
            full_text=full_text,
            raw_confidence=legacy_payload.get("ocr_confidence"),
            reading_order_confidence=legacy_payload.get("reading_order_confidence"),
        )
        page = self.builder.build_page(
            page_number=page_number,
            full_text=full_text,
            blocks=legacy_payload.get("blocks", []),
            width=width,
            height=height,
            metadata={
                "ocr_confidence": legacy_payload.get("ocr_confidence"),
                "reading_order_confidence": legacy_payload.get("reading_order_confidence"),
                "image_preparation": image_meta,
                "vision_ocr": vision_meta,
            },
        )
        page = self.layout_parser.parse(page)
        page = self.block_classifier.classify(page)
        page = self.equation_parser.parse(page)
        page = self.diagram_parser.parse(page, legacy_payload.get("diagrams", []))
        legacy_subject = str(legacy_payload.get("subject") or "Unknown")
        subjects = self.subject_classifier.classify(page, legacy_subject)

        analyses: dict[str, Any] = {}
        for subject_score in subjects:
            analyzer = self.analyzers.get(subject_score.subject)
            if analyzer is not None:
                analyses[subject_score.subject] = analyzer.analyze(page, legacy_payload)

        extraction = CanonicalDocumentExtraction(
            pages=[page],
            full_text=full_text,
            latex_text=full_text,
            unicode_text=normalize_unicode_text(full_text),
            subjects=subjects,
            analyses=analyses,
            warnings=list(legacy_payload.get("extraction_warnings", [])),
            debug={
                "source": "legacy_qwen_ocr",
                "page_has_diagram": legacy_payload.get("page_has_diagram"),
                "document_type": legacy_payload.get("document_type"),
            },
        )
        return self.response_builder.build(
            extraction,
            image_preparation=image_meta,
            vision_ocr=vision_meta,
        )
