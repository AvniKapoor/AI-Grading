from app.document_ai.pipeline import DocumentAIPipeline
from app.document_ai.image_preparation import ImagePreparation
from app.document_ai.block_classifier import BlockClassifier
from app.document_ai.document_builder import DocumentBuilder
from app.services.qwen_ocr_service import QwenOCRService


def test_document_ai_pipeline_builds_canonical_page_from_legacy_payload() -> None:
    pipeline = DocumentAIPipeline()
    legacy_payload = {
        "document_type": "Handwritten Notes",
        "subject": "Mathematics",
        "full_text": "Matrix Method\nA x = B\nx = A⁻¹B",
        "ocr_confidence": 0.85,
        "reading_order_confidence": 0.9,
        "page_has_diagram": False,
        "blocks": [
            {"block_id": "b1", "type": "title", "text": "Matrix Method", "order": 1, "confidence": 0.9},
            {"block_id": "b2", "type": "paragraph", "text": "A x = B", "order": 2, "confidence": 0.85},
            {"block_id": "b3", "type": "paragraph", "text": "x = A⁻¹B", "order": 3, "confidence": 0.85},
        ],
        "diagrams": [],
        "equations": [{"text": "A x = B"}, {"text": "x = A⁻¹B"}],
        "chemical_equations": [],
        "extraction_warnings": [],
        "mathematics_extraction": {
            "topic": "Matrix Method",
            "question_type": "Matrix",
            "matrix_expressions": [{"text": "A x = B", "order": 1}, {"text": "x = A⁻¹B", "order": 2}],
            "trigonometry_steps": [],
            "warnings": [],
        },
    }

    canonical = pipeline.build_from_legacy(page_number=2, legacy_payload=legacy_payload)

    assert canonical["pages"][0]["page_number"] == 2
    assert canonical["pages"][0]["blocks"][0]["block_type"] == "heading"
    assert canonical["pages"][0]["blocks"][1]["block_type"] == "mathematical_equation"
    assert canonical["pages"][0]["blocks"][1]["latex_text"] == "A x = B"
    assert canonical["subjects"][0]["subject"] == "Mathematics"
    assert canonical["analyses"]["Mathematics"]["metadata"]["question_type"] == "Matrix"
    assert canonical["debug"]["image_preparation"] == {}
    assert canonical["debug"]["vision_ocr"]["lines"][0]["text"] == "Matrix Method"
    assert canonical["latex_text"] == "Matrix Method\nA x = B\nx = A⁻¹B"


def test_qwen_merge_attaches_document_ai_without_removing_legacy_fields() -> None:
    service = QwenOCRService()

    merged = service._merge_results(
        full_text="Structure of Benzene\nC6H6",
        page_has_diagram=True,
        structure={"headings": [{"text": "Structure of Benzene"}], "questions": [], "answers": []},
        equations={"equations": [], "chemical_equations": [], "scientific_notation": []},
        diagrams=[{"type": "organic_structural_formula", "title": "Structure of Benzene", "formula": "C6H6", "labels": ["C", "H"]}],
        diagram_labels=["C", "H"],
        selected_subject="Chemistry",
        page_number=3,
    )

    assert merged["subject"] == "Chemistry"
    assert "chemistry_extraction" in merged
    assert "document_ai" in merged
    assert merged["document_ai"]["pages"][0]["page_number"] == 3
    assert merged["document_ai"]["analyses"]["Chemistry"]["subject"] == "Chemistry"


def test_image_preparation_preserves_aspect_ratio_and_metadata() -> None:
    preparation = ImagePreparation()

    result = preparation.prepare(original_width=2400, original_height=1200)

    assert result["original_width"] == 2400
    assert result["processed_width"] == 1600
    assert result["processed_height"] == 800
    assert result["resize_reason"] == "downscaled_for_vision_model"


def test_block_classifier_marks_code_and_question_blocks() -> None:
    builder = DocumentBuilder()
    page = builder.build_page(
        page_number=1,
        full_text="Question 1?\ndef solve(x):",
        blocks=[
            {"block_id": "b1", "type": "paragraph", "text": "Question 1?", "order": 1, "confidence": 0.8},
            {"block_id": "b2", "type": "paragraph", "text": "def solve(x):", "order": 2, "confidence": 0.8},
        ],
    )

    classified = BlockClassifier().classify(page)

    assert classified.blocks[0].block_type == "question"
    assert classified.blocks[1].block_type == "code"


def test_document_ai_pipeline_supports_hindi_subject_analysis() -> None:
    pipeline = DocumentAIPipeline()
    legacy_payload = {
        "document_type": "Handwritten Notes",
        "subject": "Hindi",
        "full_text": "प्रश्न 1\nउत्तर - यह एक वाक्य है।",
        "ocr_confidence": 0.82,
        "reading_order_confidence": 0.88,
        "page_has_diagram": False,
        "blocks": [
            {"block_id": "b1", "type": "paragraph", "text": "प्रश्न 1", "order": 1, "confidence": 0.82},
            {"block_id": "b2", "type": "paragraph", "text": "उत्तर - यह एक वाक्य है।", "order": 2, "confidence": 0.82},
        ],
        "diagrams": [],
        "equations": [],
        "chemical_equations": [],
        "extraction_warnings": [],
    }

    canonical = pipeline.build_from_legacy(page_number=1, legacy_payload=legacy_payload)

    assert canonical["subjects"][0]["subject"] == "Hindi"
    assert canonical["analyses"]["Hindi"]["subject"] == "Hindi"
    assert canonical["analyses"]["Hindi"]["metadata"]["script_preserved"] is True
