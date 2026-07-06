import logging
import os
from pathlib import Path
import time
import sys
import types
from types import SimpleNamespace

import numpy as np

from app.ocr.contracts import OCRPage as OCRStructuredPage
from app.ocr.diagnostics import reset_request_context, set_request_context
from app.ocr.language_router import OCRLanguageRouter
from app.ocr.ocr_engine import PaddleOCREngine
from app.ocr.paddle_provider import PaddleOCRProvider
from app.ocr.paddle_service import OCRVariantResult, PaddleOCRService
from app.ocr.postprocess import OCRPostProcessor
from app.ocr import runtime as runtime_module
from app.ocr.runtime import configure_paddle_runtime
from app.utils.language import paddle_language_candidates


def test_remove_borders_preserves_top_margin_for_submission_like_scan() -> None:
    service = PaddleOCRService()
    image = np.full((400, 300), 255, dtype=np.uint8)
    image[8:40, 30:240] = 0
    image[80:220, 30:260] = 0

    cropped, crop_box = service.remove_borders(image)

    assert cropped.shape[0] >= 230
    assert crop_box[1] == 0


def test_preprocess_image_includes_requested_variants() -> None:
    service = PaddleOCRService()
    image = np.full((200, 160, 3), 255, dtype=np.uint8)

    variants, meta = service.preprocess_image(image, "submission")

    assert set(variants) >= {"original", "grayscale", "notebook_enhanced", "notebook_binary", "line_softened", "contrast_enhanced", "adaptive_threshold", "sharpened"}
    assert meta["resize_factor"] >= 1.0


def test_correct_orientation_keeps_landscape_notebook_page_upright() -> None:
    service = PaddleOCRService()
    image = np.full((407, 735), 255, dtype=np.uint8)
    for y in range(40, 380, 32):
        image[y:y + 2, 40:700] = 180
    image[70:85, 90:500] = 0
    image[120:135, 120:520] = 0

    oriented, rotation = service.correct_orientation(image)

    assert rotation == 0
    assert oriented.shape == image.shape


def test_correct_orientation_rotates_when_vertical_lines_dominate() -> None:
    service = PaddleOCRService()
    image = np.full((407, 735), 255, dtype=np.uint8)
    for x in range(50, 700, 30):
        image[40:380, x:x + 2] = 0

    oriented, rotation = service.correct_orientation(image)

    assert rotation == 90
    assert oriented.shape[0] == image.shape[1]


def test_paddle_provider_parses_structured_page() -> None:
    provider = PaddleOCRProvider()

    page = provider._parse_page(
        [[[[0, 0], [10, 0], [10, 10], [0, 10]], ("1) Answer text", 0.98)]],
        image_path=Path("/tmp/missing.png"),
        page_number=1,
    )

    assert isinstance(page, OCRStructuredPage)
    assert page.page_number == 1
    assert page.lines[0].text == "1) Answer text"
    assert page.lines[0].confidence == 0.98
    assert page.lines[0].bbox == [0.0, 0.0, 10.0, 10.0]


def test_paddle_provider_normalizes_flat_polygon_bbox() -> None:
    provider = PaddleOCRProvider()

    page = provider._parse_page(
        {"rec_texts": ["Tamil Worksheet"], "rec_scores": [0.94], "rec_boxes": [[0, 0, 80, 0, 80, 18, 0, 18]]},
        image_path=Path("/tmp/missing.png"),
        page_number=1,
    )

    assert page.lines[0].bbox == [0.0, 0.0, 80.0, 18.0]


def test_paddle_service_engine_init_falls_back_to_en(monkeypatch) -> None:
    calls: list[str] = []

    class FakePaddleOCR:
        def __init__(self, *, use_angle_cls: bool, lang: str) -> None:
            calls.append(lang)
            if lang == "hi":
                raise RuntimeError("No models are available for lang='hi'")

        def ocr(self, image_path: str, cls: bool = True):  # noqa: ARG002
            return []

    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCR=FakePaddleOCR))
    service = PaddleOCRService()

    engine = service._engine_instance("hi")

    assert engine is service._engines["document:en"]
    assert calls == ["hi", "en"]


def test_paddle_provider_engine_init_falls_back_to_en(monkeypatch) -> None:
    calls: list[str] = []

    class FakePaddleOCR:
        def __init__(self, *, use_angle_cls: bool, lang: str) -> None:
            calls.append(lang)
            if lang == "hi":
                raise RuntimeError("No models are available for lang='hi'")

        def ocr(self, image_path: str, cls: bool = True):  # noqa: ARG002
            return []

    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCR=FakePaddleOCR))
    provider = PaddleOCRProvider()

    engine = provider._engine_instance("hi")

    assert engine is provider._engines["en"]
    assert calls == ["hi", "en"]


def test_variant_score_prefers_tamil_script_over_anchor_only_output() -> None:
    service = PaddleOCRService()

    anchor_only = service._build_variant_result(
        method="contrast_enhanced",
        text="1.\n2\n3.\n4\n5.\nb.\nZ.\n8.",
        confidence=0.88,
        blocks=[],
        orientation_degrees=90,
        tables=[],
        image_path=Path("/tmp/anchor.png"),
        selected_language="ta",
        detected_language="en",
        detected_anchors=["1", "2", "3", "4", "5", "8"],
        duplicate_line_count=0,
        junk_ratio=0.0,
        requested_language="ta",
    )
    tamil_bearing = service._build_variant_result(
        method="grayscale",
        text="30\n3.\n5.தாம\nb.\nZ.",
        confidence=0.86,
        blocks=[],
        orientation_degrees=0,
        tables=[],
        image_path=Path("/tmp/tamil.png"),
        selected_language="ta",
        detected_language="mixed",
        detected_anchors=["30", "3", "5"],
        duplicate_line_count=0,
        junk_ratio=0.05,
        requested_language="ta",
    )

    assert tamil_bearing.script_char_count > 0
    assert anchor_only.script_char_count == 0
    assert service._variant_score(tamil_bearing) > service._variant_score(anchor_only)


def test_variant_score_prefers_devanagari_for_hindi_requests() -> None:
    service = PaddleOCRService()

    hindi = service._build_variant_result(
        method="original",
        text="1. उत्तर\n2. परीक्षा",
        confidence=0.81,
        blocks=[],
        orientation_degrees=0,
        tables=[],
        image_path=Path("/tmp/hi.png"),
        selected_language="hi",
        detected_language="hi",
        detected_anchors=["1", "2"],
        duplicate_line_count=0,
        junk_ratio=0.02,
        requested_language="hi",
    )
    numeric = service._build_variant_result(
        method="contrast_enhanced",
        text="1.\n2.\n3.",
        confidence=0.9,
        blocks=[],
        orientation_degrees=0,
        tables=[],
        image_path=Path("/tmp/numeric.png"),
        selected_language="hi",
        detected_language="en",
        detected_anchors=["1", "2", "3"],
        duplicate_line_count=0,
        junk_ratio=0.0,
        requested_language="hi",
    )

    assert hindi.script_char_count > 0
    assert service._variant_score(hindi) > service._variant_score(numeric)


def test_variant_score_prefers_mixed_script_content_for_mixed_requests() -> None:
    service = PaddleOCRService()

    mixed = service._build_variant_result(
        method="sharpened",
        text="1. Water நீர்",
        confidence=0.8,
        blocks=[],
        orientation_degrees=0,
        tables=[],
        image_path=Path("/tmp/mixed.png"),
        selected_language="ta",
        detected_language="mixed",
        detected_anchors=["1"],
        duplicate_line_count=0,
        junk_ratio=0.02,
        requested_language="mixed",
    )
    anchor_only = service._build_variant_result(
        method="adaptive_threshold",
        text="1.\n2.\n3.",
        confidence=0.92,
        blocks=[],
        orientation_degrees=0,
        tables=[],
        image_path=Path("/tmp/anchors.png"),
        selected_language="ta",
        detected_language="en",
        detected_anchors=["1", "2", "3"],
        duplicate_line_count=0,
        junk_ratio=0.0,
        requested_language="mixed",
    )

    assert service._variant_score(mixed) > service._variant_score(anchor_only)


def test_variant_score_preserves_english_preference_for_higher_confidence_text() -> None:
    service = PaddleOCRService()

    better_english = service._build_variant_result(
        method="original",
        text="This is a clear English answer.",
        confidence=0.95,
        blocks=[],
        orientation_degrees=0,
        tables=[],
        image_path=Path("/tmp/en-good.png"),
        selected_language="en",
        detected_language="en",
        detected_anchors=[],
        duplicate_line_count=0,
        junk_ratio=0.0,
        requested_language="en",
    )
    worse_english = service._build_variant_result(
        method="grayscale",
        text="This answer is less clear",
        confidence=0.82,
        blocks=[],
        orientation_degrees=0,
        tables=[],
        image_path=Path("/tmp/en-bad.png"),
        selected_language="en",
        detected_language="en",
        detected_anchors=[],
        duplicate_line_count=0,
        junk_ratio=0.04,
        requested_language="en",
    )

    assert service._variant_score(better_english) > service._variant_score(worse_english)


def test_paddle_language_candidates_maps_hindi_aliases_and_disables_mixed_expansion() -> None:
    assert paddle_language_candidates("hi") == ["hi"]
    assert paddle_language_candidates("hindi") == ["hi"]
    assert paddle_language_candidates("devanagari") == ["hi"]
    assert paddle_language_candidates("mixed") == ["en"]


def test_extract_image_page_reuses_cached_raw_result_without_extra_ocr(monkeypatch) -> None:
    service = PaddleOCRService()
    fake_image = np.full((200, 200, 3), 255, dtype=np.uint8)
    monkeypatch.setattr("app.ocr.paddle_service.cv2.imread", lambda path: fake_image)
    monkeypatch.setattr(
        service,
        "preprocess_image",
        lambda image, source_kind: (
            {
                "original": fake_image,
                "notebook_enhanced": fake_image,
                "notebook_binary": fake_image,
                "line_softened": fake_image,
                "grayscale": fake_image,
                "contrast_enhanced": fake_image,
                "adaptive_threshold": fake_image,
                "sharpened": fake_image,
            },
            {"rotation": 0, "deskew_angle": 0.0, "resize_factor": 1.0, "crop_box": [0, 0, 200, 200]},
        ),
    )
    monkeypatch.setattr(service, "_save_variant_image", lambda original_path, page_number, method, image: Path(f"/tmp/{method}.png"))

    calls: list[str] = []

    def fake_run(path: Path, language: str, **kwargs):  # noqa: ARG001
        calls.append(path.stem)
        text = {
            "original": "1) This is a clear answer line",
            "notebook_enhanced": "1) short",
            "notebook_binary": "1) clearer notebook answer",
            "line_softened": "1) notes",
        }[path.stem]
        confidence = {"original": 0.95, "notebook_enhanced": 0.8, "notebook_binary": 0.82, "line_softened": 0.79}[path.stem]
        return [[[[0, 0], [40, 0], [40, 20], [0, 20]], (text, confidence)]]

    monkeypatch.setattr(service, "_run_ocr", fake_run)

    page = service._extract_image_page(Path("/tmp/sample.png"), 1, "generic", "en")

    assert calls == ["original", "notebook_enhanced", "notebook_binary", "line_softened"]
    assert page.candidate_run_count == 4
    assert page.fallback_used is False
    assert set(page.timing_breakdown) == {
        "preprocessing_ms",
        "primary_ocr_ms",
        "fallback_ocr_ms",
        "selected_parse_ms",
        "postprocessing_ms",
        "total_ms",
    }
    assert page.timing_breakdown["fallback_ocr_ms"] == 0


def test_extract_image_page_executes_fallback_variants_for_weak_primary(monkeypatch) -> None:
    service = PaddleOCRService()
    fake_image = np.full((200, 200, 3), 255, dtype=np.uint8)
    monkeypatch.setattr("app.ocr.paddle_service.cv2.imread", lambda path: fake_image)
    monkeypatch.setattr(
        service,
        "preprocess_image",
        lambda image, source_kind: (
            {
                "original": fake_image,
                "notebook_enhanced": fake_image,
                "notebook_binary": fake_image,
                "line_softened": fake_image,
                "grayscale": fake_image,
                "contrast_enhanced": fake_image,
                "adaptive_threshold": fake_image,
                "sharpened": fake_image,
            },
            {"rotation": 0, "deskew_angle": 0.0, "resize_factor": 1.0, "crop_box": [0, 0, 200, 200]},
        ),
    )
    monkeypatch.setattr(service, "_save_variant_image", lambda original_path, page_number, method, image: Path(f"/tmp/{method}.png"))

    calls: list[str] = []

    def fake_run(path: Path, language: str, **kwargs):  # noqa: ARG001
        calls.append(path.stem)
        if path.stem in {"original", "notebook_enhanced", "notebook_binary", "line_softened"}:
            return [[[[0, 0], [30, 0], [30, 20], [0, 20]], ("1.", 0.76)]]
        return [[[[0, 0], [60, 0], [60, 20], [0, 20]], ("1) Fallback recovered enough answer text", 0.92)]]

    monkeypatch.setattr(service, "_run_ocr", fake_run)

    page = service._extract_image_page(Path("/tmp/sample.png"), 1, "generic", "en")

    assert page.fallback_used is True
    assert page.candidate_run_count == 8
    assert set(calls) == {"original", "notebook_enhanced", "notebook_binary", "line_softened", "grayscale", "contrast_enhanced", "adaptive_threshold", "sharpened"}
    assert page.timing_breakdown["fallback_ocr_ms"] >= 0


def test_detect_diagram_regions_returns_labels_for_clustered_blocks() -> None:
    service = PaddleOCRService()
    blocks = [
        type("B", (), {"text": "Plasmid", "bbox": [80, 60, 140, 80]})(),
        type("B", (), {"text": "Genomic DNA", "bbox": [120, 90, 210, 112]})(),
        type("B", (), {"text": "Nucleoid", "bbox": [105, 125, 170, 145]})(),
    ]

    regions = service._detect_diagram_regions(blocks, 400, 600)

    assert len(regions) == 1
    assert regions[0]["labels"] == ["Plasmid", "Genomic DNA", "Nucleoid"]


def test_postprocess_preserves_numbering_and_dedupes_lines() -> None:
    postprocessor = OCRPostProcessor()

    result = postprocessor.cleanup_text("1) விடை\n1) விடை\n2 ] தேர்வு", "ta", mode="answer_block")

    assert result.text == "1. விடை\n2. தேர்வு"
    assert any(item["source"] == "dedupe" for item in result.corrections)


def test_postprocess_page_cleanup_does_not_rewrite_leading_letters() -> None:
    postprocessor = OCRPostProcessor()

    result = postprocessor.cleanup_text("Pookaryotic Cells\nBacteria", "en")

    assert result.text == "Pookaryotic Cells\nBacteria"
    assert "P. ookaryotic" not in result.text
    assert "B. acteria" not in result.text


def test_reconstruct_lines_merges_fragmented_blocks_into_sentence_lines() -> None:
    service = PaddleOCRService()
    blocks = [
        service._parse_blocks([[[[10, 10], [40, 10], [40, 28], [10, 28]], ("यह", 0.9)]])[0],
        service._parse_blocks([[[[48, 10], [120, 10], [120, 28], [48, 28]], ("परीक्षा", 0.91)]])[0],
        service._parse_blocks([[[[128, 10], [185, 10], [185, 28], [128, 28]], ("उत्तर", 0.92)]])[0],
        service._parse_blocks([[[[12, 44], [44, 44], [44, 62], [12, 62]], ("दूसरी", 0.88)]])[0],
        service._parse_blocks([[[[52, 44], [88, 44], [88, 62], [52, 62]], ("पंक्ति", 0.87)]])[0],
    ]
    for index, block in enumerate(blocks, start=1):
        block.reading_order = index

    lines = service._reconstruct_lines(blocks)

    assert [line["text"] for line in lines] == ["यह परीक्षा उत्तर", "दूसरी पंक्ति"]


def test_extract_image_page_uses_reconstructed_lines_for_raw_text(monkeypatch) -> None:
    service = PaddleOCRService()
    fake_image = np.full((200, 200, 3), 255, dtype=np.uint8)
    monkeypatch.setattr("app.ocr.paddle_service.cv2.imread", lambda path: fake_image)
    monkeypatch.setattr(
        service,
        "preprocess_image",
        lambda image, source_kind: (
            {
                "original": fake_image,
                "notebook_enhanced": fake_image,
                "notebook_binary": fake_image,
                "line_softened": fake_image,
                "grayscale": fake_image,
                "contrast_enhanced": fake_image,
                "adaptive_threshold": fake_image,
                "sharpened": fake_image,
            },
            {"rotation": 0, "deskew_angle": 0.0, "resize_factor": 1.0, "crop_box": [0, 0, 200, 200]},
        ),
    )
    monkeypatch.setattr(service, "_save_variant_image", lambda original_path, page_number, method, image: Path(f"/tmp/{method}.png"))

    def fake_run(path: Path, language: str, **kwargs):  # noqa: ARG001
        return [
            [[[10, 10], [45, 10], [45, 28], [10, 28]], ("Pookaryotic", 0.96)],
            [[[52, 10], [90, 10], [90, 28], [52, 28]], ("Cells", 0.95)],
            [[[10, 44], [40, 44], [40, 62], [10, 62]], ("Bacteria", 0.94)],
        ]

    monkeypatch.setattr(service, "_run_ocr", fake_run)

    page = service._extract_image_page(Path("/tmp/sample.png"), 1, "generic", "en")

    assert page.raw_text == "Pookaryotic Cells\nBacteria"
    assert page.cleaned_text == "Pookaryotic Cells\nBacteria"
    assert page.cleanup_mode == "page_minimal"
    assert [line["text"] for line in page.reconstructed_lines] == ["Pookaryotic Cells", "Bacteria"]
    assert page.layout_blocks[0]["block_type"] in {"paragraph", "heading"}
    assert page.projected_raw_text == page.raw_text
    assert page.layout_metrics["block_count"] >= 1


def test_execute_variant_offsets_region_boxes_back_to_page_space(monkeypatch) -> None:
    service = PaddleOCRService()
    monkeypatch.setattr(service, "_run_ocr", lambda *args, **kwargs: [[[[0, 0], [20, 0], [20, 12], [0, 12]], ("விடை", 0.9)]])  # noqa: ARG005
    monkeypatch.setattr(service, "_image_file_metadata", lambda path: {"shape": (100, 100, 3)})  # noqa: ARG005

    run = service._execute_variant(
        variant_path=Path("/tmp/region.png"),
        page_number=1,
        method="notebook_binary",
        ocr_language="ta",
        preprocess_meta={"rotation": 0, "deskew_angle": 0.0, "resize_factor": 1.0, "crop_box": [0, 0, 100, 100]},
        requested_language="ta",
        stage="region:top_half",
        ocr_mode="answer_sheet",
        region_name="top_half",
        region_box=[10, 30, 80, 90],
    )

    assert run is not None
    assert run.blocks[0].bbox == [10.0, 30.0, 30.0, 42.0]
    assert run.region_name == "top_half"
    assert run.region_box == [10, 30, 80, 90]


def test_merge_page_blocks_prefers_fuller_script_bearing_duplicate() -> None:
    service = PaddleOCRService()
    left = OCRVariantResult(
        method="original",
        text="",
        confidence=0.8,
        blocks=[SimpleNamespace(text="1.", confidence=0.94, bbox=[10, 10, 50, 30], reading_order=1, kind="text")],
        orientation_degrees=0,
        tables=[],
        image_path=Path("/tmp/original.png"),
    )
    right_block = SimpleNamespace(text="1) விடை", confidence=0.88, bbox=[12, 11, 58, 31], reading_order=1, kind="text")
    region = OCRVariantResult(
        method="notebook_binary",
        text="",
        confidence=0.82,
        blocks=[right_block],
        orientation_degrees=0,
        tables=[],
        image_path=Path("/tmp/region.png"),
        region_name="top_half",
        region_box=[0, 0, 100, 100],
        stage="region:top_half",
    )

    merged, diagnostics, coverage = service._merge_page_blocks(left, [region], 100, 100)

    assert len(merged) == 1
    assert merged[0].text == "1) விடை"
    assert diagnostics["deduped_count"] == 1
    assert coverage["regions_used"] == ["top_half"]


def test_merge_page_blocks_discards_invalid_geometry() -> None:
    service = PaddleOCRService()
    base = OCRVariantResult(
        method="original",
        text="",
        confidence=0.8,
        blocks=[
            SimpleNamespace(text="valid", confidence=0.9, bbox=[10, 10, 80, 26], reading_order=1, kind="text"),
            SimpleNamespace(text="bad", confidence=0.9, bbox=[0, 0, 0, 0], reading_order=2, kind="text"),
        ],
        orientation_degrees=0,
        tables=[],
        image_path=Path("/tmp/base.png"),
    )

    merged, diagnostics, _coverage = service._merge_page_blocks(base, [], 100, 100)

    assert len(merged) == 1
    assert merged[0].text == "valid"
    assert diagnostics["invalid_candidate_count"] == 1


def test_extract_image_page_runs_regions_for_tamil_and_recovers_header(monkeypatch) -> None:
    service = PaddleOCRService()
    fake_image = np.full((220, 180, 3), 255, dtype=np.uint8)
    monkeypatch.setattr("app.ocr.paddle_service.cv2.imread", lambda path: fake_image)
    monkeypatch.setattr(
        service,
        "preprocess_image",
        lambda image, source_kind: (
            {
                "original": fake_image,
                "notebook_enhanced": fake_image,
                "notebook_binary": fake_image,
                "line_softened": fake_image,
                "grayscale": fake_image,
                "contrast_enhanced": fake_image,
                "adaptive_threshold": fake_image,
                "sharpened": fake_image,
            },
            {"rotation": 0, "deskew_angle": 0.0, "resize_factor": 1.0, "crop_box": [0, 0, 180, 220]},
        ),
    )
    monkeypatch.setattr(service, "_save_variant_image", lambda original_path, page_number, method, image: Path(f"/tmp/{method}.png"))
    monkeypatch.setattr(service, "_save_variant_region_image", lambda original_path, page_number, method, region_name, image: Path(f"/tmp/{method}_{region_name}.png"))

    def fake_run(path: Path, language: str, **kwargs):  # noqa: ARG001
        stem = path.stem
        if "top_half" in stem:
            return [[[[0, 0], [80, 0], [80, 18], [0, 18]], ("Tamil Worksheet", 0.93)]]
        if "middle_band" in stem:
            return [[[[10, 0], [110, 0], [110, 18], [10, 18]], ("* முதல் கேள்வி", 0.9)]]
        if "bottom_half" in stem:
            return [[[[10, 0], [130, 0], [130, 18], [10, 18]], ("இது தொடர்கிறது", 0.89)]]
        return [[[[10, 80], [100, 80], [100, 98], [10, 98]], ("* முதல் கேள்வி", 0.72)]]

    monkeypatch.setattr(service, "_run_ocr", fake_run)

    page = service._extract_image_page(Path("/tmp/sample.png"), 1, "generic", "ta")

    assert len(page.region_runs) > 0
    assert any(run["region_name"] == "top_half" for run in page.region_runs)
    assert "Tamil Worksheet" in page.raw_text
    assert page.merge_diagnostics["retained_count"] >= 2
    assert "top_half" in page.region_coverage["regions_considered"]


def test_should_fallback_from_merged_blocks_when_lines_collapse() -> None:
    service = PaddleOCRService()
    merged_blocks = [
        SimpleNamespace(text=f"line {index}", confidence=0.9, bbox=[10 + index, 10, 24 + index, 24], reading_order=index, kind="text")
        for index in range(1, 31)
    ]
    reconstructed_lines = [
        {"id": 1, "text": " ".join(f"line {index}" for index in range(1, 16))},
        {"id": 2, "text": " ".join(f"line {index}" for index in range(16, 31))},
    ]
    base_blocks = [
        SimpleNamespace(text="Tamil Worksheet", confidence=0.95, bbox=[10, 10, 80, 26], reading_order=1, kind="text"),
        SimpleNamespace(text="முதல் கேள்வி", confidence=0.94, bbox=[12, 36, 140, 52], reading_order=2, kind="text"),
    ]

    assert service._should_fallback_from_merged_blocks(merged_blocks, reconstructed_lines, base_blocks) is True


def test_should_run_vision_assist_for_diagram_or_math_like_page() -> None:
    service = PaddleOCRService()
    best = OCRVariantResult(
        method="original",
        text="F = ma",
        confidence=0.82,
        blocks=[],
        orientation_degrees=0,
        tables=[],
        image_path=Path("/tmp/math.png"),
        projected_text="F = ma",
    )

    assert service._should_run_vision_assist(best, [], 100, 100, [{"bbox": [10, 10, 40, 40]}]) is True


def test_vision_regions_to_blocks_ignores_invalid_regions() -> None:
    service = PaddleOCRService()
    sanitized_regions = [
        service._sanitize_vision_region({"region_type": "equation", "text": "E = mc^2", "bbox": [10, 10, 60, 26], "confidence": 0.9, "equation_like": True}),
        service._sanitize_vision_region({"region_type": "text", "text": "", "bbox": [0, 0, 0, 0], "confidence": 0.1}),
    ]
    blocks = service._vision_regions_to_blocks([region for region in sanitized_regions if region is not None])

    assert len(blocks) == 1
    assert blocks[0].kind == "equation"
    assert blocks[0].text == "E = mc^2"


def test_extract_image_page_merges_vision_regions(monkeypatch) -> None:
    service = PaddleOCRService()
    fake_image = np.full((220, 180, 3), 255, dtype=np.uint8)
    monkeypatch.setattr("app.ocr.paddle_service.cv2.imread", lambda path: fake_image)
    monkeypatch.setattr(
        service,
        "preprocess_image",
        lambda image, source_kind: (
            {"original": fake_image, "grayscale": fake_image, "contrast_enhanced": fake_image, "adaptive_threshold": fake_image, "sharpened": fake_image, "notebook_enhanced": fake_image, "notebook_binary": fake_image, "line_softened": fake_image},
            {"rotation": 0, "deskew_angle": 0.0, "resize_factor": 1.0, "crop_box": [0, 0, 180, 220]},
        ),
    )
    monkeypatch.setattr(service, "_save_variant_image", lambda original_path, page_number, method, image: Path(f"/tmp/{method}.png"))
    monkeypatch.setattr(service, "_should_run_vision_assist", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        service,
        "_run_vision_assist",
        lambda image_path, language, existing_text: (
            [{"region_type": "equation", "text": "E = mc^2", "bbox": [20, 90, 100, 108], "confidence": 0.88, "equation_like": True}],
            {"used": True, "region_count": 1},
        ),
    )

    def fake_run(path: Path, language: str, **kwargs):  # noqa: ARG001
        return [
            [[[10, 10], [120, 10], [120, 28], [10, 28]], ("Science Paper", 0.95)],
            [[[12, 40], [150, 40], [150, 58], [12, 58]], ("Force and motion", 0.92)],
        ]

    monkeypatch.setattr(service, "_run_ocr", fake_run)

    page = service._extract_image_page(Path("/tmp/sample.png"), 1, "generic", "en")

    assert page.vision_assist_used is True
    assert any(region.get("text") == "E = mc^2" for region in page.vision_regions)
    assert "E = mc^2" in page.raw_text


def test_reconstruct_layout_separates_answer_and_paragraph_blocks() -> None:
    service = PaddleOCRService()
    lines = [
        {"id": 1, "text": "1) First answer line", "bbox": [10, 10, 180, 28], "confidence": 0.95, "reading_order": 1, "source_block_orders": [1], "writing_direction": "ltr", "left_edge": 10, "right_edge": 180, "width_ratio": 0.85, "avg_height": 18, "baseline_center": 19, "indent_level": 10},
        {"id": 2, "text": "continued here", "bbox": [12, 34, 170, 52], "confidence": 0.94, "reading_order": 2, "source_block_orders": [2], "writing_direction": "ltr", "left_edge": 12, "right_edge": 170, "width_ratio": 0.79, "avg_height": 18, "baseline_center": 43, "indent_level": 12},
        {"id": 3, "text": "A wrapped paragraph starts", "bbox": [12, 80, 185, 98], "confidence": 0.93, "reading_order": 3, "source_block_orders": [3], "writing_direction": "ltr", "left_edge": 12, "right_edge": 185, "width_ratio": 0.88, "avg_height": 18, "baseline_center": 89, "indent_level": 12},
        {"id": 4, "text": "and continues on next line", "bbox": [13, 104, 188, 122], "confidence": 0.92, "reading_order": 4, "source_block_orders": [4], "writing_direction": "ltr", "left_edge": 13, "right_edge": 188, "width_ratio": 0.9, "avg_height": 18, "baseline_center": 113, "indent_level": 13},
    ]

    page = service._classify_layout_blocks(service._reconstruct_layout(lines, page_number=1))

    assert [block.block_type for block in page.blocks] == ["answer", "paragraph"]
    assert page.blocks[0].metadata["answer_number"] == "1"


def test_reconstruct_layout_keeps_tamil_notebook_bullets_as_list_blocks() -> None:
    service = PaddleOCRService()
    lines = [
        {"id": 1, "text": "Tamil Worksheet", "bbox": [12, 8, 130, 26], "confidence": 0.92, "reading_order": 1, "source_block_orders": [1], "writing_direction": "ltr", "left_edge": 12, "right_edge": 130, "width_ratio": 0.52, "avg_height": 18, "baseline_center": 17, "indent_level": 12},
        {"id": 2, "text": "2 Mark/Q", "bbox": [10, 42, 90, 60], "confidence": 0.9, "reading_order": 2, "source_block_orders": [2], "writing_direction": "ltr", "left_edge": 10, "right_edge": 90, "width_ratio": 0.4, "avg_height": 18, "baseline_center": 51, "indent_level": 10},
        {"id": 3, "text": "* கடிண்ணையை வாசித்தவற்காண்", "bbox": [18, 92, 210, 110], "confidence": 0.91, "reading_order": 3, "source_block_orders": [3], "writing_direction": "ltr", "left_edge": 18, "right_edge": 210, "width_ratio": 0.88, "avg_height": 18, "baseline_center": 101, "indent_level": 18},
        {"id": 4, "text": "யாவலொரு சூட்டுவன", "bbox": [42, 116, 205, 134], "confidence": 0.9, "reading_order": 4, "source_block_orders": [4], "writing_direction": "ltr", "left_edge": 42, "right_edge": 205, "width_ratio": 0.82, "avg_height": 18, "baseline_center": 125, "indent_level": 42},
        {"id": 5, "text": "* இரட்டுற மொழிதல் என்றால் என்ன?", "bbox": [18, 154, 220, 172], "confidence": 0.93, "reading_order": 5, "source_block_orders": [5], "writing_direction": "ltr", "left_edge": 18, "right_edge": 220, "width_ratio": 0.9, "avg_height": 18, "baseline_center": 163, "indent_level": 18},
    ]

    page = service._classify_layout_blocks(service._reconstruct_layout(lines, page_number=1))

    assert [block.block_type for block in page.blocks] == ["heading", "heading", "list", "list"]
    assert page.blocks[2].line_ids == [3, 4]
    assert page.blocks[2].metadata["marker_style"] == "bullet"


def test_variant_score_prefers_layout_coherent_output_over_anchor_only() -> None:
    service = PaddleOCRService()

    coherent = service._build_variant_result(
        method="original",
        text="1) First answer line\ncontinued here\n\nA short paragraph follows",
        confidence=0.84,
        blocks=[],
        orientation_degrees=0,
        tables=[],
        image_path=Path("/tmp/coherent.png"),
        selected_language="en",
        detected_language="en",
        detected_anchors=["1"],
        duplicate_line_count=0,
        junk_ratio=0.02,
        requested_language="en",
        reconstructed_lines=[
            {"id": 1, "text": "1) First answer line", "bbox": [0, 0, 100, 10], "confidence": 0.9, "reading_order": 1, "source_block_orders": [1]},
            {"id": 2, "text": "continued here", "bbox": [0, 14, 90, 24], "confidence": 0.9, "reading_order": 2, "source_block_orders": [2]},
        ],
        layout_blocks=[{"id": 1, "block_type": "answer", "line_ids": [1, 2], "reconstructed_text": "1) First answer line\ncontinued here", "bbox": [0, 0, 100, 24], "confidence": 0.9, "reading_order": 1, "metadata": {"answer_number": "1"}}],
        layout_page={},
        layout_metrics={"layout_continuity_score": 0.9, "paragraph_quality_score": 0.8, "language_script_score": 0.9, "anchor_quality_score": 0.4},
        projected_text="1) First answer line\ncontinued here",
    )
    anchor_only = service._build_variant_result(
        method="contrast_enhanced",
        text="1.\n2.\n3.",
        confidence=0.9,
        blocks=[],
        orientation_degrees=0,
        tables=[],
        image_path=Path("/tmp/anchor-only.png"),
        selected_language="en",
        detected_language="en",
        detected_anchors=["1", "2", "3"],
        duplicate_line_count=0,
        junk_ratio=0.0,
        requested_language="en",
        reconstructed_lines=[],
        layout_blocks=[],
        layout_page={},
        layout_metrics={"layout_continuity_score": 0.1, "paragraph_quality_score": 0.0, "language_script_score": 0.2, "anchor_quality_score": 0.9},
        projected_text="1.\n2.\n3.",
    )

    assert service._variant_score(coherent) > service._variant_score(anchor_only)


def test_variant_score_prefers_fuller_tamil_notebook_page_over_partial_text() -> None:
    service = PaddleOCRService()

    fuller = service._build_variant_result(
        method="notebook_binary",
        text="Tamil Worksheet\n2 Mark/Q\n* முதல் கேள்வி\nஇது தொடர்கிறது\n* இரண்டாம் கேள்வி",
        confidence=0.79,
        blocks=[],
        orientation_degrees=0,
        tables=[],
        image_path=Path("/tmp/notebook-full.png"),
        selected_language="ta",
        detected_language="ta",
        detected_anchors=[],
        duplicate_line_count=0,
        junk_ratio=0.02,
        requested_language="ta",
        layout_metrics={
            "layout_continuity_score": 0.88,
            "paragraph_quality_score": 0.7,
            "page_coverage_score": 0.86,
            "language_script_score": 0.95,
            "anchor_quality_score": 0.0,
            "retained_char_count": 120,
        },
    )
    partial = service._build_variant_result(
        method="original",
        text="* முதல் கேள்வி",
        confidence=0.84,
        blocks=[],
        orientation_degrees=0,
        tables=[],
        image_path=Path("/tmp/notebook-partial.png"),
        selected_language="ta",
        detected_language="ta",
        detected_anchors=[],
        duplicate_line_count=0,
        junk_ratio=0.01,
        requested_language="ta",
        layout_metrics={
            "layout_continuity_score": 0.22,
            "paragraph_quality_score": 0.1,
            "page_coverage_score": 0.18,
            "language_script_score": 0.98,
            "anchor_quality_score": 0.0,
            "retained_char_count": 16,
        },
    )

    assert service._variant_score(fuller) > service._variant_score(partial)


def test_language_router_prefers_detected_script_for_mixed_line() -> None:
    router = OCRLanguageRouter()

    assert router.line_language("Water நீர்", "mixed") == "ta"
    assert router.line_language("परीक्षा answer", "mixed") == "hi"


def test_ocr_mode_for_source_uses_answer_sheet_for_generic_and_submission() -> None:
    service = PaddleOCRService()

    assert service._ocr_mode_for_source("generic") == "answer_sheet"
    assert service._ocr_mode_for_source("submission") == "answer_sheet"
    assert service._ocr_mode_for_source("assessment") == "document"


def test_configure_paddle_runtime_sets_thread_env(monkeypatch) -> None:
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(runtime_module, "_CONFIGURED", False)

    configure_paddle_runtime()

    assert os.environ["OMP_NUM_THREADS"] == "1"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
    assert os.environ["MKL_NUM_THREADS"] == "1"
    assert os.environ["VECLIB_MAXIMUM_THREADS"] == "1"
    assert os.environ["NUMEXPR_NUM_THREADS"] == "1"


def test_engine_cache_logs_miss_then_hit(monkeypatch, caplog) -> None:
    class FakePaddleOCR:
        def __init__(self, *, use_angle_cls: bool, lang: str) -> None:  # noqa: ARG002
            self.lang = lang

        def ocr(self, image_path: str, cls: bool = True):  # noqa: ARG002
            return []

    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCR=FakePaddleOCR))
    service = PaddleOCRService()
    tokens = set_request_context("cid123", "ocr_lab")
    try:
        with caplog.at_level(logging.INFO):
            service._engine_instance("en")
            service._engine_instance("en")
    finally:
        reset_request_context(tokens)

    messages = [record.message for record in caplog.records]
    assert any("paddleocr_engine_cache_miss correlation_id=cid123" in message for message in messages)
    assert any("paddleocr_engine_instance_cache_hit correlation_id=cid123" in message for message in messages)


def test_answer_sheet_mode_disables_heavy_document_stages(monkeypatch) -> None:
    captured: list[dict[str, object]] = []

    class FakePaddleOCR:
        def __init__(self, **kwargs) -> None:
            captured.append(kwargs)

        def ocr(self, image_path: str, cls: bool = True):  # noqa: ARG002
            return []

    monkeypatch.setitem(sys.modules, "paddleocr", types.SimpleNamespace(PaddleOCR=FakePaddleOCR))
    engine = PaddleOCREngine()

    engine.engine("hi", mode="answer_sheet")

    assert captured
    kwargs = captured[0]
    assert kwargs["lang"] == "hi"
    assert kwargs["use_doc_orientation_classify"] is False
    assert kwargs["use_doc_unwarping"] is False
    assert kwargs["use_textline_orientation"] is False


def test_run_ocr_logs_start_finish_and_heartbeat(monkeypatch, caplog) -> None:
    service = PaddleOCRService()
    service.HEARTBEAT_INTERVAL_SECONDS = 0.01

    class FakeEngine:
        def ocr(self, image_path: str, cls: bool = True):  # noqa: ARG002
            time.sleep(0.03)
            return []

    monkeypatch.setattr(service, "_engine_instance", lambda language, mode="document": FakeEngine())  # noqa: ARG005
    monkeypatch.setattr(
        service,
        "_image_file_metadata",
        lambda image_path: {"exists": True, "size_bytes": 123, "shape": (100, 100, 3), "dtype": "uint8", "variance": 12.0},
    )
    tokens = set_request_context("cid456", "submission_extract")
    try:
        with caplog.at_level(logging.INFO):
            service._run_ocr(Path("/tmp/test.png"), "en", method="original", page_number=1)
    finally:
        reset_request_context(tokens)

    messages = [record.message for record in caplog.records]
    assert any("ocr.inference.started correlation_id=cid456" in message for message in messages)
    assert any("ocr.inference.still_running correlation_id=cid456" in message for message in messages)
    assert any("ocr.inference.finished correlation_id=cid456" in message for message in messages)
