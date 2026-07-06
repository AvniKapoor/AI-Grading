from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

import cv2

from app.ocr.paddle_service import PaddleOCRService
from app.ocr.postprocess import OCRPostProcessor
from app.ocr.runtime import configure_paddle_runtime


SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".pdf"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark OCR quality on answer-sheet scans.")
    parser.add_argument("input_dir", type=Path, help="Folder containing scanned answer-sheet images/PDFs.")
    parser.add_argument("--output-dir", type=Path, default=Path("backend/processed/ocr_benchmark"), help="Folder for benchmark output.")
    parser.add_argument("--language", default="mixed", help="Requested OCR language: en, hi, ta, mixed.")
    parser.add_argument("--source-kind", default="submission", help="OCR source kind for preprocessing.")
    parser.add_argument("--llm-correct", action="store_true", help="Run optional LLM correction on cleaned OCR text.")
    parser.add_argument("--compare-modes", action="store_true", help="Benchmark one page with document and answer_sheet engine modes.")
    return parser.parse_args()


async def benchmark_file(
    service: PaddleOCRService,
    postprocessor: OCRPostProcessor,
    file_path: Path,
    output_dir: Path,
    language: str,
    source_kind: str,
    llm_correct: bool,
) -> dict[str, Any]:
    result = await service.extract(file_path, source_kind=source_kind, language=language)
    corrected_pages: list[str] = []
    page_payloads: list[dict[str, Any]] = []

    for page in result.pages:
        corrected_text = page.cleaned_text
        if llm_correct and corrected_text.strip():
            corrected_text = await postprocessor.llm_correct(corrected_text)
        corrected_pages.append(corrected_text)
        debug_path = draw_debug_boxes(page, output_dir / "debug", file_path.stem)
        page_payloads.append(
            {
                "page": page.page,
                "raw_text": page.raw_text,
                "cleaned_text": page.cleaned_text,
                "corrected_text": corrected_text,
                "confidence": page.confidence,
                "selected_language": page.selected_language,
                "detected_language": page.detected_language,
                "preprocessing": page.preprocessing,
                "source_image_path": page.source_image_path,
                "processed_image_path": page.processed_image_path,
                "debug_image_path": str(debug_path) if debug_path else None,
                "blocks": [
                    {
                        "text": block.text,
                        "confidence": block.confidence,
                        "bbox": block.bbox,
                        "reading_order": block.reading_order,
                    }
                    for block in page.blocks
                ],
                "variants": page.ocr_runs,
            }
        )

    raw_text = "\n\n".join(page.raw_text for page in result.pages if page.raw_text.strip())
    cleaned_text = "\n\n".join(page.cleaned_text for page in result.pages if page.cleaned_text.strip())
    corrected_text = "\n\n".join(text for text in corrected_pages if text.strip())

    return {
        "filename": file_path.name,
        "language": language,
        "page_count": len(result.pages),
        "average_confidence": result.average_confidence,
        "raw_text": raw_text,
        "cleaned_text": cleaned_text,
        "corrected_text": corrected_text,
        "pages": page_payloads,
    }


def draw_debug_boxes(page: Any, debug_dir: Path, stem: str) -> Path | None:
    if not page.processed_image_path:
        return None
    image = cv2.imread(page.processed_image_path)
    if image is None:
        return None
    for block in page.blocks:
        x1, y1, x2, y2 = [int(value) for value in block.bbox]
        cv2.rectangle(image, (x1, y1), (x2, y2), (20, 180, 20), 2)
    debug_dir.mkdir(parents=True, exist_ok=True)
    out = debug_dir / f"{stem}_page_{page.page}_boxes.png"
    cv2.imwrite(str(out), image)
    return out


async def main() -> None:
    args = parse_args()
    configure_paddle_runtime()
    service = PaddleOCRService()
    postprocessor = OCRPostProcessor()
    if not args.input_dir.exists():
        raise SystemExit(
            f"Input directory does not exist: {args.input_dir}\n"
            "Pass a real folder that contains scans, for example:\n"
            "python -m app.ocr.benchmark ./samples --language mixed --output-dir backend/processed/ocr_benchmark"
        )
    if not args.input_dir.is_dir():
        raise SystemExit(f"Input path is not a directory: {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    text_dir = args.output_dir / "texts"
    text_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(path for path in args.input_dir.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES)
    if not files:
        raise SystemExit(
            f"No supported scan files were found in: {args.input_dir}\n"
            f"Supported extensions: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
        )
    payload: list[dict[str, Any]] = []
    for file_path in files:
        item = await benchmark_file(
            service=service,
            postprocessor=postprocessor,
            file_path=file_path,
            output_dir=args.output_dir,
            language=args.language,
            source_kind=args.source_kind,
            llm_correct=args.llm_correct,
        )
        payload.append(item)
        (text_dir / f"{file_path.stem}.raw.txt").write_text(item["raw_text"], encoding="utf-8")
        (text_dir / f"{file_path.stem}.cleaned.txt").write_text(item["cleaned_text"], encoding="utf-8")
        (text_dir / f"{file_path.stem}.corrected.txt").write_text(item["corrected_text"], encoding="utf-8")

    summary = {
        "input_dir": str(args.input_dir),
        "language": args.language,
        "source_kind": args.source_kind,
        "file_count": len(payload),
        "results": payload,
    }
    if args.compare_modes and files:
        summary["mode_benchmark"] = await benchmark_modes(service, files[0], args.language, args.source_kind)
    (args.output_dir / "benchmark.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


async def benchmark_modes(service: PaddleOCRService, file_path: Path, language: str, source_kind: str) -> dict[str, Any]:
    image_paths = await asyncio.to_thread(service._to_images, file_path, source_kind, None)
    if not image_paths:
        return {}
    image_path = image_paths[0]
    image = cv2.imread(str(image_path))
    if image is None:
        return {"image_path": str(image_path), "error": "Image load failed"}
    variants, _meta = service.preprocess_image(image, source_kind)
    sample = variants.get("original")
    if sample is None:
        sample = next(iter(variants.values()))
    sample_path = service._save_variant_image(image_path, 1, "benchmark", sample)
    result: dict[str, Any] = {"image_path": str(sample_path), "language": language}
    for mode in ("document", "answer_sheet"):
        started = asyncio.get_running_loop().time()
        try:
            await asyncio.to_thread(service._run_ocr, sample_path, language, "benchmark", 1, mode)
            result[mode] = {"duration_ms": int((asyncio.get_running_loop().time() - started) * 1000), "status": "ok"}
        except Exception as exc:
            result[mode] = {"duration_ms": int((asyncio.get_running_loop().time() - started) * 1000), "status": "error", "error": str(exc)}
    return result


if __name__ == "__main__":
    asyncio.run(main())
