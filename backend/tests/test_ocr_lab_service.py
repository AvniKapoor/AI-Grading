from io import BytesIO
from pathlib import Path

from fastapi import UploadFile

from app.config import Settings
from app.services.ocr_lab_service import OCRLabService


class StubOCR:
    def __init__(self, full_text: str = "Bio answer") -> None:
        self.full_text = full_text

    async def extract_pages(self, image_paths, language=None, debug_context=None, selected_subject=None):  # noqa: ANN001
        page = type(
            "Page",
            (),
            {
                "page": 1,
                "structured_json": {"full_text": self.full_text},
                "projected_text": self.full_text,
                "detected_language": language,
                "confidence": 0.8,
                "original_image_path": str(image_paths[0]),
                "processed_image_path": str(image_paths[0]),
            },
        )()
        return type(
            "Run",
            (),
            {"pages": [page], "full_text": self.full_text, "average_confidence": 0.8},
        )()


def test_ocr_lab_service_reports_missing_saved_file(tmp_path: Path) -> None:
    settings = Settings(upload_dir=tmp_path / "uploads", processed_dir=tmp_path / "processed", report_dir=tmp_path / "reports")
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    settings.report_dir.mkdir(parents=True, exist_ok=True)

    service = OCRLabService(settings=settings, ocr=StubOCR())
    upload = UploadFile(filename="bio.png", file=BytesIO(b"image-bytes"))

    original_save_upload = __import__("app.services.ocr_lab_service", fromlist=["save_upload"]).save_upload

    def fake_save_upload(*args, **kwargs):  # noqa: ANN001
        return tmp_path / "uploads" / "missing.png"

    import app.services.ocr_lab_service as ocr_lab_module

    ocr_lab_module.save_upload = fake_save_upload
    try:
        result = __import__("asyncio").run(service.extract_batch([upload], language="en"))
    finally:
        ocr_lab_module.save_upload = original_save_upload

    assert result["runs"][0]["status"] == "failed"
    assert "Uploaded file was not saved" in result["runs"][0]["error"]


def test_ocr_lab_service_preserves_detailed_error(tmp_path: Path) -> None:
    settings = Settings(upload_dir=tmp_path / "uploads", processed_dir=tmp_path / "processed", report_dir=tmp_path / "reports")
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    settings.report_dir.mkdir(parents=True, exist_ok=True)

    class EmptyOCR:
        async def extract_pages(self, image_paths, language=None, debug_context=None, selected_subject=None):  # noqa: ANN001
            page = type(
                "Page",
                (),
                {
                    "page": 1,
                    "structured_json": {},
                    "projected_text": "",
                    "detected_language": language,
                    "confidence": 0.0,
                    "original_image_path": str(image_paths[0]),
                    "processed_image_path": str(image_paths[0]),
                },
            )()
            return type("Run", (), {"pages": [page], "full_text": "", "average_confidence": 0.0})()

    service = OCRLabService(settings=settings, ocr=EmptyOCR())
    upload = UploadFile(filename="bio.png", file=BytesIO(b"image-bytes"))

    result = __import__("asyncio").run(service.extract_batch([upload], language="en"))

    assert result["runs"][0]["status"] == "failed"
    assert "Qwen OCR returned no extracted text" in result["runs"][0]["error"]


def test_ocr_lab_service_passes_selected_subject(tmp_path: Path) -> None:
    settings = Settings(upload_dir=tmp_path / "uploads", processed_dir=tmp_path / "processed", report_dir=tmp_path / "reports")
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    settings.report_dir.mkdir(parents=True, exist_ok=True)

    class SubjectOCR(StubOCR):
        def __init__(self):
            super().__init__("Math answer")
            self.selected_subject = None

        async def extract_pages(self, image_paths, language=None, debug_context=None, selected_subject=None):  # noqa: ANN001
            self.selected_subject = selected_subject
            return await super().extract_pages(
                image_paths,
                language=language,
                debug_context=debug_context,
                selected_subject=selected_subject,
            )

    ocr = SubjectOCR()
    service = OCRLabService(settings=settings, ocr=ocr)
    upload = UploadFile(filename="math.png", file=BytesIO(b"image-bytes"))

    result = __import__("asyncio").run(service.extract_batch([upload], language="en", selected_subject="Mathematics"))

    assert ocr.selected_subject == "Mathematics"
    assert result["selected_subject"] == "Mathematics"
    assert result["runs"][0]["selected_subject"] == "Mathematics"
    assert result["runs"][0]["pages"][0]["selected_subject"] == "Mathematics"
