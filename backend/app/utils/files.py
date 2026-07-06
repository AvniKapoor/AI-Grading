from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile


ALLOWED_EXTENSIONS = {".pdf", ".docx", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}


def safe_upload_name(upload: UploadFile) -> str:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Only PDF, DOCX, and image files are supported")
    stem = Path(upload.filename or "upload").stem.replace(" ", "_")[:80]
    return f"{uuid4().hex}_{stem}{suffix}"


def save_upload(upload: UploadFile, directory: Path, max_bytes: int | None = None) -> Path:
    filename = safe_upload_name(upload)
    path = directory / filename
    size = 0
    with path.open("wb") as handle:
        while chunk := upload.file.read(1024 * 1024):
            size += len(chunk)
            if max_bytes is not None and size > max_bytes:
                path.unlink(missing_ok=True)
                raise ValueError("Uploaded file exceeds the configured size limit")
            handle.write(chunk)
    return path
