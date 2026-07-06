import re


def normalize_text(text: str) -> str:
    normalized = text.replace("\r", "\n")
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    normalized = re.sub(r"(?i)\bq\s+(\d+)", r"Q\1", normalized)
    return normalized.strip()
