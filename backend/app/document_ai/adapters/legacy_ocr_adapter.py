from __future__ import annotations

from typing import Any


class LegacyOCRAdapter:
    def attach(self, legacy_payload: dict[str, Any], canonical_payload: dict[str, Any]) -> dict[str, Any]:
        enriched = dict(legacy_payload)
        enriched["document_ai"] = canonical_payload
        return enriched
