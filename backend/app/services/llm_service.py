import json
import re
from typing import Any

import httpx

from app.config import get_settings


class LLMService:
    def __init__(self) -> None:
        self.settings = get_settings()

    async def generate_json(self, prompt: str) -> dict[str, Any]:
        if self.settings.llm_provider.lower() != "ollama":
            raise ValueError("Only LLM_PROVIDER=ollama is supported")
        return await self._ollama(prompt)

    async def _ollama(self, prompt: str) -> dict[str, Any]:
        payload = {
            "model": self.settings.ollama_model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0},
        }
        async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
            response = await client.post(f"{self.settings.ollama_host.rstrip('/')}/api/generate", json=payload)
            response.raise_for_status()
        data = response.json()
        return self._parse_json(data.get("response", "{}"))

    def _parse_json(self, text: str) -> dict[str, Any]:
        text = self._extract_json_object(text)
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            preview = text.strip().replace("\n", " ")[:300]
            raise ValueError(f"LLM did not return JSON. Response preview: {preview}") from exc
        if not isinstance(value, dict):
            raise ValueError("LLM JSON root must be an object")
        return value

    def _extract_json_object(self, value: str) -> str:
        text = value.strip()
        if not text:
            return "{}"
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text, count=1, flags=re.IGNORECASE)
            text = re.sub(r"\s*```$", "", text, count=1)
            text = text.strip()
        try:
            json.loads(text)
            return text
        except json.JSONDecodeError:
            pass
        start = text.find("{")
        if start == -1:
            return text
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[start : index + 1]
        return text
