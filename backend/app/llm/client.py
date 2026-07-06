import json
import re
import time
from typing import Any
import base64
import logging
from pathlib import Path
import subprocess

import httpx

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    async def json(self, system: str, user: str, timeout_seconds: int | None = None) -> dict[str, Any]:
        payload, _meta = await self.json_with_telemetry(system, user, timeout_seconds)
        return payload

    async def image_json(
        self,
        system: str,
        user: str,
        image_path: str | bytes | Any,
        model: str | None = None,
        timeout_seconds: int | None = None,
    ) -> dict[str, Any]:
        provider = self.settings.ocr_vision_provider.lower()
        if provider != "ollama":
            raise RuntimeError(f"Unsupported OCR_VISION_PROVIDER={self.settings.ocr_vision_provider}")
        return await self._ollama_image(system, user, image_path, model=model, timeout_seconds=timeout_seconds)

    async def image_json_with_debug(
        self,
        system: str,
        user: str,
        image_path: str | bytes | Any,
        model: str | None = None,
        timeout_seconds: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        provider = self.settings.ocr_vision_provider.lower()
        if provider != "ollama":
            raise RuntimeError(f"Unsupported OCR_VISION_PROVIDER={self.settings.ocr_vision_provider}")
        return await self._ollama_image_debug(system, user, image_path, model=model, timeout_seconds=timeout_seconds)

    async def image_text(
        self,
        system: str,
        user: str,
        image_path: str | bytes | Any,
        model: str | None = None,
        timeout_seconds: int | None = None,
    ) -> str:
        provider = self.settings.ocr_vision_provider.lower()
        if provider != "ollama":
            raise RuntimeError(f"Unsupported OCR_VISION_PROVIDER={self.settings.ocr_vision_provider}")
        return await self._ollama_image_text(system, user, image_path, model=model, timeout_seconds=timeout_seconds)

    async def json_with_telemetry(
        self,
        system: str,
        user: str,
        timeout_seconds: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        provider = self.settings.llm_provider.lower()
        if provider == "ollama":
            return await self._ollama(system, user, timeout_seconds)
        if provider == "openai":
            return await self._openai(system, user, timeout_seconds)
        raise RuntimeError(f"Unsupported LLM_PROVIDER={self.settings.llm_provider}")

    async def _ollama(self, system: str, user: str, timeout_seconds: int | None) -> tuple[dict[str, Any], dict[str, Any]]:
        logger.info(
            "ollama_model_called kind=text_json model=%s url=%s timeout_seconds=%s",
            self.settings.ollama_model,
            f"{self.settings.ollama_host.rstrip('/')}/api/generate",
            timeout_seconds or self.settings.llm_timeout_seconds,
        )
        payload = {
            "model": self.settings.ollama_model,
            "system": system,
            "prompt": user,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0},
        }
        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=timeout_seconds or self.settings.llm_timeout_seconds) as client:
            response = await client.post(f"{self.settings.ollama_host.rstrip('/')}/api/generate", json=payload)
            response.raise_for_status()
        body = response.json()
        parsed = self._loads(body.get("response", "{}"))
        telemetry = {
            "provider": "ollama",
            "model": self.settings.ollama_model,
            "latency_ms": max(0, int((time.perf_counter() - started) * 1000)),
            "prompt_tokens": body.get("prompt_eval_count"),
            "completion_tokens": body.get("eval_count"),
            "response_length": len(body.get("response", "") or ""),
            "retries": 0,
        }
        return parsed, telemetry

    async def _openai(self, system: str, user: str, timeout_seconds: int | None) -> tuple[dict[str, Any], dict[str, Any]]:
        if not self.settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        payload = {
            "model": self.settings.openai_model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {self.settings.openai_api_key}"}
        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=timeout_seconds or self.settings.llm_timeout_seconds) as client:
            response = await client.post("https://api.openai.com/v1/chat/completions", json=payload, headers=headers)
            response.raise_for_status()
        body = response.json()
        content = body["choices"][0]["message"]["content"]
        parsed = self._loads(content)
        usage = body.get("usage") or {}
        telemetry = {
            "provider": "openai",
            "model": self.settings.openai_model,
            "latency_ms": max(0, int((time.perf_counter() - started) * 1000)),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "response_length": len(content or ""),
            "retries": 0,
        }
        return parsed, telemetry

    async def _ollama_image(
        self,
        system: str,
        user: str,
        image_path: str | bytes | Any,
        model: str | None,
        timeout_seconds: int | None,
    ) -> dict[str, Any]:
        parsed, _debug = await self._ollama_image_debug(system, user, image_path, model=model, timeout_seconds=timeout_seconds)
        return parsed

    async def _ollama_image_debug(
        self,
        system: str,
        user: str,
        image_path: str | bytes | Any,
        model: str | None,
        timeout_seconds: int | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        resolved_model = model or self.settings.ocr_vision_model
        logger.info(
            "ollama_model_called kind=vision_json model=%s url=%s timeout_seconds=%s",
            resolved_model,
            f"{self.settings.ollama_host.rstrip('/')}/api/chat",
            timeout_seconds or self.settings.ocr_vision_timeout_seconds,
        )
        image_bytes, image_source = self._read_image_bytes(image_path)
        encoded_image = self._encode_image_base64(image_bytes, image_source)
        payload = {
            "model": resolved_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user, "images": [encoded_image]},
            ],
            "stream": False,
            "options": {
                "temperature": 0,
                "num_ctx": self.settings.ocr_vision_num_ctx,
                "num_predict": self.settings.ocr_vision_num_predict,
            },
        }
        if "qwen3" in resolved_model.lower():
            payload["think"] = False
            payload["format"] = "json"
            payload["options"]["think"] = False
        self._validate_image_payload(payload)
        logger.info(
            "ollama_image_request model=%s url=%s image_source=%s image_bytes=%s image_b64_len=%s has_images=%s image_count=%s timeout_seconds=%s payload=%s",
            resolved_model,
            f"{self.settings.ollama_host.rstrip('/')}/api/chat",
            image_source,
            len(image_bytes),
            len(encoded_image),
            bool(payload["messages"][-1].get("images")),
            len(payload["messages"][-1].get("images", [])),
            timeout_seconds or self.settings.ocr_vision_timeout_seconds,
            json.dumps(self._ollama_payload_summary(payload), ensure_ascii=False),
        )
        self._log_ollama_process_state("before_image_request")
        request_timeout = self._vision_timeout(timeout_seconds)
        try:
            async with httpx.AsyncClient(timeout=request_timeout) as client:
                response = await client.post(f"{self.settings.ollama_host.rstrip('/')}/api/chat", json=payload)
        except httpx.ReadTimeout as exc:
            self._log_ollama_process_state("image_request_read_timeout")
            raise RuntimeError(
                f"Ollama vision request timed out while waiting for model {resolved_model}. "
                f"Read timeout: {request_timeout.read}s. Increase OCR_VISION_TIMEOUT_SECONDS or reduce prompt/output size."
            ) from exc
        self._log_ollama_process_state("after_image_request")
        logger.info("ollama_image_http_status model=%s status=%s", resolved_model, response.status_code)
        raw_response_text = response.text
        if response.status_code >= 400:
            raise RuntimeError(
                f"Ollama vision request failed for model {resolved_model} with HTTP {response.status_code}. "
                f"Response: {raw_response_text}"
            )
        body = response.json()
        logger.info("ollama_image_raw_response model=%s body=%s", resolved_model, json.dumps(body, ensure_ascii=False))
        content = self._resolve_ollama_chat_text(body, resolved_model, want_json=True)
        logger.info("ollama_image_response model=%s content_len=%s", resolved_model, len(content))
        parsed = self._loads(content)
        debug = {
            "raw_response": body,
            "message_content": self._ollama_chat_content(body),
            "message_thinking": self._ollama_chat_thinking(body),
            "resolved_text": content,
            "done_reason": body.get("done_reason"),
            "eval_count": body.get("eval_count"),
            "total_duration": body.get("total_duration"),
            "response_length": len(content),
            "image_source": image_source,
            "model": resolved_model,
        }
        return parsed, debug

    async def _ollama_image_text(
        self,
        system: str,
        user: str,
        image_path: str | bytes | Any,
        model: str | None,
        timeout_seconds: int | None,
    ) -> str:
        resolved_model = model or self.settings.ocr_vision_model
        logger.info(
            "ollama_model_called kind=vision_text model=%s url=%s timeout_seconds=%s",
            resolved_model,
            f"{self.settings.ollama_host.rstrip('/')}/api/chat",
            timeout_seconds or self.settings.ocr_vision_timeout_seconds,
        )
        image_bytes, image_source = self._read_image_bytes(image_path)
        encoded_image = self._encode_image_base64(image_bytes, image_source)
        payload = {
            "model": resolved_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user, "images": [encoded_image]},
            ],
            "stream": False,
            "options": {
                "temperature": 0,
                "num_ctx": self.settings.ocr_vision_num_ctx,
                "num_predict": self.settings.ocr_vision_num_predict,
            },
        }
        if "qwen3" in resolved_model.lower():
            payload["think"] = False
            payload["options"]["think"] = False
        self._validate_image_payload(payload)
        logger.info(
            "ollama_image_text_request model=%s url=%s image_source=%s image_bytes=%s image_b64_len=%s has_images=%s image_count=%s timeout_seconds=%s payload=%s",
            resolved_model,
            f"{self.settings.ollama_host.rstrip('/')}/api/chat",
            image_source,
            len(image_bytes),
            len(encoded_image),
            bool(payload["messages"][-1].get("images")),
            len(payload["messages"][-1].get("images", [])),
            timeout_seconds or self.settings.ocr_vision_timeout_seconds,
            json.dumps(self._ollama_payload_summary(payload), ensure_ascii=False),
        )
        self._log_ollama_process_state("before_image_text_request")
        request_timeout = self._vision_timeout(timeout_seconds)
        try:
            async with httpx.AsyncClient(timeout=request_timeout) as client:
                response = await client.post(f"{self.settings.ollama_host.rstrip('/')}/api/chat", json=payload)
        except httpx.ReadTimeout as exc:
            self._log_ollama_process_state("image_text_request_read_timeout")
            raise RuntimeError(
                f"Ollama vision text request timed out while waiting for model {resolved_model}. "
                f"Read timeout: {request_timeout.read}s. Increase OCR_VISION_TIMEOUT_SECONDS or reduce prompt/output size."
            ) from exc
        self._log_ollama_process_state("after_image_text_request")
        logger.info("ollama_image_text_http_status model=%s status=%s", resolved_model, response.status_code)
        raw_response_text = response.text
        if response.status_code >= 400:
            raise RuntimeError(
                f"Ollama vision text request failed for model {resolved_model} with HTTP {response.status_code}. "
                f"Response: {raw_response_text}"
            )
        body = response.json()
        logger.info("ollama_image_text_raw_response model=%s body=%s", resolved_model, json.dumps(body, ensure_ascii=False))
        content = self._resolve_ollama_chat_text(body, resolved_model, want_json=False).strip()
        logger.info("ollama_image_text_response model=%s content_len=%s", resolved_model, len(content))
        return content

    def _loads(self, value: str) -> dict[str, Any]:
        candidate = self._extract_json_object(value)
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            preview = value.strip().replace("\n", " ")[:300]
            raise RuntimeError(f"LLM did not return valid JSON. Response preview: {preview}") from exc
        if not isinstance(parsed, dict):
            raise RuntimeError("LLM JSON response must be an object.")
        return parsed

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

    def _read_image_bytes(self, image_path: str | bytes | Any) -> bytes:
        if isinstance(image_path, bytes):
            if not image_path:
                raise RuntimeError("Image bytes input is empty before calling Ollama.")
            logger.info("ollama_image_read source=bytes byte_length=%s", len(image_path))
            return image_path, "bytes"
        path = Path(str(image_path))
        logger.info(
            "ollama_image_source path=%s exists=%s size=%s",
            str(path),
            path.exists(),
            path.stat().st_size if path.exists() else 0,
        )
        if not path.exists():
            raise RuntimeError(f"Image file missing before Ollama request: {path}")
        try:
            image_bytes = path.read_bytes()
        except Exception as exc:
            raise RuntimeError(f"Image could not be opened for Ollama request: {path}") from exc
        if not image_bytes:
            raise RuntimeError(f"Image file is empty before Ollama request: {path}")
        logger.info("ollama_image_read source=%s byte_length=%s", str(path), len(image_bytes))
        return image_bytes, str(path)

    def _ollama_chat_content(self, body: dict[str, Any]) -> str:
        message = body.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                text_parts: list[str] = []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                        text_parts.append(item["text"])
                    elif isinstance(item, str):
                        text_parts.append(item)
                if text_parts:
                    return "\n".join(text_parts)
        if isinstance(body.get("response"), str):
            return str(body["response"])
        return ""

    def _ollama_chat_thinking(self, body: dict[str, Any]) -> str:
        message = body.get("message")
        if isinstance(message, dict) and isinstance(message.get("thinking"), str):
            return message["thinking"]
        return ""

    def _resolve_ollama_chat_text(self, body: dict[str, Any], resolved_model: str, want_json: bool) -> str:
        content = self._ollama_chat_content(body)
        if content.strip():
            return content
        thinking = self._ollama_chat_thinking(body)
        if thinking.strip():
            logger.warning(
                "qwen_returned_thinking_only model=%s done_reason=%s eval_count=%s allow_fallback=%s",
                resolved_model,
                body.get("done_reason"),
                body.get("eval_count"),
                self.settings.ocr_debug_allow_thinking_fallback,
            )
            if self.settings.ocr_debug_allow_thinking_fallback:
                return thinking
            raise RuntimeError("Qwen returned thinking text only; disable thinking or reduce prompt complexity.")
        response_value = body.get("response")
        if isinstance(response_value, str) and response_value.strip():
            return response_value
        suffix = " JSON" if want_json else ""
        raise RuntimeError(
            f"Ollama returned empty message content for model {resolved_model}.{suffix} "
            f"Raw response: {json.dumps(body, ensure_ascii=False)}"
        )

    def _validate_vision_model(self, resolved_model: str) -> None:
        if not resolved_model or not resolved_model.strip():
            raise RuntimeError("Vision model name is empty.")

    def _encode_image_base64(self, image_bytes: bytes, image_source: str) -> str:
        try:
            encoded = base64.b64encode(image_bytes).decode("ascii")
        except Exception as exc:
            raise RuntimeError(f"Base64 encoding failed for image source: {image_source}") from exc
        if not encoded:
            raise RuntimeError(f"Base64 encoding produced empty output for image source: {image_source}")
        logger.info("ollama_image_base64 source=%s base64_length=%s", image_source, len(encoded))
        return encoded

    def _validate_image_payload(self, payload: dict[str, Any]) -> None:
        try:
            images = payload["messages"][-1]["images"]
        except Exception as exc:
            raise RuntimeError("Request missing images field before calling Ollama.") from exc
        if not isinstance(images, list) or len(images) == 0:
            raise RuntimeError("Request missing images field before calling Ollama.")

    def _ollama_payload_summary(self, payload: dict[str, Any]) -> dict[str, Any]:
        summary = dict(payload)
        messages = []
        for message in payload.get("messages", []):
            if not isinstance(message, dict):
                messages.append(message)
                continue
            clean_message = dict(message)
            images = clean_message.pop("images", None)
            if isinstance(images, list):
                clean_message["images_present"] = True
                clean_message["image_count"] = len(images)
                clean_message["image_lengths"] = [len(str(item)) for item in images]
            else:
                clean_message["images_present"] = False
                clean_message["image_count"] = 0
            messages.append(clean_message)
        summary["messages"] = messages
        return summary

    def _vision_timeout(self, timeout_seconds: int | None) -> httpx.Timeout:
        total = float(timeout_seconds or self.settings.ocr_vision_timeout_seconds)
        return httpx.Timeout(connect=30.0, read=total, write=30.0, pool=30.0)

    def _log_ollama_process_state(self, stage: str) -> None:
        try:
            result = subprocess.run(
                ["ps", "-axo", "pid=,ppid=,etime=,%cpu=,%mem=,command="],
                capture_output=True,
                text=True,
                check=False,
            )
        except Exception as exc:
            logger.info("ollama_process_snapshot stage=%s error=%s", stage, exc)
            return
        if result.returncode != 0:
            logger.info("ollama_process_snapshot stage=%s ps_returncode=%s stderr=%s", stage, result.returncode, result.stderr.strip())
            return
        lines = [line.strip() for line in result.stdout.splitlines() if "ollama" in line.lower()]
        if not lines:
            logger.info("ollama_process_snapshot stage=%s found=false", stage)
            return
        logger.info(
            "ollama_process_snapshot stage=%s found=true process_count=%s processes=%s",
            stage,
            len(lines),
            json.dumps(lines[:10], ensure_ascii=False),
        )
