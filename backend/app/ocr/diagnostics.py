from __future__ import annotations

from contextvars import ContextVar, Token
from typing import Any


_correlation_id: ContextVar[str | None] = ContextVar("ocr_correlation_id", default=None)
_request_type: ContextVar[str | None] = ContextVar("ocr_request_type", default=None)


def set_request_context(correlation_id: str, request_type: str) -> tuple[Token[str | None], Token[str | None]]:
    return _correlation_id.set(correlation_id), _request_type.set(request_type)


def reset_request_context(tokens: tuple[Token[str | None], Token[str | None]]) -> None:
    correlation_token, request_type_token = tokens
    _correlation_id.reset(correlation_token)
    _request_type.reset(request_type_token)


def get_correlation_id() -> str | None:
    return _correlation_id.get()


def get_request_type() -> str | None:
    return _request_type.get()


def log_context() -> dict[str, Any]:
    return {
        "correlation_id": get_correlation_id(),
        "request_type": get_request_type(),
    }
