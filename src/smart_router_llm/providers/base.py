"""Base ProviderAdapter interface, normalized results, and provider error hierarchy."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from smart_router_llm.config.secrets import SecretEncryptionError, decrypt_secret
from smart_router_llm.schemas.config import AuthConfig, ModelEntry
from smart_router_llm.schemas.openai import ChatCompletionRequest


class ProviderError(Exception):
    """Base error raised by a provider adapter."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "provider_error",
        http_status: int | None = None,
        retryable: bool = True,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.http_status = http_status
        self.retryable = retryable


class ProviderConfigError(ProviderError):
    """Missing credential or invalid adapter configuration."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="provider_error", http_status=None, retryable=True)


class ProviderTimeoutError(ProviderError):
    """Request to upstream provider timed out."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="timeout", http_status=504, retryable=True)


class ProviderRateLimitError(ProviderError):
    """Upstream provider rejected request due to rate limit or quota exhaustion."""

    def __init__(self, message: str, http_status: int = 429) -> None:
        super().__init__(
            message, error_code="rate_limited", http_status=http_status, retryable=True
        )


class ProviderHTTPError(ProviderError):
    """Upstream provider returned a non-2xx HTTP status."""

    def __init__(self, message: str, http_status: int) -> None:
        # 404 means this specific model ID is gone/retired -> fall back to another candidate
        retryable = http_status >= 500 or http_status in {404, 408, 429}
        super().__init__(
            message,
            error_code="provider_error",
            http_status=http_status,
            retryable=retryable,
        )


@dataclass(slots=True)
class ProviderResult:
    """Normalized non-streaming response returned by a provider adapter."""

    content: str | None
    tool_calls: list[dict[str, Any]] | None
    finish_reason: str | None
    input_tokens: int
    output_tokens: int
    total_ms: int
    load_ms: int | None = None
    prefill_ms: int | None = None
    decode_ms: int | None = None
    ttft_ms: int | None = None
    provider_request_id: str | None = None


def resolve_auth_headers(auth: AuthConfig) -> dict[str, str]:
    """Build authorization headers from env vars or Fernet-encrypted SQLite secrets."""
    if auth.type == "none":
        return {}

    if auth.type in {"bearer_encrypted", "anthropic_key_encrypted", "header_encrypted"}:
        if not auth.secret_enc:
            raise ProviderConfigError("Falta la credencial cifrada del proveedor en SQLite.")
        try:
            secret = decrypt_secret(auth.secret_enc)
        except SecretEncryptionError as exc:
            raise ProviderConfigError(str(exc)) from exc
        if auth.type == "bearer_encrypted":
            return {"Authorization": f"Bearer {secret}"}
        if auth.type == "anthropic_key_encrypted":
            return {"x-api-key": secret}
        assert auth.header_name is not None
        return {auth.header_name: secret}

    assert auth.env_var is not None
    secret = os.environ.get(auth.env_var, "").strip()
    if not secret:
        raise ProviderConfigError(
            f"Falta la variable de entorno de credencial '{auth.env_var}' para el proveedor."
        )
    if auth.type == "bearer_env":
        return {"Authorization": f"Bearer {secret}"}
    if auth.type == "anthropic_key_env":
        return {"x-api-key": secret}
    if auth.type == "header_env":
        assert auth.header_name is not None
        return {auth.header_name: secret}
    raise ProviderConfigError(f"Tipo de autenticación no soportado: {auth.type}")


class ProviderAdapter(ABC):
    """Abstract interface implemented by every LLM provider adapter."""

    @abstractmethod
    async def complete(
        self,
        model: ModelEntry,
        request: ChatCompletionRequest,
    ) -> ProviderResult:
        """Execute a non-streaming chat completion against `model`."""

    @abstractmethod
    def stream(
        self,
        model: ModelEntry,
        request: ChatCompletionRequest,
        completion_id: str,
    ) -> AsyncIterator[str]:
        """Stream OpenAI-compatible SSE chunks (`data: ...\\n\\n`) from `model`."""

    async def complete_with_stream_timing(
        self,
        model: ModelEntry,
        request: ChatCompletionRequest,
        *,
        timeout_override_s: float | None = None,
        reasoning_effort: str | None = None,
    ) -> ProviderResult:
        """Execute a completion measuring TTFT and decode speed via streaming when supported."""
        del timeout_override_s, reasoning_effort
        return await self.complete(model, request)
