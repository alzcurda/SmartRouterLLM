"""OpenAI-compatible provider adapter (covers Google Gemini OpenAI endpoint, OpenAI, etc.)."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from smart_router_llm.providers.base import (
    ProviderAdapter,
    ProviderError,
    ProviderHTTPError,
    ProviderRateLimitError,
    ProviderResult,
    ProviderTimeoutError,
    resolve_auth_headers,
)
from smart_router_llm.schemas.config import ModelEntry
from smart_router_llm.schemas.openai import ChatCompletionRequest


class OpenAICompatibleAdapter(ProviderAdapter):
    """Thin async adapter for OpenAI `/chat/completions`-compatible endpoints (incl. Gemini API)."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    def _build_payload(
        self, model: ModelEntry, request: ChatCompletionRequest, stream: bool
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model.provider_model,
            "messages": [m.model_dump(exclude_none=True) for m in request.messages],
            "stream": stream,
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if request.effective_max_tokens is not None:
            payload["max_tokens"] = request.effective_max_tokens
        if request.stop is not None:
            payload["stop"] = request.stop
        if request.response_format is not None:
            payload["response_format"] = request.response_format.model_dump(exclude_none=True)
        if request.tools is not None:
            payload["tools"] = request.tools
        if request.tool_choice is not None:
            payload["tool_choice"] = request.tool_choice
        if request.seed is not None:
            payload["seed"] = request.seed
        return payload

    async def complete(
        self,
        model: ModelEntry,
        request: ChatCompletionRequest,
    ) -> ProviderResult:
        url = f"{model.resolved_endpoint.rstrip('/')}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            **resolve_auth_headers(model.resolved_auth),
        }
        payload = self._build_payload(model, request, stream=False)

        started = time.perf_counter()
        try:
            response = await self._client.post(
                url,
                json=payload,
                headers=headers,
                timeout=httpx.Timeout(model.limits.timeout_s, connect=15.0),
            )
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(f"Timeout llamando a proveedor '{model.id}': {exc}") from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Error de red llamando a proveedor '{model.id}': {exc}") from exc

        elapsed_ms = int(round((time.perf_counter() - started) * 1000.0))
        if response.status_code == 429:
            raise ProviderRateLimitError(
                f"Proveedor '{model.id}' devolvió límite de tasa/cuota (HTTP 429): "
                f"{response.text[:300]}"
            )
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Proveedor '{model.id}' devolvió HTTP {response.status_code}: "
                f"{response.text[:300]}",
                http_status=response.status_code,
            )

        data = response.json()
        choices = data.get("choices") or []
        first_choice = choices[0] if choices else {}
        message = first_choice.get("message") or {}
        usage = data.get("usage") or {}

        content = message.get("content")
        tool_calls = message.get("tool_calls")
        finish_reason = first_choice.get("finish_reason") or "stop"

        return ProviderResult(
            content=content if isinstance(content, str) else None,
            tool_calls=tool_calls if isinstance(tool_calls, list) else None,
            finish_reason=str(finish_reason),
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            total_ms=elapsed_ms,
            provider_request_id=str(data.get("id")) if data.get("id") else None,
        )

    async def stream(
        self,
        model: ModelEntry,
        request: ChatCompletionRequest,
        completion_id: str,
    ) -> AsyncIterator[str]:
        del completion_id  # Upstream SSE stream already carries chunk IDs
        url = f"{model.resolved_endpoint.rstrip('/')}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            **resolve_auth_headers(model.resolved_auth),
        }
        payload = self._build_payload(model, request, stream=True)

        try:
            async with self._client.stream(
                "POST",
                url,
                json=payload,
                headers=headers,
                timeout=httpx.Timeout(model.limits.timeout_s, connect=15.0),
            ) as response:
                if response.status_code == 429:
                    raise ProviderRateLimitError(
                        f"Proveedor '{model.id}' devolvió HTTP 429 en streaming."
                    )
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", errors="replace")
                    raise ProviderHTTPError(
                        f"Proveedor '{model.id}' devolvió HTTP {response.status_code}: "
                        f"{body[:300]}",
                        http_status=response.status_code,
                    )

                async for line in response.aiter_lines():
                    if not line:
                        continue
                    if line.startswith("data:"):
                        yield f"{line}\n\n"
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(
                f"Timeout en stream de proveedor '{model.id}': {exc}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Error de red en stream de proveedor '{model.id}': {exc}") from exc

    async def complete_with_stream_timing(
        self,
        model: ModelEntry,
        request: ChatCompletionRequest,
    ) -> ProviderResult:
        """Stream a probe request via SSE to measure real TTFT and decode tok/s on cloud APIs."""
        url = f"{model.resolved_endpoint.rstrip('/')}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            **resolve_auth_headers(model.resolved_auth),
        }

        for include_usage in (True, False):
            payload = self._build_payload(model, request, stream=True)
            if include_usage:
                payload["stream_options"] = {"include_usage": True}

            started = time.perf_counter()
            first_token_at: float | None = None
            chunks: list[str] = []
            finish_reason = "stop"
            input_tokens = 0
            output_tokens = 0
            provider_request_id: str | None = None

            try:
                async with self._client.stream(
                    "POST",
                    url,
                    json=payload,
                    headers=headers,
                    timeout=httpx.Timeout(model.limits.timeout_s, connect=15.0),
                ) as response:
                    if response.status_code == 400 and include_usage:
                        # Some OpenAI-compatible servers reject `stream_options`; retry without it
                        await response.aread()
                        continue
                    if response.status_code == 429:
                        raise ProviderRateLimitError(
                            f"Proveedor '{model.id}' devolvió límite de tasa/cuota (HTTP 429)."
                        )
                    if response.status_code >= 400:
                        body = (await response.aread()).decode("utf-8", errors="replace")
                        raise ProviderHTTPError(
                            f"Proveedor '{model.id}' devolvió HTTP {response.status_code}: "
                            f"{body[:300]}",
                            http_status=response.status_code,
                        )

                    async for raw_line in response.aiter_lines():
                        line = raw_line.strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            event = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(event, dict):
                            continue
                        if event.get("id") and provider_request_id is None:
                            provider_request_id = str(event["id"])

                        usage = event.get("usage")
                        if isinstance(usage, dict):
                            if usage.get("prompt_tokens") is not None:
                                input_tokens = int(usage["prompt_tokens"])
                            if usage.get("completion_tokens") is not None:
                                output_tokens = int(usage["completion_tokens"])

                        choices = event.get("choices") or []
                        if choices and isinstance(choices[0], dict):
                            choice0 = choices[0]
                            delta = choice0.get("delta") or {}
                            if isinstance(delta, dict):
                                piece = delta.get("content")
                                if isinstance(piece, str) and piece:
                                    if first_token_at is None:
                                        first_token_at = time.perf_counter()
                                    chunks.append(piece)
                            if choice0.get("finish_reason"):
                                finish_reason = str(choice0["finish_reason"])
            except httpx.TimeoutException as exc:
                raise ProviderTimeoutError(
                    f"Timeout llamando a proveedor '{model.id}': {exc}"
                ) from exc
            except httpx.HTTPError as exc:
                raise ProviderError(
                    f"Error de red llamando a proveedor '{model.id}': {exc}"
                ) from exc

            ended = time.perf_counter()
            full_text = "".join(chunks)
            if not full_text:
                # Endpoint did not emit SSE text chunks; fall back cleanly to non-streaming complete
                return await self.complete(model, request)

            total_ms = max(1, int(round((ended - started) * 1000.0)))
            ttft_ms = (
                max(1, int(round((first_token_at - started) * 1000.0)))
                if first_token_at is not None
                else None
            )
            decode_ms = (
                max(1, int(round((ended - first_token_at) * 1000.0)))
                if first_token_at is not None
                else None
            )

            # Fallback token estimation if upstream omitted `usage` in streaming SSE
            if output_tokens <= 0 and full_text:
                output_tokens = max(1, int(round(len(full_text) / 3.8)))
            if input_tokens <= 0:
                prompt_chars = sum(
                    len(m.content) if isinstance(m.content, str) else 0 for m in request.messages
                )
                input_tokens = max(1, int(round(prompt_chars / 3.8)))

            return ProviderResult(
                content=full_text,
                tool_calls=None,
                finish_reason=finish_reason,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_ms=total_ms,
                decode_ms=decode_ms,
                ttft_ms=ttft_ms,
                provider_request_id=provider_request_id,
            )

        return await self.complete(model, request)
