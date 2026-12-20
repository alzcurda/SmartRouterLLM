"""Native Ollama adapter using POST /api/chat for exact prefill/decode/load metrics."""

from __future__ import annotations

import json
import time
import uuid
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
from smart_router_llm.schemas.config import AuthConfig, ModelEntry
from smart_router_llm.schemas.openai import ChatCompletionRequest

_OLLAMA_THINKING_PREFIXES: tuple[str, ...] = ("qwen3", "mimo-v2.6", "gemma4")


def parse_ollama_keep_alive(value: int | str | None) -> int | str | None:
    """Normalize Ollama `keep_alive` values (e.g. '-1', '0', '5m', 300)."""
    if value is None:
        return None
    if isinstance(value, int):
        return value
    cleaned = value.strip()
    if not cleaned:
        return None
    digits = cleaned[1:] if cleaned.startswith("-") else cleaned
    if digits.isascii() and digits.isdigit():
        return int(cleaned)
    return cleaned


def ollama_model_matches(loaded_name: str, provider_model: str) -> bool:
    """Return True if an Ollama `/api/ps` model name matches the configured tag."""

    def _norm(name: str) -> str:
        cleaned = name.strip().lower()
        return cleaned if ":" in cleaned else f"{cleaned}:latest"

    return _norm(loaded_name) == _norm(provider_model)


def _is_ollama_thinking_model(provider_model: str) -> bool:
    """Return True for Ollama model families that emit hidden thinking chains by default."""
    return provider_model.strip().lower().startswith(_OLLAMA_THINKING_PREFIXES)


def _ns_to_ms(value: Any) -> int | None:
    if isinstance(value, (int, float)) and value >= 0:
        return int(round(value / 1_000_000.0))
    return None


def _extract_ollama_format(request: ChatCompletionRequest) -> str | dict[str, Any] | None:
    if request.response_format is None:
        return None
    if request.response_format.type == "json_object":
        return "json"
    if request.response_format.type == "json_schema" and request.response_format.json_schema:
        schema_obj = request.response_format.json_schema
        inner = schema_obj.get("schema")
        if isinstance(inner, dict):
            return inner
        return schema_obj
    return None


def _normalize_ollama_messages(request: ChatCompletionRequest) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for msg in request.messages:
        entry: dict[str, Any] = {"role": msg.role}
        if isinstance(msg.content, str):
            entry["content"] = msg.content
        elif isinstance(msg.content, list):
            texts: list[str] = []
            images: list[str] = []
            for block in msg.content:
                if block.get("type") == "text" and isinstance(block.get("text"), str):
                    texts.append(block["text"])
                elif block.get("type") == "image_url":
                    img = block.get("image_url")
                    url = img.get("url") if isinstance(img, dict) else None
                    if isinstance(url, str) and "," in url:
                        images.append(url.split(",", 1)[1])
            entry["content"] = "\n".join(texts)
            if images:
                entry["images"] = images
        else:
            entry["content"] = ""
        messages.append(entry)
    return messages


def _normalize_ollama_tool_calls(raw_calls: Any) -> list[dict[str, Any]] | None:
    if not isinstance(raw_calls, list) or not raw_calls:
        return None
    normalized: list[dict[str, Any]] = []
    for idx, call in enumerate(raw_calls):
        if not isinstance(call, dict):
            continue
        fn = call.get("function", {})
        if not isinstance(fn, dict):
            continue
        args = fn.get("arguments", {})
        args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        normalized.append(
            {
                "id": str(call.get("id") or f"call_{uuid.uuid4().hex[:12]}_{idx}"),
                "type": "function",
                "function": {
                    "name": str(fn.get("name", "")),
                    "arguments": args_str,
                },
            }
        )
    return normalized or None


class OllamaAdapter(ProviderAdapter):
    """Thin async adapter for Ollama native `/api/chat` endpoint."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        keep_alive: int | str | None = None,
    ) -> None:
        self._client = client
        self._keep_alive = parse_ollama_keep_alive(keep_alive)

    def _build_payload(
        self, model: ModelEntry, request: ChatCompletionRequest, stream: bool
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model.provider_model,
            "messages": _normalize_ollama_messages(request),
            "stream": stream,
        }
        options: dict[str, Any] = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature
        if request.top_p is not None:
            options["top_p"] = request.top_p
        if request.effective_max_tokens is not None:
            options["num_predict"] = request.effective_max_tokens
        if request.stop is not None:
            options["stop"] = [request.stop] if isinstance(request.stop, str) else request.stop
        if request.seed is not None:
            options["seed"] = request.seed
        if options:
            payload["options"] = options

        fmt = _extract_ollama_format(request)
        if fmt is not None:
            payload["format"] = fmt
        if request.tools:
            payload["tools"] = request.tools
        if _is_ollama_thinking_model(model.provider_model):
            # Avoid burning CPU tokens in hidden thinking chains or returning empty content
            # on structured JSON extraction and short router health probes.
            payload["think"] = False
        if self._keep_alive is not None:
            payload["keep_alive"] = self._keep_alive
        return payload

    async def list_loaded_models(
        self,
        endpoint: str,
        *,
        auth: AuthConfig | None = None,
        timeout_s: float = 10.0,
    ) -> list[str]:
        """Query Ollama `GET /api/ps` and return the names of models currently in memory."""
        url = f"{endpoint.rstrip('/')}/api/ps"
        headers = resolve_auth_headers(auth) if auth is not None else {}
        try:
            response = await self._client.get(
                url,
                headers=headers,
                timeout=httpx.Timeout(timeout_s, connect=10.0),
            )
        except httpx.TimeoutException as exc:
            detail = str(exc).strip()
            suffix = f": {detail}" if detail else ""
            raise ProviderTimeoutError(
                f"Timeout ({type(exc).__name__} tras {timeout_s:g}s) "
                f"consultando /api/ps en Ollama{suffix}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Error de red consultando /api/ps en Ollama: {exc}") from exc

        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Ollama /api/ps devolvió HTTP {response.status_code}: {response.text[:300]}",
                http_status=response.status_code,
            )

        data = response.json()
        raw_models = data.get("models") or []
        names: list[str] = []
        if isinstance(raw_models, list):
            for item in raw_models:
                if isinstance(item, dict):
                    name = item.get("name") or item.get("model")
                    if name:
                        names.append(str(name))
        return names

    async def warmup(
        self,
        model: ModelEntry,
        *,
        keep_alive: int | str | None = None,
    ) -> int | None:
        """Preload `model` into Ollama memory using an empty `/api/generate` call."""
        effective_keep_alive = (
            parse_ollama_keep_alive(keep_alive) if keep_alive is not None else self._keep_alive
        )
        url = f"{model.resolved_endpoint.rstrip('/')}/api/generate"
        headers = resolve_auth_headers(model.resolved_auth)
        payload: dict[str, Any] = {
            "model": model.provider_model,
            "prompt": "",
            "stream": False,
        }
        if effective_keep_alive is not None:
            payload["keep_alive"] = effective_keep_alive

        timeout_s = min(model.limits.timeout_s, 300.0)
        try:
            response = await self._client.post(
                url,
                json=payload,
                headers=headers,
                timeout=httpx.Timeout(timeout_s, connect=15.0),
            )
        except httpx.TimeoutException as exc:
            detail = str(exc).strip()
            suffix = f": {detail}" if detail else ""
            raise ProviderTimeoutError(
                f"Timeout ({type(exc).__name__} tras {timeout_s:g}s) "
                f"precargando Ollama ({model.id}){suffix}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Error de red precargando Ollama ({model.id}): {exc}") from exc

        if response.status_code == 429:
            raise ProviderRateLimitError(f"Ollama limitó la tasa (HTTP 429) para {model.id}")
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Ollama devolvió HTTP {response.status_code}: {response.text[:300]}",
                http_status=response.status_code,
            )

        data = response.json()
        return _ns_to_ms(data.get("load_duration"))

    async def complete(
        self,
        model: ModelEntry,
        request: ChatCompletionRequest,
    ) -> ProviderResult:
        url = f"{model.resolved_endpoint.rstrip('/')}/api/chat"
        headers = resolve_auth_headers(model.resolved_auth)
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
            detail = str(exc).strip()
            suffix = f": {detail}" if detail else ""
            raise ProviderTimeoutError(
                f"Timeout ({type(exc).__name__} tras {model.limits.timeout_s:g}s) "
                f"llamando a Ollama ({model.id}){suffix}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Error de red llamando a Ollama ({model.id}): {exc}") from exc

        elapsed_ms = int(round((time.perf_counter() - started) * 1000.0))
        if response.status_code == 429:
            raise ProviderRateLimitError(f"Ollama limitó la tasa (HTTP 429) para {model.id}")
        if response.status_code >= 400:
            raise ProviderHTTPError(
                f"Ollama devolvió HTTP {response.status_code}: {response.text[:300]}",
                http_status=response.status_code,
            )

        data = response.json()
        message = data.get("message") or {}
        content = message.get("content")
        tool_calls = _normalize_ollama_tool_calls(message.get("tool_calls"))
        finish_reason = "tool_calls" if tool_calls else str(data.get("done_reason") or "stop")

        return ProviderResult(
            content=content if isinstance(content, str) else None,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            input_tokens=int(data.get("prompt_eval_count") or 0),
            output_tokens=int(data.get("eval_count") or 0),
            load_ms=_ns_to_ms(data.get("load_duration")),
            prefill_ms=_ns_to_ms(data.get("prompt_eval_duration")),
            decode_ms=_ns_to_ms(data.get("eval_duration")),
            total_ms=_ns_to_ms(data.get("total_duration")) or elapsed_ms,
        )

    async def stream(
        self,
        model: ModelEntry,
        request: ChatCompletionRequest,
        completion_id: str,
    ) -> AsyncIterator[str]:
        url = f"{model.resolved_endpoint.rstrip('/')}/api/chat"
        headers = resolve_auth_headers(model.resolved_auth)
        payload = self._build_payload(model, request, stream=True)
        created = int(time.time())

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
                        f"Ollama limitó la tasa (HTTP 429) para {model.id}"
                    )
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", errors="replace")
                    raise ProviderHTTPError(
                        f"Ollama devolvió HTTP {response.status_code}: {body[:300]}",
                        http_status=response.status_code,
                    )

                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    msg = chunk.get("message") or {}
                    delta: dict[str, Any] = {}
                    if msg.get("content"):
                        delta["content"] = msg["content"]
                    if msg.get("tool_calls"):
                        delta["tool_calls"] = _normalize_ollama_tool_calls(msg["tool_calls"])
                    is_done = bool(chunk.get("done"))
                    sse_payload = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model.id,
                        "choices": [
                            {
                                "index": 0,
                                "delta": delta,
                                "finish_reason": (
                                    str(chunk.get("done_reason") or "stop") if is_done else None
                                ),
                            }
                        ],
                    }
                    yield f"data: {json.dumps(sse_payload, ensure_ascii=False)}\n\n"
                    if is_done:
                        break
            yield "data: [DONE]\n\n"
        except httpx.TimeoutException as exc:
            detail = str(exc).strip()
            suffix = f": {detail}" if detail else ""
            raise ProviderTimeoutError(
                f"Timeout ({type(exc).__name__} tras {model.limits.timeout_s:g}s) "
                f"en stream de Ollama ({model.id}){suffix}"
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(f"Error de red en stream de Ollama ({model.id}): {exc}") from exc
