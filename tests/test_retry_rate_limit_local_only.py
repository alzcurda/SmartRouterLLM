"""Tests for same-model backoff, local requests/min limiter, and the `x-local-only` header."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from smart_router_llm.dispatcher.rate_limit import ModelRateLimiter, backoff_delay_s
from smart_router_llm.main import create_app
from smart_router_llm.providers.base import ProviderRateLimitError
from smart_router_llm.schemas.config import EscalationConfig, RuntimeSettings
from tests.conftest import make_test_policies, make_test_registry

GEMINI_URL = "https://gemini.example.test/v1beta/openai/chat/completions"
OLLAMA_URL = "http://ollama.local:11434/api/chat"


def _gemini_ok(content: str = "Respuesta cloud") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "gem-ok",
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
    )


def _ollama_ok(content: str = "Respuesta local") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "message": {"role": "assistant", "content": content},
            "done": True,
            "prompt_eval_count": 10,
            "eval_count": 5,
        },
    )


def _sequence(*responses: httpx.Response) -> Callable[[httpx.Request], httpx.Response]:
    """Return a respx side effect yielding responses in order (last one repeats)."""
    queue = list(responses)

    def _handler(_request: httpx.Request) -> httpx.Response:
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return _handler


@asynccontextmanager
async def _custom_client(
    tmp_path: Path,
    *,
    gemini_rpm: int | None = None,
    escalation: EscalationConfig | None = None,
) -> AsyncIterator[tuple[httpx.AsyncClient, Any]]:
    registry = make_test_registry()
    gemini = registry.get_model("gemini-fast")
    assert gemini is not None
    gemini.limits.requests_per_minute = gemini_rpm
    policies = make_test_policies()
    if escalation is not None:
        policies.escalation = escalation
    provider_http = httpx.AsyncClient()
    app = create_app(
        settings=RuntimeSettings(db_path=str(tmp_path / "rl.db")),
        registry=registry,
        policies=policies,
        http_client=provider_http,
    )
    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
                yield c, app
    finally:
        await provider_http.aclose()


_HELLO = {"model": "auto-fast", "messages": [{"role": "user", "content": "Hola"}]}


# --- Same-model backoff -------------------------------------------------------------


@pytest.mark.asyncio
@respx.mock
async def test_transient_503_is_retried_on_same_model_without_escalating(
    router_client: tuple[httpx.AsyncClient, object],
    auth_headers: dict[str, str],
) -> None:
    client, _app = router_client
    gemini = respx.post(GEMINI_URL).mock(
        side_effect=_sequence(httpx.Response(503, text="UNAVAILABLE"), _gemini_ok())
    )
    ollama = respx.post(OLLAMA_URL).mock(return_value=_ollama_ok())

    resp = await client.post("/v1/chat/completions", headers=auth_headers, json=_HELLO)

    assert resp.status_code == 200
    assert gemini.call_count == 2
    assert ollama.call_count == 0
    assert resp.headers["X-SmartRouter-Model"] == "gemini-fast"
    assert resp.headers["X-SmartRouter-Escalations"] == "0"


@pytest.mark.asyncio
@respx.mock
async def test_persistent_429_exhausts_retries_then_falls_back(
    router_client: tuple[httpx.AsyncClient, object],
    auth_headers: dict[str, str],
) -> None:
    client, app = router_client
    gemini = respx.post(GEMINI_URL).mock(return_value=httpx.Response(429, text="quota"))
    respx.post(OLLAMA_URL).mock(return_value=_ollama_ok("Fallback local"))

    resp = await client.post("/v1/chat/completions", headers=auth_headers, json=_HELLO)

    assert resp.status_code == 200
    # 1 initial call + 2 same-model retries (default), then fallback
    assert gemini.call_count == 3
    assert resp.json()["choices"][0]["message"]["content"] == "Fallback local"
    assert resp.headers["X-SmartRouter-Escalations"] == "1"
    attempts = await app.state.store.get_attempts(resp.headers["X-SmartRouter-Decision-Id"])
    assert [a["status"] for a in attempts] == ["rate_limited", "succeeded"]


@pytest.mark.asyncio
@respx.mock
async def test_non_listed_status_is_not_retried_on_same_model(
    router_client: tuple[httpx.AsyncClient, object],
    auth_headers: dict[str, str],
) -> None:
    client, _app = router_client
    gemini = respx.post(GEMINI_URL).mock(return_value=httpx.Response(500, text="boom"))
    respx.post(OLLAMA_URL).mock(return_value=_ollama_ok())

    resp = await client.post("/v1/chat/completions", headers=auth_headers, json=_HELLO)

    assert resp.status_code == 200
    assert gemini.call_count == 1
    assert resp.headers["X-SmartRouter-Escalations"] == "1"


def test_backoff_delay_is_exponential_and_capped() -> None:
    cfg = EscalationConfig(backoff_base_s=1.0, backoff_max_s=4.0)
    for idx, ceiling in [(0, 1.0), (1, 2.0), (2, 4.0), (5, 4.0)]:
        delay = backoff_delay_s(cfg, idx)
        assert ceiling / 2.0 <= delay <= ceiling
    assert backoff_delay_s(EscalationConfig(backoff_base_s=0.0), 3) == 0.0


# --- Local requests/min limiter -----------------------------------------------------


@pytest.mark.asyncio
async def test_rate_limiter_raises_when_wait_exceeds_budget() -> None:
    now = {"t": 1000.0}
    limiter = ModelRateLimiter(clock=lambda: now["t"])
    model = make_test_registry().get_model("gemini-fast")
    assert model is not None
    model.limits.requests_per_minute = 2

    assert await limiter.acquire(model, max_wait_s=0.0) == 0.0
    assert await limiter.acquire(model, max_wait_s=0.0) == 0.0
    with pytest.raises(ProviderRateLimitError):
        await limiter.acquire(model, max_wait_s=5.0)
    assert limiter.usage("gemini-fast") == 2

    now["t"] += 60.0  # window slides
    assert await limiter.acquire(model, max_wait_s=0.0) == 0.0
    assert limiter.usage("gemini-fast") == 1


@pytest.mark.asyncio
async def test_rate_limiter_is_noop_without_rpm() -> None:
    limiter = ModelRateLimiter()
    model = make_test_registry().get_model("ollama-4b")
    assert model is not None
    for _ in range(50):
        assert await limiter.acquire(model, max_wait_s=0.0) == 0.0


@pytest.mark.asyncio
@respx.mock
async def test_rpm_limit_falls_back_without_calling_gemini(
    tmp_path: Path, auth_headers: dict[str, str]
) -> None:
    gemini = respx.post(GEMINI_URL).mock(return_value=_gemini_ok())
    ollama = respx.post(OLLAMA_URL).mock(return_value=_ollama_ok())
    esc = EscalationConfig(backoff_base_s=0.0, rate_limit_max_wait_s=0.0)

    async with _custom_client(tmp_path, gemini_rpm=1, escalation=esc) as (client, app):
        first = await client.post("/v1/chat/completions", headers=auth_headers, json=_HELLO)
        second = await client.post("/v1/chat/completions", headers=auth_headers, json=_HELLO)

        assert first.headers["X-SmartRouter-Model"] == "gemini-fast"
        assert second.status_code == 200
        assert second.headers["X-SmartRouter-Provider"] == "ollama"
        assert second.headers["X-SmartRouter-Escalations"] == "1"
        assert gemini.call_count == 1
        assert ollama.call_count == 1
        attempts = await app.state.store.get_attempts(second.headers["X-SmartRouter-Decision-Id"])
        assert attempts[0]["status"] == "rate_limited"


@pytest.mark.asyncio
@respx.mock
async def test_rpm_limit_passthrough_returns_429(
    tmp_path: Path, auth_headers: dict[str, str]
) -> None:
    respx.post(GEMINI_URL).mock(return_value=_gemini_ok())
    esc = EscalationConfig(backoff_base_s=0.0, rate_limit_max_wait_s=0.0)
    body = {"model": "gemini-fast", "messages": [{"role": "user", "content": "Hola"}]}

    async with _custom_client(tmp_path, gemini_rpm=1, escalation=esc) as (client, _app):
        ok = await client.post("/v1/chat/completions", headers=auth_headers, json=body)
        limited = await client.post("/v1/chat/completions", headers=auth_headers, json=body)

    assert ok.status_code == 200
    assert limited.status_code == 429


# --- x-local-only header ------------------------------------------------------------


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("header_name", ["x-local-only", "X-SmartRouter-Local-Only"])
async def test_local_only_header_never_reaches_cloud_even_if_body_says_public(
    router_client: tuple[httpx.AsyncClient, object],
    auth_headers: dict[str, str],
    header_name: str,
) -> None:
    client, _app = router_client
    gemini = respx.post(GEMINI_URL).mock(return_value=_gemini_ok())
    respx.post(OLLAMA_URL).mock(return_value=_ollama_ok())

    resp = await client.post(
        "/v1/chat/completions",
        headers={**auth_headers, header_name: "true"},
        json={**_HELLO, "smart_router": {"privacy": "public"}},
    )

    assert resp.status_code == 200
    assert resp.headers["X-SmartRouter-Provider"] == "ollama"
    assert gemini.call_count == 0


@pytest.mark.asyncio
@respx.mock
async def test_local_only_header_with_cloud_passthrough_is_rejected(
    router_client: tuple[httpx.AsyncClient, object],
    auth_headers: dict[str, str],
) -> None:
    client, _app = router_client
    gemini = respx.post(GEMINI_URL).mock(return_value=_gemini_ok())

    resp = await client.post(
        "/v1/chat/completions",
        headers={**auth_headers, "x-local-only": "1"},
        json={"model": "gemini-fast", "messages": [{"role": "user", "content": "Hola"}]},
    )

    assert resp.status_code == 403
    assert gemini.call_count == 0


@pytest.mark.asyncio
async def test_local_only_header_invalid_value_returns_400(
    router_client: tuple[httpx.AsyncClient, object],
    auth_headers: dict[str, str],
) -> None:
    client, _app = router_client
    resp = await client.post(
        "/v1/chat/completions",
        headers={**auth_headers, "x-local-only": "maybe"},
        json=_HELLO,
    )
    assert resp.status_code == 400
