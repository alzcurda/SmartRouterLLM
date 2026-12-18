"""Tests for discovery history (Gemini filter + SQLite inbox), probe health, and circuit breaker."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from smart_router_llm.dispatcher.health import ModelHealthTracker, is_quota_exhausted_error
from smart_router_llm.main import create_app
from smart_router_llm.providers.base import ProviderRateLimitError, ProviderTimeoutError
from smart_router_llm.schemas.config import EscalationConfig, RuntimeSettings
from tests.conftest import make_test_policies, make_test_registry

GEMINI_NATIVE_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_CHAT_URL = "https://gemini.example.test/v1beta/openai/chat/completions"
GEMINI_OFFICIAL_CHAT_URL = (
    "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
)
OLLAMA_CHAT_URL = "http://ollama.local:11434/api/chat"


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


@asynccontextmanager
async def _empty_catalog_client(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[httpx.AsyncClient, Any]]:
    monkeypatch.setenv("SMART_ROUTER_API_KEY", "sr-test-secret-token")
    app = create_app(
        settings=RuntimeSettings(
            models_config=str(tmp_path / "missing.yaml"),
            policies_config=str(tmp_path / "missing_policies.yaml"),
            db_path=str(tmp_path / "disc_test.db"),
        ),
        policies=make_test_policies(),
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client, app


@asynccontextmanager
async def _runtime_cb_client(
    tmp_path: Path,
    *,
    escalation: EscalationConfig | None = None,
    gemini_rpm: int | None = None,
) -> AsyncIterator[tuple[httpx.AsyncClient, Any]]:
    registry = make_test_registry()
    gemini = registry.get_model("gemini-fast")
    assert gemini is not None
    gemini.limits.requests_per_minute = gemini_rpm
    policies = make_test_policies()
    policies.escalation = escalation or EscalationConfig(
        backoff_base_s=0.0,
        same_model_retries=0,
        transient_failure_threshold=2,
        transient_cooldown_s=60.0,
        quota_cooldown_s=600.0,
    )
    provider_http = httpx.AsyncClient()
    app = create_app(
        settings=RuntimeSettings(db_path=str(tmp_path / "cb.db")),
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


# --- Discovery history & Gemini native filter --------------------------------------


@pytest.mark.asyncio
@respx.mock
async def test_gemini_native_discovery_filters_non_chat_and_persists_review_history(
    tmp_path: Path,
    auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native_payload_v1 = {
        "models": [
            {
                "name": "models/gemini-4-helium",
                "displayName": "Gemini 4 Helium",
                "supportedGenerationMethods": ["generateContent", "countTokens"],
                "inputTokenLimit": 1048576,
                "outputTokenLimit": 65536,
                "thinking": True,
            },
            {
                "name": "models/gemini-3.8-flash",
                "displayName": "Gemini 3.8 Flash",
                "supportedGenerationMethods": ["generateContent"],
                "inputTokenLimit": 1048576,
                "outputTokenLimit": 65536,
            },
            {
                "name": "models/gemini-embedding-001",
                "displayName": "Embedding",
                "supportedGenerationMethods": ["embedContent"],
            },
            {
                "name": "models/gemini-3.8-live",
                "displayName": "Live",
                "supportedGenerationMethods": ["bidiGenerateContent"],
            },
            {
                "name": "models/gemini-3.8-flash-tts",
                "displayName": "TTS",
                "supportedGenerationMethods": ["generateContent"],
            },
            {
                "name": "models/gemini-3.1-flash-image",
                "displayName": "Image",
                "supportedGenerationMethods": ["generateContent"],
            },
        ]
    }
    native_route = respx.get(GEMINI_NATIVE_MODELS_URL).mock(
        return_value=httpx.Response(200, json=native_payload_v1)
    )

    async with _empty_catalog_client(tmp_path, monkeypatch) as (client, _app):
        # Creating provider triggers initial best-effort discovery automatically
        r_prov = await client.post(
            "/v1/router/providers",
            headers=auth_headers,
            json={
                "provider_id": "gemini-main",
                "name": "Gemini Main",
                "adapter_type": "gemini",
                "api_key": "AIza-fake-key",
            },
        )
        assert r_prov.status_code == 201
        assert native_route.call_count >= 1

        # Default discover excludes non-chat models (only 2 chat models remain)
        r_disc = await client.get("/v1/router/providers/gemini-main/discover", headers=auth_headers)
        assert r_disc.status_code == 200
        ddata = r_disc.json()
        assert ddata["chat_capable_count"] == 2
        assert ddata["non_chat_count"] == 4
        assert ddata["new_count"] == 2
        names = [m["provider_model"] for m in ddata["models"]]
        assert names == ["gemini-3.8-flash", "gemini-4-helium"]
        helium = next(m for m in ddata["models"] if m["provider_model"] == "gemini-4-helium")
        assert helium["input_token_limit"] == 1048576
        assert helium["output_token_limit"] == 65536
        assert helium["supports_thinking"] is True
        assert helium["review_status"] == "new"

        # Querying include_non_chat=true returns all 6
        r_all = await client.get(
            "/v1/router/providers/gemini-main/discover?include_non_chat=true",
            headers=auth_headers,
        )
        assert len(r_all.json()["models"]) == 6

        # Registering gemini-4-helium copies limits and sets review_status -> approved
        r_reg = await client.post(
            "/v1/router/models",
            headers=auth_headers,
            json={"provider_id": "gemini-main", "provider_model": "gemini-4-helium"},
        )
        assert r_reg.status_code == 201
        detail = (await client.get("/v1/router/models/detail", headers=auth_headers)).json()
        reg_m = detail["models"][0]
        assert reg_m["max_context_tokens"] == 1048576
        assert reg_m["max_output_tokens"] == 65536

        # Batch review dismisses gemini-3.8-flash with notes without external HTTP calls
        calls_before = native_route.call_count
        r_batch = await client.post(
            "/v1/router/providers/gemini-main/discovered/review",
            headers=auth_headers,
            json={
                "items": [
                    {
                        "provider_model": "gemini-3.8-flash",
                        "review_status": "dismissed",
                        "review_notes": "Evaluado en sesión: reservado",
                    }
                ]
            },
        )
        assert r_batch.status_code == 200
        assert r_batch.json()["updated"] == 1

        # Persisted inbox /discovered makes zero external HTTP calls
        r_inbox = await client.get(
            "/v1/router/providers/gemini-main/discovered?status=dismissed",
            headers=auth_headers,
        )
        assert r_inbox.status_code == 200
        assert native_route.call_count == calls_before
        assert [m["provider_model"] for m in r_inbox.json()["models"]] == ["gemini-3.8-flash"]
        assert r_inbox.json()["models"][0]["review_notes"] == "Evaluado en sesión: reservado"

        # Single PATCH works and 404s for unknown model
        r_patch = await client.patch(
            "/v1/router/providers/gemini-main/discovered/gemini-3.8-flash",
            headers=auth_headers,
            json={"review_status": "new"},
        )
        assert r_patch.status_code == 200
        r_patch_missing = await client.patch(
            "/v1/router/providers/gemini-main/discovered/does-not-exist",
            headers=auth_headers,
            json={"review_status": "dismissed"},
        )
        assert r_patch_missing.status_code == 404

        # Restore dismissed and re-discover with a retired model removed + a brand new model added
        await client.patch(
            "/v1/router/providers/gemini-main/discovered/gemini-3.8-flash",
            headers=auth_headers,
            json={"review_status": "dismissed"},
        )
        native_route.mock(
            return_value=httpx.Response(
                200,
                json={
                    "models": [
                        native_payload_v1["models"][1],  # gemini-3.8-flash (stays dismissed)
                        {
                            "name": "models/gemini-4-neon",
                            "displayName": "Gemini 4 Neon",
                            "supportedGenerationMethods": ["generateContent"],
                            "inputTokenLimit": 1048576,
                            "outputTokenLimit": 65536,
                        },
                    ]
                },
            )
        )
        r_redisc = await client.get(
            "/v1/router/providers/gemini-main/discover", headers=auth_headers
        )
        assert r_redisc.status_code == 200
        by_pm = {m["provider_model"]: m for m in r_redisc.json()["models"]}
        assert by_pm["gemini-3.8-flash"]["review_status"] == "dismissed"
        assert by_pm["gemini-4-neon"]["review_status"] == "new"
        assert "gemini-4-helium" not in by_pm  # no longer listed upstream

        # Historical query with only_listed=false still shows retired model with still_listed=False
        r_hist = await client.get(
            "/v1/router/providers/gemini-main/discovered?only_listed=false",
            headers=auth_headers,
        )
        hist_by_pm = {m["provider_model"]: m for m in r_hist.json()["models"]}
        assert hist_by_pm["gemini-4-helium"]["still_listed"] is False


# --- Probe health & error classification --------------------------------------------


@pytest.mark.asyncio
@respx.mock
async def test_probe_health_404_429_timeout_and_thinking_fallback(
    tmp_path: Path,
    auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    respx.get(GEMINI_NATIVE_MODELS_URL).mock(return_value=httpx.Response(500))
    respx.get("https://generativelanguage.googleapis.com/v1beta/openai/models").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {"id": "models/m-404"},
                    {"id": "models/m-quota"},
                    {"id": "models/m-timeout"},
                    {"id": "models/m-think"},
                ]
            },
        )
    )

    async with _empty_catalog_client(tmp_path, monkeypatch) as (client, _app):
        await client.post(
            "/v1/router/providers",
            headers=auth_headers,
            json={
                "provider_id": "gem",
                "name": "Gem",
                "adapter_type": "gemini",
                "api_key": "AIza-fake",
            },
        )
        for pm in ("m-404", "m-quota", "m-timeout", "m-think"):
            r = await client.post(
                "/v1/router/models",
                headers=auth_headers,
                json={"provider_id": "gem", "provider_model": pm},
            )
            assert r.status_code == 201

        # 1. 404 -> unavailable + auto_disabled=True
        respx.post(GEMINI_OFFICIAL_CHAT_URL).mock(
            return_value=httpx.Response(404, text="This model is no longer available")
        )
        p404 = (await client.post("/v1/router/models/gem:m-404/probe", headers=auth_headers)).json()
        assert p404["ok"] is False
        assert p404["health_status"] == "unavailable"
        assert p404["auto_disabled"] is True

        # 2. 429 quota 0 -> no_quota + auto_disabled=True
        quota_body = (
            '{"error":{"code":429,"message":'
            '"You exceeded your current quota, please check your plan and billing details."}}'
        )
        respx.post(GEMINI_OFFICIAL_CHAT_URL).mock(return_value=httpx.Response(429, text=quota_body))
        p429 = (
            await client.post("/v1/router/models/gem:m-quota/probe", headers=auth_headers)
        ).json()
        assert p429["ok"] is False
        assert p429["health_status"] == "no_quota"
        assert p429["auto_disabled"] is True

        # 3. ReadTimeout -> descriptive message ("ReadTimeout tras"), degraded, NOT auto_disabled
        respx.post(GEMINI_OFFICIAL_CHAT_URL).mock(side_effect=httpx.ReadTimeout(""))
        pto = (
            await client.post("/v1/router/models/gem:m-timeout/probe", headers=auth_headers)
        ).json()
        assert pto["ok"] is False
        assert "ReadTimeout tras 25s" in pto["error"]
        assert pto["health_status"] == "degraded"
        assert pto["auto_disabled"] is False

        # 4. 400 rejecting reasoning_effort falls back cleanly to standard SSE and marks healthy
        seen_bodies: list[dict[str, Any]] = []
        sse_ok = (
            'data: {"id":"1","choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":12,"completion_tokens":6}}\n\ndata: [DONE]\n\n'
        )

        def _think_handler(req: httpx.Request) -> httpx.Response:
            import json

            body = json.loads(req.content.decode("utf-8"))
            seen_bodies.append(body)
            if "reasoning_effort" in body:
                return httpx.Response(400, text="Unknown field reasoning_effort")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse_ok.encode("utf-8"),
            )

        respx.post(GEMINI_OFFICIAL_CHAT_URL).mock(side_effect=_think_handler)
        pth = (
            await client.post("/v1/router/models/gem:m-think/probe", headers=auth_headers)
        ).json()
        assert pth["ok"] is True
        assert pth["health_status"] == "healthy"
        assert len(seen_bodies) == 2
        assert seen_bodies[0].get("reasoning_effort") == "low"
        assert "reasoning_effort" not in seen_bodies[1]

        detail = (await client.get("/v1/router/models/detail", headers=auth_headers)).json()
        by_id = {m["id"]: m for m in detail["models"]}
        assert by_id["gem:m-404"]["enabled"] is False
        assert by_id["gem:m-404"]["health_status"] == "unavailable"
        assert by_id["gem:m-quota"]["enabled"] is False
        assert by_id["gem:m-quota"]["health_status"] == "no_quota"
        assert by_id["gem:m-timeout"]["enabled"] is True
        assert by_id["gem:m-timeout"]["health_status"] == "degraded"
        assert by_id["gem:m-think"]["enabled"] is True
        assert by_id["gem:m-think"]["health_status"] == "healthy"


# --- Runtime circuit breaker --------------------------------------------------------


def test_health_tracker_quota_and_transient_unit() -> None:
    now = {"t": 100.0}
    cfg = EscalationConfig(
        transient_failure_threshold=2,
        transient_cooldown_s=30.0,
        quota_cooldown_s=600.0,
    )
    tracker = ModelHealthTracker(cfg, clock=lambda: now["t"])

    local_rpm_err = ProviderRateLimitError("Límite local de 5 peticiones/min alcanzado", 429)
    assert is_quota_exhausted_error(local_rpm_err) is False

    quota_err = ProviderRateLimitError("You exceeded your current quota, limit: 0", 429)
    assert is_quota_exhausted_error(quota_err) is True

    # Single transient failure does not block yet
    assert tracker.record_failure("m1", ProviderTimeoutError("t1")) == "none"
    assert tracker.is_blocked("m1")[0] is False

    # Second transient failure opens transient cooldown
    assert tracker.record_failure("m1", ProviderTimeoutError("t2")) == "transient_cooldown"
    blocked, _reason, rem = tracker.is_blocked("m1")
    assert blocked is True
    assert rem == 30.0

    now["t"] += 31.0
    assert tracker.is_blocked("m1")[0] is False

    # Quota error opens long cooldown
    assert tracker.record_failure("m2", quota_err) == "quota_cooldown"
    assert tracker.is_blocked("m2")[2] == 600.0


@pytest.mark.asyncio
@respx.mock
async def test_circuit_breaker_skips_cooling_model_and_local_rpm_does_not_trip_it(
    tmp_path: Path, auth_headers: dict[str, str]
) -> None:
    hello = {"model": "auto-fast", "messages": [{"role": "user", "content": "Hola"}]}

    async with _runtime_cb_client(tmp_path) as (client, app):
        gemini = respx.post(GEMINI_CHAT_URL).mock(return_value=httpx.Response(503, text="busy"))
        ollama = respx.post(OLLAMA_CHAT_URL).mock(return_value=_ollama_ok())

        # Two consecutive 503s trip the circuit breaker on gemini-fast
        r1 = await client.post("/v1/chat/completions", headers=auth_headers, json=hello)
        r2 = await client.post("/v1/chat/completions", headers=auth_headers, json=hello)
        assert r1.status_code == 200 and r1.headers["X-SmartRouter-Provider"] == "ollama"
        assert r2.status_code == 200 and r2.headers["X-SmartRouter-Provider"] == "ollama"
        assert gemini.call_count == 2

        # Third request skips gemini-fast completely without calling upstream
        r3 = await client.post("/v1/chat/completions", headers=auth_headers, json=hello)
        assert r3.status_code == 200
        assert r3.headers["X-SmartRouter-Provider"] == "ollama"
        assert r3.headers["X-SmartRouter-Escalations"] == "0"
        assert gemini.call_count == 2
        assert ollama.call_count == 3

        # Re-enabling via PATCH clears the cooldown immediately
        await client.patch(
            "/v1/router/models/gemini-fast", headers=auth_headers, json={"enabled": True}
        )
        assert app.state.health_tracker.is_blocked("gemini-fast")[0] is False

    # 404 in live traffic auto-disables in SQLite
    async with _runtime_cb_client(tmp_path / "p404") as (client, _app):
        respx.post(GEMINI_CHAT_URL).mock(return_value=httpx.Response(404, text="not found"))
        respx.post(OLLAMA_CHAT_URL).mock(return_value=_ollama_ok())
        r = await client.post("/v1/chat/completions", headers=auth_headers, json=hello)
        assert r.status_code == 200
        detail = (await client.get("/v1/router/models/detail", headers=auth_headers)).json()
        gf = next(m for m in detail["models"] if m["id"] == "gemini-fast")
        assert gf["enabled"] is False
        assert gf["health_status"] == "unavailable"

    # Local RPM limit error must NOT trip the circuit breaker
    esc_rpm = EscalationConfig(backoff_base_s=0.0, rate_limit_max_wait_s=0.0)
    async with _runtime_cb_client(tmp_path / "rpm", escalation=esc_rpm, gemini_rpm=1) as (
        client,
        app,
    ):
        respx.post(GEMINI_CHAT_URL).mock(return_value=_gemini_ok())
        respx.post(OLLAMA_CHAT_URL).mock(return_value=_ollama_ok())
        await client.post("/v1/chat/completions", headers=auth_headers, json=hello)
        await client.post("/v1/chat/completions", headers=auth_headers, json=hello)
        assert app.state.health_tracker.is_blocked("gemini-fast")[0] is False
