"""Tests for prefill/decode estimator, budget hard-blocking, and estimate mode."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx

from smart_router_llm.analyzer.request_analyzer import RequestAnalyzer
from smart_router_llm.estimator.cost_latency import CostLatencyEstimator
from smart_router_llm.main import create_app
from smart_router_llm.schemas.config import CurrencyConfig, HeuristicsConfig, RuntimeSettings
from smart_router_llm.schemas.openai import ChatCompletionRequest, ChatMessage
from smart_router_llm.schemas.routing import RoutingMetadata
from tests.conftest import make_test_policies, make_test_registry


def test_estimator_models_prefill_dominance_on_long_cpu_prompts() -> None:
    """Long input prompts on slow CPU local models must show prefill dominating latency."""
    registry = make_test_registry()
    ollama_9b = registry.get_model("ollama-9b")
    assert ollama_9b is not None

    analyzer = RequestAnalyzer(HeuristicsConfig())
    long_doc = "Cláusula contractual de ejemplo. " * 1200  # ~38k chars -> ~10k tokens
    req = ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content=long_doc)],
        max_tokens=100,
    )
    signals = analyzer.analyze(req, RoutingMetadata())
    estimator = CostLatencyEstimator(CurrencyConfig())
    est = estimator.estimate(ollama_9b, signals)

    assert est.cost_eur.expected == 0.0
    assert est.latency_s.min <= est.latency_s.expected <= est.latency_s.max
    # Prefill should dominate over decode for 10k input tokens vs <=100 output tokens
    assert est.latency_breakdown_s.prefill.expected > est.latency_breakdown_s.decode.expected * 5
    # Should reflect minutes-scale latency on low-power CPU (~10k / 6 tok/s > 1000 s)
    assert est.latency_s.expected > 600.0


@pytest.mark.asyncio
@respx.mock
async def test_budget_hard_block_excludes_cloud_but_allows_free_local(
    tmp_path: Path,
    auth_headers: dict[str, str],
) -> None:
    """When daily cloud budget is 0.00 EUR, cloud models are excluded while local still runs."""
    db_file = tmp_path / "budget_test.db"
    settings = RuntimeSettings(db_path=str(db_file))
    provider_http = httpx.AsyncClient()
    app = create_app(
        settings=settings,
        registry=make_test_registry(),
        policies=make_test_policies(daily_eur=0.00001, monthly_eur=0.00001),
        http_client=provider_http,
    )

    cloud_route = respx.post("https://gemini.example.test/v1beta/openai/chat/completions").mock(
        return_value=httpx.Response(200, json={})
    )
    ollama_route = respx.post("http://ollama.local:11434/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "Ejecutado en local sin coste"},
                "done": True,
                "prompt_eval_count": 300,
                "eval_count": 50,
            },
        )
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. auto-best still falls back to local because cloud exceeds tiny budget
            resp = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={
                    "model": "auto-best",
                    "messages": [{"role": "user", "content": "Explica brevemente TCP/IP " * 20}],
                },
            )
            assert resp.status_code == 200
            assert resp.headers["X-SmartRouter-Provider"] == "ollama"
            assert cloud_route.call_count == 0
            assert ollama_route.call_count == 1

            # 2. Passthrough to cloud returns 429 when budget is exceeded
            resp_cloud = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={
                    "model": "gemini-fast",
                    "messages": [{"role": "user", "content": "Texto largo " * 50}],
                },
            )
            assert resp_cloud.status_code == 429
            assert cloud_route.call_count == 0

    await provider_http.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_estimate_mode_returns_options_without_invoking_providers(
    router_client: tuple[httpx.AsyncClient, object],
    auth_headers: dict[str, str],
) -> None:
    """mode='estimate' returns ranked options, ranges, and Spanish summary with 0 provider calls."""
    client, _app = router_client
    cloud_route = respx.post("https://gemini.example.test/v1beta/openai/chat/completions").mock(
        return_value=httpx.Response(200, json={})
    )
    ollama_route = respx.post("http://ollama.local:11434/api/chat").mock(
        return_value=httpx.Response(200, json={})
    )

    resp = await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Resume este documento en 3 puntos."}],
            "smart_router": {"mode": "estimate"},
        },
    )

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "estimated"
    assert data["recommended_model"] is not None
    assert len(data["options"]) == 3
    assert "Recomendado" in data["summary_es"]
    assert cloud_route.call_count == 0
    assert ollama_route.call_count == 0
