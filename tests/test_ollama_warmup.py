"""Unit and integration tests for Ollama keep-alive, preload, and keep-warm watchdog."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from smart_router_llm.dispatcher.queue import ModelAwareScheduler
from smart_router_llm.dispatcher.warmup import (
    run_ollama_keep_warm_loop,
    select_ollama_preload_targets,
    warmup_ollama_target,
)
from smart_router_llm.main import create_app
from smart_router_llm.providers.ollama import (
    OllamaAdapter,
    ollama_model_matches,
    parse_ollama_keep_alive,
)
from smart_router_llm.schemas.config import (
    CapabilitiesConfig,
    CostConfig,
    ModelEntry,
    ModelRegistryConfig,
    PerformanceConfig,
    QueueConfig,
    RuntimeSettings,
)
from smart_router_llm.schemas.openai import ChatCompletionRequest, ChatMessage
from smart_router_llm.schemas.routing import CostType, EstimateRange
from tests.conftest import make_test_policies


def _make_ollama_model(
    model_id: str = "ollama-local:mimo-v2.6-9b",
    provider_model: str = "mimo-v2.6:9b",
    endpoint: str = "http://ollama.local:11434",
    *,
    enabled: bool = True,
) -> ModelEntry:
    return ModelEntry(
        id=model_id,
        enabled=enabled,
        provider="ollama",
        provider_model=provider_model,
        endpoint=endpoint,
        cost=CostConfig(type=CostType.FREE_LOCAL, currency="EUR"),
        capabilities=CapabilitiesConfig(
            max_context_tokens=8192,
            max_output_tokens=4096,
            json_mode=True,
            strict_json_schema=True,
            tool_calling=True,
            streaming=True,
        ),
        performance=PerformanceConfig(
            prefill_tokens_per_s=EstimateRange(min=7.0, expected=9.3, max=11.5),
            decode_tokens_per_s=EstimateRange(min=2.3, expected=3.1, max=3.9),
            cold_load_s=EstimateRange(min=14.0, expected=18.2, max=24.0),
        ),
    )


def _make_cloud_model(model_id: str = "cloud-model") -> ModelEntry:
    return ModelEntry(
        id=model_id,
        enabled=True,
        provider="openai_compatible",
        provider_model="cloud-test",
        endpoint="https://cloud.example.test/v1",
        cost=CostConfig(type=CostType.PER_TOKEN, currency="EUR"),
        capabilities=CapabilitiesConfig(max_context_tokens=32768),
        performance=PerformanceConfig(
            prefill_tokens_per_s=EstimateRange(min=1000.0, expected=2000.0, max=4000.0),
            decode_tokens_per_s=EstimateRange(min=50.0, expected=100.0, max=150.0),
        ),
    )


def test_parse_ollama_keep_alive() -> None:
    assert parse_ollama_keep_alive(None) is None
    assert parse_ollama_keep_alive("") is None
    assert parse_ollama_keep_alive("   ") is None
    assert parse_ollama_keep_alive(-1) == -1
    assert parse_ollama_keep_alive(0) == 0
    assert parse_ollama_keep_alive(300) == 300
    assert parse_ollama_keep_alive("-1") == -1
    assert parse_ollama_keep_alive(" -1 ") == -1
    assert parse_ollama_keep_alive("0") == 0
    assert parse_ollama_keep_alive("300") == 300
    assert parse_ollama_keep_alive("5m") == "5m"
    assert parse_ollama_keep_alive("-1m") == "-1m"


def test_ollama_model_matches() -> None:
    assert ollama_model_matches("mimo-v2.6:9b", "mimo-v2.6:9b") is True
    assert ollama_model_matches("MiMo-V2.6:9B", "mimo-v2.6:9b") is True
    assert ollama_model_matches("llama3:latest", "llama3") is True
    assert ollama_model_matches("llama3", "llama3:latest") is True
    assert ollama_model_matches("qwen3:8b", "mimo-v2.6:9b") is False


def test_ollama_payload_keep_alive() -> None:
    model = _make_ollama_model()
    req = ChatCompletionRequest(
        model="auto-private",
        messages=[ChatMessage(role="user", content="Hola")],
        max_tokens=16,
    )

    default_adapter = OllamaAdapter(httpx.AsyncClient())
    assert "keep_alive" not in default_adapter._build_payload(model, req, stream=False)

    resident_adapter = OllamaAdapter(httpx.AsyncClient(), keep_alive="-1")
    payload = resident_adapter._build_payload(model, req, stream=False)
    assert payload["keep_alive"] == -1


async def test_ollama_adapter_list_loaded_and_warmup() -> None:
    recorded: list[tuple[str, str, dict[str, Any] | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else None
        recorded.append((request.method, str(request.url), body))
        if request.url.path == "/api/ps":
            return httpx.Response(
                200,
                json={"models": [{"name": "mimo-v2.6:9b"}, {"model": "other:latest"}]},
            )
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True, "load_duration": 17_430_000_000})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OllamaAdapter(client, keep_alive="-1")
        model = _make_ollama_model()

        loaded = await adapter.list_loaded_models(model.resolved_endpoint, auth=model.resolved_auth)
        assert loaded == ["mimo-v2.6:9b", "other:latest"]

        load_ms = await adapter.warmup(model)
        assert load_ms == 17430

    assert recorded[0] == ("GET", "http://ollama.local:11434/api/ps", None)
    assert recorded[1] == (
        "POST",
        "http://ollama.local:11434/api/generate",
        {
            "model": "mimo-v2.6:9b",
            "prompt": "",
            "stream": False,
            "keep_alive": -1,
        },
    )


def test_select_ollama_preload_targets_deduplicates_per_endpoint() -> None:
    registry = ModelRegistryConfig(
        models=[
            _make_cloud_model(),
            _make_ollama_model("disabled-local", "old:3b", "http://ollama-1:11434", enabled=False),
            _make_ollama_model("first-local", "mimo-v2.6:9b", "http://ollama-1:11434/"),
            _make_ollama_model("second-same-host", "qwen3:8b", "http://ollama-1:11434"),
            _make_ollama_model("other-host", "qwen3:4b", "http://ollama-2:11434"),
        ]
    )
    targets = select_ollama_preload_targets(registry)
    assert [m.id for m in targets] == ["first-local", "other-host"]


async def test_warmup_ollama_target_behaviors() -> None:
    model = _make_ollama_model()
    loaded_state: list[str] = []
    generate_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal generate_calls
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": n} for n in loaded_state]})
        if request.url.path == "/api/generate":
            generate_calls += 1
            return httpx.Response(200, json={"done": True, "load_duration": 18_200_000_000})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OllamaAdapter(client, keep_alive="-1")
        scheduler = ModelAwareScheduler(QueueConfig(enabled=True))

        # 1. Empty /api/ps -> loads model and marks scheduler warm
        ok = await warmup_ollama_target(
            model,
            adapter=adapter,
            scheduler=scheduler,
            keep_alive="-1",
            force_if_loaded=False,
        )
        assert ok is True
        assert generate_calls == 1
        assert scheduler.is_model_warm(model) is True

        # 2. Already loaded and force_if_loaded=False -> no-op
        loaded_state = ["mimo-v2.6:9b"]
        ok = await warmup_ollama_target(
            model,
            adapter=adapter,
            scheduler=scheduler,
            keep_alive="-1",
            force_if_loaded=False,
        )
        assert ok is True
        assert generate_calls == 1

        # 3. Different model loaded -> does NOT evict it
        loaded_state = ["other:8b"]
        ok = await warmup_ollama_target(
            model,
            adapter=adapter,
            scheduler=scheduler,
            keep_alive="-1",
            force_if_loaded=True,
        )
        assert ok is False
        assert generate_calls == 1

        # 4. Pool busy -> skips without calling Ollama
        loaded_state = []
        async with scheduler.acquire(model):
            ok = await warmup_ollama_target(
                model,
                adapter=adapter,
                scheduler=scheduler,
                keep_alive="-1",
                force_if_loaded=True,
            )
            assert ok is False
        assert generate_calls == 1


async def test_run_ollama_keep_warm_loop_retries_startup_and_recovers() -> None:
    model = _make_ollama_model()
    registry = ModelRegistryConfig(models=[model])
    attempts = 0
    generate_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts, generate_calls
        if request.url.path == "/api/ps":
            attempts += 1
            if attempts == 1:
                raise httpx.ConnectError("connection refused", request=request)
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/generate":
            generate_calls += 1
            return httpx.Response(200, json={"done": True, "load_duration": 1000_000_000})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OllamaAdapter(client, keep_alive="-1")
        scheduler = ModelAwareScheduler(QueueConfig(enabled=True))
        await run_ollama_keep_warm_loop(
            registry=registry,
            adapter=adapter,
            scheduler=scheduler,
            keep_alive="-1",
            preload_on_startup=True,
            interval_s=0,
            startup_retry_delays=(0.01,),
        )
        assert attempts == 2
        assert generate_calls == 1
        assert scheduler.is_model_warm(model) is True


async def test_lifespan_startup_preload_retry_and_clean_shutdown(tmp_path: Path) -> None:
    model = _make_ollama_model()
    registry = ModelRegistryConfig(models=[model])
    ps_calls = 0
    generate_payloads: list[dict[str, Any]] = []
    preloaded = asyncio.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal ps_calls
        if request.url.path == "/api/ps":
            ps_calls += 1
            if ps_calls == 1:
                raise httpx.ConnectError("ollama starting", request=request)
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/generate":
            generate_payloads.append(json.loads(request.content.decode()))
            preloaded.set()
            return httpx.Response(200, json={"done": True, "load_duration": 17_000_000_000})
        return httpx.Response(404)

    provider_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    settings = RuntimeSettings(
        db_path=str(tmp_path / "warmup.db"),
        ollama_preload_on_startup=True,
        ollama_keep_alive="-1",
        ollama_keep_warm_interval_s=300,
    )
    app = create_app(
        settings=settings,
        registry=registry,
        policies=make_test_policies(),
        http_client=provider_http,
    )

    try:
        async with app.router.lifespan_context(app):
            await asyncio.wait_for(preloaded.wait(), timeout=5.0)
            # Allow the warmup coroutine to finish mark_model_warm after receiving the response.
            for _ in range(50):
                if app.state.scheduler.is_model_warm(model):
                    break
                await asyncio.sleep(0.01)

            assert ps_calls >= 2
            assert app.state.scheduler.is_model_warm(model) is True
            assert generate_payloads == [
                {
                    "model": "mimo-v2.6:9b",
                    "prompt": "",
                    "stream": False,
                    "keep_alive": -1,
                }
            ]
            task: asyncio.Task[None] | None = app.state.ollama_warmup_task
            assert task is not None
            assert not task.done()

        assert task is not None
        assert task.done()
    finally:
        await provider_http.aclose()


def test_runtime_settings_default_keeps_warmup_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SMART_ROUTER_OLLAMA_PRELOAD_ON_STARTUP", raising=False)
    monkeypatch.delenv("SMART_ROUTER_OLLAMA_KEEP_ALIVE", raising=False)
    monkeypatch.delenv("SMART_ROUTER_OLLAMA_KEEP_WARM_INTERVAL_S", raising=False)
    cfg = RuntimeSettings(_env_file=None)
    assert cfg.ollama_preload_on_startup is False
    assert cfg.ollama_keep_alive is None
    assert cfg.ollama_keep_warm_interval_s == 0
