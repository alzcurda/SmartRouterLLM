"""Unit tests for OllamaAdapter payload construction."""

from __future__ import annotations

import httpx

from smart_router_llm.providers.ollama import OllamaAdapter
from smart_router_llm.schemas.config import (
    CapabilitiesConfig,
    CostConfig,
    ModelEntry,
    PerformanceConfig,
)
from smart_router_llm.schemas.openai import ChatCompletionRequest, ChatMessage
from smart_router_llm.schemas.routing import CostType, EstimateRange


def _make_ollama_model(provider_model: str) -> ModelEntry:
    return ModelEntry(
        id=f"ollama-local:{provider_model.replace(':', '-')}",
        provider="ollama",
        provider_model=provider_model,
        endpoint="http://ollama:11434",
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
            prefill_tokens_per_s=EstimateRange(min=6.5, expected=8.9, max=11.0),
            decode_tokens_per_s=EstimateRange(min=2.2, expected=3.1, max=4.0),
        ),
    )


def _sample_request() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="auto-private",
        messages=[ChatMessage(role="user", content="Hola")],
        max_tokens=32,
    )


def test_ollama_payload_disables_thinking_for_thinking_models() -> None:
    adapter = OllamaAdapter(httpx.AsyncClient())
    req = _sample_request()

    for tag in (
        "qwen3:8b",
        "qwen3:4b",
        "Qwen3:8B",
        "qwen3.5:9b",
        "mimo-v2.6:9b",
        "MiMo-V2.6:9B",
        "gemma4:12b-it-qat",
    ):
        payload = adapter._build_payload(_make_ollama_model(tag), req, stream=False)
        assert payload["think"] is False


def test_ollama_payload_omits_think_for_non_thinking_models() -> None:
    adapter = OllamaAdapter(httpx.AsyncClient())
    req = _sample_request()

    for tag in ("qwen2.5:3b", "gemma2:9b", "gemma3:4b", "ministral-3:8b"):
        payload = adapter._build_payload(_make_ollama_model(tag), req, stream=False)
        assert "think" not in payload
