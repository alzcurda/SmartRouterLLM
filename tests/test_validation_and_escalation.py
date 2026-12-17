"""Tests for response validation (JSON, Schema, literal evidence) and automatic escalation."""

from __future__ import annotations

import json

import httpx
import pytest
import respx


@pytest.mark.asyncio
@respx.mock
async def test_invalid_json_escalates_to_next_candidate_and_logs_attempts(
    router_client: tuple[httpx.AsyncClient, object],
    auth_headers: dict[str, str],
) -> None:
    """If chosen model returns invalid JSON, router escalates and logs both attempts."""
    client, app = router_client

    # Priority=cost selects ollama-4b first, then ollama-9b (or cloud if needed).
    # Simulate ollama-4b returning broken JSON, and second call (ollama-9b) returning valid JSON.
    call_counter = {"n": 0}

    def _ollama_handler(request: httpx.Request) -> httpx.Response:
        call_counter["n"] += 1
        _payload = json.loads(request.content.decode("utf-8"))
        if call_counter["n"] == 1:
            return httpx.Response(
                200,
                json={
                    "message": {"role": "assistant", "content": "Esto NO es JSON válido {"},
                    "done": True,
                    "prompt_eval_count": 50,
                    "eval_count": 15,
                    "load_duration": 300_000_000,
                    "prompt_eval_duration": 900_000_000,
                    "eval_duration": 600_000_000,
                },
            )
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": json.dumps({"invoice_id": "INV-42", "total": 120.5}),
                },
                "done": True,
                "prompt_eval_count": 50,
                "eval_count": 22,
                "load_duration": 1_000_000_000,
                "prompt_eval_duration": 2_000_000_000,
                "eval_duration": 1_500_000_000,
            },
        )

    respx.post("http://ollama.local:11434/api/chat").mock(side_effect=_ollama_handler)

    resp = await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={
            "model": "auto-cheap",
            "messages": [{"role": "user", "content": "Extrae invoice_id y total en JSON."}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "invoice",
                    "schema": {
                        "type": "object",
                        "required": ["invoice_id", "total"],
                        "properties": {
                            "invoice_id": {"type": "string"},
                            "total": {"type": "number"},
                        },
                    },
                },
            },
            "smart_router": {"privacy": "private"},
        },
    )

    assert resp.status_code == 200
    assert call_counter["n"] == 2
    assert resp.headers["X-SmartRouter-Escalations"] == "1"
    body = resp.json()
    assert body["smart_router"]["escalations"] == 1
    assert json.loads(body["choices"][0]["message"]["content"])["invoice_id"] == "INV-42"

    # Verify both attempts and Ollama timing metrics were persisted in SQLite
    decision_id = resp.headers["X-SmartRouter-Decision-Id"]
    store = app.state.store
    attempts = await store.get_attempts(decision_id)
    assert len(attempts) == 2
    assert attempts[0]["model_id"] != attempts[1]["model_id"]
    assert attempts[0]["status"] == "validation_failed"
    assert attempts[0]["validation_passed"] == 0
    assert attempts[0]["prefill_ms"] == 900
    assert attempts[1]["status"] == "succeeded"
    assert attempts[1]["validation_passed"] == 1
    assert attempts[1]["decode_ms"] == 1500


@pytest.mark.asyncio
@respx.mock
async def test_literal_evidence_validator_triggers_escalation_on_hallucinated_quote(
    router_client: tuple[httpx.AsyncClient, object],
    auth_headers: dict[str, str],
) -> None:
    """When first candidate hallucinates evidence not present in prompt, router escalates."""
    client, _app = router_client

    # priority=speed picks gemini-fast first; if gemini hallucinates, escalates to ollama-4b
    respx.post("https://gemini.example.test/v1beta/openai/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "gem-1",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "verdict": "ok",
                                    "evidence": "cita completamente inventada que no existe",
                                }
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 40, "completion_tokens": 20},
            },
        )
    )
    respx.post("http://ollama.local:11434/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "verdict": "ok",
                            "evidence": "El plazo de entrega será de 15 días hábiles",
                        }
                    ),
                },
                "done": True,
                "prompt_eval_count": 40,
                "eval_count": 20,
            },
        )
    )

    resp = await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={
            "model": "auto-fast",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Contrato: El plazo de entrega será de 15 días hábiles desde la firma."
                    ),
                }
            ],
            "response_format": {"type": "json_object"},
            "smart_router": {
                "validation": {
                    "require_valid_json": True,
                    "verify_literal_evidence": {
                        "field_path": "$.evidence",
                        "min_match_ratio": 1.0,
                    },
                }
            },
        },
    )

    assert resp.status_code == 200
    assert resp.headers["X-SmartRouter-Escalations"] == "1"
    assert resp.headers["X-SmartRouter-Provider"] == "ollama"


@pytest.mark.asyncio
@respx.mock
async def test_provider_500_falls_back_to_next_candidate(
    router_client: tuple[httpx.AsyncClient, object],
    auth_headers: dict[str, str],
) -> None:
    """Upstream 500 error triggers automatic fallback to next ranked model."""
    client, _app = router_client
    respx.post("https://gemini.example.test/v1beta/openai/chat/completions").mock(
        return_value=httpx.Response(503, text="Service Unavailable")
    )
    respx.post("http://ollama.local:11434/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "Fallback exitoso"},
                "done": True,
                "prompt_eval_count": 15,
                "eval_count": 5,
            },
        )
    )

    resp = await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={
            "model": "auto-fast",
            "messages": [{"role": "user", "content": "Hola"}],
        },
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "Fallback exitoso"
    assert resp.headers["X-SmartRouter-Escalations"] == "1"
