"""Critical tests proving privacy: private/restricted requests NEVER leave local models."""

from __future__ import annotations

import httpx
import pytest
import respx


@pytest.mark.asyncio
@respx.mock
async def test_private_request_never_calls_cloud_even_when_priority_is_quality(
    router_client: tuple[httpx.AsyncClient, object],
    auth_headers: dict[str, str],
) -> None:
    """A private request with priority=quality MUST stay local and never invoke cloud API."""
    client, app = router_client

    cloud_route = respx.post("https://gemini.example.test/v1beta/openai/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": [{"message": {"content": "leaked"}}]})
    )
    ollama_route = respx.post("http://ollama.local:11434/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "Respuesta privada local"},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 42,
                "eval_count": 12,
                "load_duration": 500_000_000,
                "prompt_eval_duration": 1_200_000_000,
                "eval_duration": 800_000_000,
                "total_duration": 2_500_000_000,
            },
        )
    )

    resp = await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Analiza este contrato confidencial."}],
            "smart_router": {
                "privacy": "private",
                "priority": "quality",
                "task_type": "reasoning",
            },
        },
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["model"] in {"ollama-4b", "ollama-9b"}
    assert resp.headers["X-SmartRouter-Provider"] == "ollama"
    assert cloud_route.call_count == 0
    assert ollama_route.call_count == 1

    # Verify telemetry applied hash_only (no raw prompt or response saved)
    decision_id = resp.headers["X-SmartRouter-Decision-Id"]
    store = app.state.store
    row = await store.get_decision(decision_id)
    assert row is not None
    assert row["privacy_level"] == "private"
    assert row["content_retention"] == "hash_only"
    assert row["prompt_sha256"] is not None
    assert row["prompt_payload_json"] is None
    assert row["response_payload_json"] is None


@pytest.mark.asyncio
@respx.mock
async def test_private_passthrough_to_cloud_model_is_hard_blocked(
    router_client: tuple[httpx.AsyncClient, object],
    auth_headers: dict[str, str],
) -> None:
    """Explicit cloud passthrough with privacy=private must return 403 and make 0 cloud calls."""
    client, _app = router_client
    cloud_route = respx.post("https://gemini.example.test/v1beta/openai/chat/completions").mock(
        return_value=httpx.Response(
            200, json={"choices": [{"message": {"content": "should not happen"}}]}
        )
    )

    resp = await client.post(
        "/v1/chat/completions",
        headers={**auth_headers, "X-SmartRouter-Privacy": "private"},
        json={
            "model": "gemini-fast",
            "messages": [{"role": "user", "content": "Datos médicos privados"}],
        },
    )

    assert resp.status_code == 403
    assert cloud_route.call_count == 0


@pytest.mark.asyncio
@respx.mock
async def test_auto_private_alias_and_restricted_metadata_only_retention(
    router_client: tuple[httpx.AsyncClient, object],
    auth_headers: dict[str, str],
) -> None:
    """auto-private forces local; restricted enforces metadata_only (no prompt hash or payload)."""
    client, app = router_client
    cloud_route = respx.post("https://gemini.example.test/v1beta/openai/chat/completions").mock(
        return_value=httpx.Response(200, json={})
    )
    respx.post("http://ollama.local:11434/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "Procesado localmente"},
                "done": True,
                "prompt_eval_count": 20,
                "eval_count": 8,
            },
        )
    )

    resp = await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={
            "model": "auto-private",
            "messages": [{"role": "user", "content": "Documento altamente restringido"}],
            "smart_router": {"privacy": "restricted"},
        },
    )

    assert resp.status_code == 200
    assert cloud_route.call_count == 0
    decision_id = resp.headers["X-SmartRouter-Decision-Id"]
    row = await app.state.store.get_decision(decision_id)
    assert row is not None
    assert row["content_retention"] == "metadata_only"
    assert row["prompt_sha256"] is None
    assert row["prompt_payload_json"] is None
    assert row["response_payload_json"] is None
