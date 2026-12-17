"""Tests for YAML-only model addition, OpenAI-compatible API, auth, and streaming."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx

from smart_router_llm.config.loader import load_model_registry, load_policies
from smart_router_llm.main import create_app
from smart_router_llm.schemas.config import RuntimeSettings


def test_example_yaml_configs_load_cleanly() -> None:
    """Repository config/models.example.yaml and policies.example.yaml must validate cleanly."""
    registry = load_model_registry("config/models.example.yaml")
    policies = load_policies("config/policies.example.yaml")
    assert len(registry.models) >= 4
    assert "auto" in policies.aliases
    assert "auto-private" in policies.aliases
    # Verify placeholder cloud models keep unverified flag and infer defaults
    gemini = registry.get_model("gemini-fast")
    assert gemini is not None
    assert gemini.has_unverified_data is True
    assert gemini.resolved_endpoint == "https://generativelanguage.googleapis.com/v1beta/openai"
    assert gemini.resolved_auth.type == "bearer_env"
    assert gemini.resolved_auth.env_var == "GEMINI_API_KEY"


def test_single_shared_api_key_auth_without_apps_list() -> None:
    """With apps=[], SMART_ROUTER_API_KEY authenticates requests as default app."""
    from smart_router_llm.api.auth import resolve_app_from_token

    policies = load_policies("config/policies.example.yaml")
    assert policies.apps == []
    matched = resolve_app_from_token(
        "shared-key-123",
        policies,
        env={"SMART_ROUTER_API_KEY": "shared-key-123"},
    )
    assert matched is not None
    assert matched.name == "default"
    assert (
        resolve_app_from_token("wrong", policies, env={"SMART_ROUTER_API_KEY": "shared-key-123"})
        is None
    )


@pytest.mark.asyncio
@respx.mock
async def test_adding_model_via_yaml_only_makes_it_routable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Adding a brand-new model in YAML requires zero code changes."""
    monkeypatch.setenv("YAML_TEST_APP_KEY", "yaml-app-secret")
    monkeypatch.setenv("CUSTOM_CLOUD_KEY", "custom-cloud-secret")

    models_yaml = tmp_path / "models.yaml"
    models_yaml.write_text(
        """
schema_version: 1
models:
  - id: custom-yaml-model
    enabled: true
    provider: openai_compatible
    provider_model: my-new-model-v1
    model_name_status: verified
    endpoint: "https://custom.provider.test/v1"
    auth:
      type: bearer_env
      env_var: CUSTOM_CLOUD_KEY
    cost:
      type: per_token
      currency: EUR
      input_per_1m_tokens: 0.2
      output_per_1m_tokens: 0.4
      verification_status: verified
    privacy:
      allowed_levels: [public]
    capabilities:
      max_context_tokens: 64000
      max_output_tokens: 4096
      json_mode: true
      strict_json_schema: true
      tool_calling: true
      streaming: true
      vision: false
      strong_languages: [es, en]
      verification_status: verified
    performance:
      prefill_tokens_per_s: { min: 1000.0, expected: 2000.0, max: 3000.0 }
      decode_tokens_per_s: { min: 50.0, expected: 80.0, max: 120.0 }
      base_latency_s: { min: 0.2, expected: 0.5, max: 1.0 }
      cold_load_s: { min: 0.0, expected: 0.0, max: 0.0 }
      verification_status: verified
    quality_profile:
      default: 0.90
      verification_status: manual
    limits:
      max_concurrency: 2
      timeout_s: 60
""",
        encoding="utf-8",
    )

    policies_yaml = tmp_path / "policies.yaml"
    policies_yaml.write_text(
        """
schema_version: 1
apps:
  - name: yaml-app
    api_key_env: YAML_TEST_APP_KEY
""",
        encoding="utf-8",
    )

    respx.post("https://custom.provider.test/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "cmpl-yaml",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Hola desde modelo YAML"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 6},
            },
        )
    )

    settings = RuntimeSettings(
        models_config=str(models_yaml),
        policies_config=str(policies_yaml),
        db_path=str(tmp_path / "yaml.db"),
    )
    provider_http = httpx.AsyncClient()
    app = create_app(settings=settings, http_client=provider_http)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            headers = {"Authorization": "Bearer yaml-app-secret"}

            models_resp = await client.get("/v1/models", headers=headers)
            assert models_resp.status_code == 200
            ids = {item["id"] for item in models_resp.json()["data"]}
            assert "custom-yaml-model" in ids
            assert "auto" in ids

            chat_resp = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Hola"}],
                },
            )
            assert chat_resp.status_code == 200
            body = chat_resp.json()
            assert body["model"] == "custom-yaml-model"
            assert body["smart_router"]["selected_model"] == "custom-yaml-model"
            assert body["smart_router"]["reason"]
            assert chat_resp.headers["X-SmartRouter-Model"] == "custom-yaml-model"
            assert chat_resp.headers["X-SmartRouter-Reason"]

    await provider_http.aclose()


@pytest.mark.asyncio
async def test_auth_required_on_v1_endpoints(
    router_client: tuple[httpx.AsyncClient, object],
) -> None:
    """Missing or invalid Bearer token must be rejected with HTTP 401."""
    client, _app = router_client

    r_missing = await client.get("/v1/models")
    assert r_missing.status_code == 401

    r_bad = await client.get("/v1/models", headers={"Authorization": "Bearer wrong-key"})
    assert r_bad.status_code == 401

    r_health = await client.get("/healthz")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"


@pytest.mark.asyncio
@respx.mock
async def test_streaming_ollama_translates_ndjson_to_openai_sse(
    router_client: tuple[httpx.AsyncClient, object],
    auth_headers: dict[str, str],
) -> None:
    """Streaming requests to Ollama translate NDJSON chunks into OpenAI SSE events."""
    client, _app = router_client
    ndjson = (
        json.dumps({"message": {"role": "assistant", "content": "Hola "}, "done": False})
        + "\n"
        + json.dumps(
            {
                "message": {"role": "assistant", "content": "mundo"},
                "done": True,
                "done_reason": "stop",
            }
        )
        + "\n"
    )
    respx.post("http://ollama.local:11434/api/chat").mock(
        return_value=httpx.Response(200, content=ndjson.encode("utf-8"))
    )

    resp = await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={
            "model": "auto-private",
            "stream": True,
            "messages": [{"role": "user", "content": "Saluda"}],
        },
    )

    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    assert resp.headers["X-SmartRouter-Provider"] == "ollama"
    text = resp.text
    assert "Hola " in text
    assert "mundo" in text
    assert "data: [DONE]" in text
