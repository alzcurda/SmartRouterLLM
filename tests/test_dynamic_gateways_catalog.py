"""Tests for SQLite-backed dynamic API Gateways, discovery, hot-reload, pull, and probe."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx

from smart_router_llm.config.secrets import (
    SecretEncryptionError,
    decrypt_secret,
    encrypt_secret,
    mask_secret_prefix,
)
from smart_router_llm.main import create_app
from smart_router_llm.schemas.config import ModelRegistryConfig, RuntimeSettings
from tests.conftest import make_test_policies


@pytest.mark.asyncio
@respx.mock
async def test_zero_yaml_boot_gateway_discovery_registration_probe_and_hot_reload(
    tmp_path: Path,
    auth_headers: dict[str, str],
) -> None:
    """Start empty, add gateways in SQLite, discover live models, register, probe, and route."""
    app = create_app(
        settings=RuntimeSettings(
            models_config=str(tmp_path / "does_not_exist.yaml"),
            policies_config=str(tmp_path / "also_missing.yaml"),
            db_path=str(tmp_path / "dynamic.db"),
        ),
        registry=ModelRegistryConfig(models=[]),
        policies=make_test_policies(),
        http_client=httpx.AsyncClient(),
    )

    # Mock Ollama /api/tags, /api/pull, and /api/chat
    respx.get("http://ollama.test:11434/api/tags").mock(
        return_value=httpx.Response(
            200,
            json={
                "models": [
                    {
                        "name": "qwen3:4b",
                        "size": 2_500_000_000,
                        "details": {
                            "family": "qwen3",
                            "parameter_size": "4B",
                            "quantization_level": "Q4_K_M",
                        },
                    }
                ]
            },
        )
    )
    respx.post("http://ollama.test:11434/api/pull").mock(
        return_value=httpx.Response(200, json={"status": "success"})
    )
    respx.post("http://ollama.test:11434/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": '{"status": "ok"}'},
                "done": True,
                "prompt_eval_count": 40,
                "eval_count": 10,
                "load_duration": 1_500_000_000,
                "prompt_eval_duration": 1_000_000_000,  # 40 tok/s
                "eval_duration": 1_000_000_000,  # 10 tok/s
                "total_duration": 3_500_000_000,
            },
        )
    )

    # Mock Gemini /models discovery
    respx.get("https://generativelanguage.googleapis.com/v1beta/openai/models").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {"id": "models/gemini-3.8-flash", "owned_by": "google"},
                ]
            },
        )
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 0. Starts empty
            r_init = await client.get("/v1/router/models/detail", headers=auth_headers)
            assert r_init.status_code == 200
            assert r_init.json()["count"] == 0

            # 1. Create Ollama gateway and Gemini gateway via API
            r_p1 = await client.post(
                "/v1/router/providers",
                headers=auth_headers,
                json={
                    "name": "Ollama Test",
                    "adapter_type": "ollama",
                    "endpoint": "http://ollama.test:11434",
                },
            )
            assert r_p1.status_code == 201
            ollama_pid = r_p1.json()["provider_id"]

            r_p2 = await client.post(
                "/v1/router/providers",
                headers=auth_headers,
                json={
                    "name": "Gemini Cloud",
                    "adapter_type": "gemini",
                    "auth_type": "bearer_env",
                    "auth_env_var": "TEST_GEMINI_API_KEY",
                },
            )
            assert r_p2.status_code == 201
            gemini_pid = r_p2.json()["provider_id"]

            # 2. Discover models on both gateways
            r_disc_ol = await client.get(
                f"/v1/router/providers/{ollama_pid}/discover", headers=auth_headers
            )
            assert r_disc_ol.status_code == 200
            assert r_disc_ol.json()["models"][0]["provider_model"] == "qwen3:4b"
            assert r_disc_ol.json()["models"][0]["already_registered"] is False

            r_disc_gem = await client.get(
                f"/v1/router/providers/{gemini_pid}/discover", headers=auth_headers
            )
            assert r_disc_gem.status_code == 200
            assert r_disc_gem.json()["models"][0]["provider_model"] == "gemini-3.8-flash"

            # 3. Trigger Ollama pull
            r_pull = await client.post(
                f"/v1/router/providers/{ollama_pid}/ollama/pull",
                headers=auth_headers,
                json={"model_tag": "qwen3:8b"},
            )
            assert r_pull.status_code == 200
            assert r_pull.json()["status"] == "success"

            # 4. Register discovered Ollama model -> hot-reloaded immediately!
            r_reg = await client.post(
                "/v1/router/models",
                headers=auth_headers,
                json={
                    "provider_id": ollama_pid,
                    "provider_model": "qwen3:4b",
                    "model_id": "ollama-qwen3-4b",
                },
            )
            assert r_reg.status_code == 201
            assert r_reg.json()["id"] == "ollama-qwen3-4b"

            # 5. Probe measures real prefill/decode and updates perf_status -> measured
            r_probe = await client.post(
                "/v1/router/models/ollama-qwen3-4b/probe", headers=auth_headers
            )
            assert r_probe.status_code == 200
            pdata = r_probe.json()
            assert pdata["ok"] is True
            assert pdata["measured_prefill_tps"] == pytest.approx(40.0, rel=0.05)
            assert pdata["measured_decode_tps"] == pytest.approx(10.0, rel=0.05)

            # 6. Immediately routable without restart!
            r_chat = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={
                    "model": "auto-private",
                    "messages": [{"role": "user", "content": "Hola"}],
                },
            )
            assert r_chat.status_code == 200
            assert r_chat.headers["X-SmartRouter-Model"] == "ollama-qwen3-4b"

            # 6b. Local requests/min limit is editable in hot reload (0 clears it)
            r_rpm = await client.patch(
                "/v1/router/models/ollama-qwen3-4b",
                headers=auth_headers,
                json={"requests_per_minute": 12},
            )
            assert r_rpm.status_code == 200
            detail = (await client.get("/v1/router/models/detail", headers=auth_headers)).json()
            rpm_by_id = {m["id"]: m["requests_per_minute"] for m in detail["models"]}
            assert rpm_by_id["ollama-qwen3-4b"] == 12
            r_rpm_clear = await client.patch(
                "/v1/router/models/ollama-qwen3-4b",
                headers=auth_headers,
                json={"requests_per_minute": 0},
            )
            assert r_rpm_clear.status_code == 200
            detail = (await client.get("/v1/router/models/detail", headers=auth_headers)).json()
            rpm_by_id = {m["id"]: m["requests_per_minute"] for m in detail["models"]}
            assert rpm_by_id["ollama-qwen3-4b"] is None

            # 7. Toggle disabled in hot reload -> no longer eligible
            r_off = await client.patch(
                "/v1/router/models/ollama-qwen3-4b",
                headers=auth_headers,
                json={"enabled": False},
            )
            assert r_off.status_code == 200
            assert r_off.json()["enabled"] is False

            # 8. Delete model cleanly
            r_del = await client.delete("/v1/router/models/ollama-qwen3-4b", headers=auth_headers)
            assert r_del.status_code == 200
            assert (await client.get("/v1/router/models/detail", headers=auth_headers)).json()[
                "count"
            ] == 0


@pytest.mark.asyncio
@respx.mock
async def test_two_gemini_gateways_register_same_model_independently(
    tmp_path: Path,
    auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two Gemini gateways with different keys produce unique gateway:model IDs."""
    monkeypatch.setenv("GEMINI_KEY_A", "key-a")
    monkeypatch.setenv("GEMINI_KEY_B", "key-b")

    app = create_app(
        settings=RuntimeSettings(
            models_config=str(tmp_path / "missing.yaml"),
            policies_config=str(tmp_path / "missing_p.yaml"),
            db_path=str(tmp_path / "two_gemini.db"),
        ),
        registry=ModelRegistryConfig(models=[]),
        policies=make_test_policies(),
        http_client=httpx.AsyncClient(),
    )

    respx.get("https://generativelanguage.googleapis.com/v1beta/openai/models").mock(
        return_value=httpx.Response(
            200,
            json={"data": [{"id": "models/gemini-3.8-flash", "owned_by": "google"}]},
        )
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            p1 = (
                await client.post(
                    "/v1/router/providers",
                    headers=auth_headers,
                    json={
                        "provider_id": "gemini-personal",
                        "name": "Gemini Personal",
                        "adapter_type": "gemini",
                        "auth_type": "bearer_env",
                        "auth_env_var": "GEMINI_KEY_A",
                    },
                )
            ).json()["provider_id"]
            p2 = (
                await client.post(
                    "/v1/router/providers",
                    headers=auth_headers,
                    json={
                        "provider_id": "gemini-trabajo",
                        "name": "Gemini Trabajo",
                        "adapter_type": "gemini",
                        "auth_type": "bearer_env",
                        "auth_env_var": "GEMINI_KEY_B",
                    },
                )
            ).json()["provider_id"]

            d1 = (
                await client.get(f"/v1/router/providers/{p1}/discover", headers=auth_headers)
            ).json()
            assert d1["models"][0]["suggested_id"] == "gemini-personal:gemini-3.8-flash"

            r1 = await client.post(
                "/v1/router/models",
                headers=auth_headers,
                json={"provider_id": p1, "provider_model": "gemini-3.8-flash"},
            )
            assert r1.status_code == 201
            assert r1.json()["id"] == "gemini-personal:gemini-3.8-flash"

            d2 = (
                await client.get(f"/v1/router/providers/{p2}/discover", headers=auth_headers)
            ).json()
            assert d2["models"][0]["already_registered"] is False
            assert d2["models"][0]["suggested_id"] == "gemini-trabajo:gemini-3.8-flash"

            r2 = await client.post(
                "/v1/router/models",
                headers=auth_headers,
                json={"provider_id": p2, "provider_model": "gemini-3.8-flash"},
            )
            assert r2.status_code == 201
            assert r2.json()["id"] == "gemini-trabajo:gemini-3.8-flash"

            detail = (await client.get("/v1/router/models/detail", headers=auth_headers)).json()
            assert detail["count"] == 2
            by_id = {m["id"]: m for m in detail["models"]}
            assert by_id["gemini-personal:gemini-3.8-flash"]["provider_name"] == "Gemini Personal"
            assert by_id["gemini-trabajo:gemini-3.8-flash"]["provider_name"] == "Gemini Trabajo"


def test_fernet_secret_encryption_roundtrip_and_errors() -> None:
    """Fernet helper encrypts/decrypts via SMART_ROUTER_API_KEY and rejects wrong/missing master."""
    env_a = {"SMART_ROUTER_API_KEY": "master-secret-alpha"}
    env_b = {"SMART_ROUTER_API_KEY": "master-secret-beta"}

    token = encrypt_secret("AIzaSyDummyKey987654", env=env_a)
    assert "AIzaSy" not in token
    assert decrypt_secret(token, env=env_a) == "AIzaSyDummyKey987654"
    assert mask_secret_prefix("AIzaSyDummyKey987654") == "AIzaS...54"
    assert mask_secret_prefix("short") == "***"

    with pytest.raises(SecretEncryptionError):
        decrypt_secret(token, env=env_b)

    with pytest.raises(SecretEncryptionError):
        encrypt_secret("AIzaSyDummyKey987654", env={})


@pytest.mark.asyncio
@respx.mock
async def test_encrypted_sqlite_provider_api_key_discovery_routing_and_update(
    tmp_path: Path,
    auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Provider API key stored encrypted in SQLite works with no GEMINI_API_KEY in env."""
    monkeypatch.setenv("SMART_ROUTER_API_KEY", "master-key-for-sqlite-encryption")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    secret_key = "AIzaSyEncryptedSQLiteTestKey42"

    app = create_app(
        settings=RuntimeSettings(
            models_config=str(tmp_path / "missing.yaml"),
            policies_config=str(tmp_path / "missing_p.yaml"),
            db_path=str(tmp_path / "encrypted_creds.db"),
        ),
        registry=ModelRegistryConfig(models=[]),
        policies=make_test_policies(),
        http_client=httpx.AsyncClient(),
    )

    discover_route = respx.get(
        "https://generativelanguage.googleapis.com/v1beta/openai/models"
    ).mock(
        return_value=httpx.Response(
            200,
            json={"data": [{"id": "models/gemini-3.8-flash", "owned_by": "google"}]},
        )
    )
    chat_route = respx.post(
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-enc-1",
                "object": "chat.completion",
                "model": "gemini-3.8-flash",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "OK desde SQLite cifrado"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
            },
        )
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Create gateway with plaintext api_key -> stored encrypted in SQLite
            r_create = await client.post(
                "/v1/router/providers",
                headers=auth_headers,
                json={
                    "provider_id": "gemini-vault",
                    "name": "Gemini Vault",
                    "adapter_type": "gemini",
                    "api_key": secret_key,
                },
            )
            assert r_create.status_code == 201
            created = r_create.json()
            assert created["auth_type"] == "bearer_encrypted"
            assert created["has_encrypted_secret"] is True
            assert created["auth_secret_prefix"] == "AIzaS...42"
            assert "auth_secret_enc" not in created
            assert secret_key not in r_create.text

            # 2. Listing providers never leaks plaintext or ciphertext
            r_list = await client.get("/v1/router/providers", headers=auth_headers)
            assert r_list.status_code == 200
            assert secret_key not in r_list.text
            listed = r_list.json()["providers"][0]
            assert listed["has_encrypted_secret"] is True
            assert listed["credential_configured"] is True
            assert listed["available_models_count"] == 1
            assert "auth_secret_enc" not in listed

            # 3. Discovery decrypts key and sends Authorization header
            r_disc = await client.get(
                "/v1/router/providers/gemini-vault/discover", headers=auth_headers
            )
            assert r_disc.status_code == 200
            assert discover_route.called
            assert (
                discover_route.calls.last.request.headers["authorization"] == f"Bearer {secret_key}"
            )

            # 4. Register gemini-3.8-flash and send routed chat completion
            r_reg = await client.post(
                "/v1/router/models",
                headers=auth_headers,
                json={"provider_id": "gemini-vault", "provider_model": "gemini-3.8-flash"},
            )
            assert r_reg.status_code == 201

            r_chat = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Di OK"}],
                },
            )
            assert r_chat.status_code == 200
            assert chat_route.called
            assert chat_route.calls.last.request.headers["authorization"] == f"Bearer {secret_key}"

            # 5. Updating gateway name without sending api_key preserves encrypted secret
            r_upd = await client.post(
                "/v1/router/providers",
                headers=auth_headers,
                json={
                    "provider_id": "gemini-vault",
                    "name": "Gemini Vault Renovado",
                    "adapter_type": "gemini",
                },
            )
            assert r_upd.status_code == 201
            updated = r_upd.json()
            assert updated["name"] == "Gemini Vault Renovado"
            assert updated["auth_type"] == "bearer_encrypted"
            assert updated["has_encrypted_secret"] is True
            assert updated["auth_secret_prefix"] == "AIzaS...42"

            # Verify discovery still authenticates cleanly after name-only update
            r_disc2 = await client.get(
                "/v1/router/providers/gemini-vault/discover", headers=auth_headers
            )
            assert r_disc2.status_code == 200
            assert (
                discover_route.calls.last.request.headers["authorization"] == f"Bearer {secret_key}"
            )

            # 6. Overwriting / rotating the API key updates SQLite & hot-reloads registered models
            rotated_key = "AIzaSyRotatedNewKey99"
            r_rot = await client.post(
                "/v1/router/providers",
                headers=auth_headers,
                json={
                    "provider_id": "gemini-vault",
                    "name": "Gemini Vault Renovado",
                    "adapter_type": "gemini",
                    "api_key": rotated_key,
                },
            )
            assert r_rot.status_code == 201
            rotated = r_rot.json()
            assert rotated["auth_secret_prefix"] == "AIzaS...99"
            assert rotated_key not in r_rot.text

            r_disc3 = await client.get(
                "/v1/router/providers/gemini-vault/discover", headers=auth_headers
            )
            assert r_disc3.status_code == 200
            assert (
                discover_route.calls.last.request.headers["authorization"]
                == f"Bearer {rotated_key}"
            )

            r_chat2 = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Di OK rotado"}],
                },
            )
            assert r_chat2.status_code == 200
            assert chat_route.calls.last.request.headers["authorization"] == f"Bearer {rotated_key}"


@pytest.mark.asyncio
@respx.mock
async def test_model_edit_unverified_breakdown_cloud_sse_probe_and_pricing_sync(
    tmp_path: Path,
    auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify unverified breakdown, full model edit, cloud SSE probe timing, and pricing sync."""
    monkeypatch.setenv("SMART_ROUTER_API_KEY", "master-key-pricing-probe-test")

    app = create_app(
        settings=RuntimeSettings(
            models_config=str(tmp_path / "missing.yaml"),
            policies_config=str(tmp_path / "missing_p.yaml"),
            db_path=str(tmp_path / "edit_probe_sync.db"),
        ),
        registry=ModelRegistryConfig(models=[]),
        policies=make_test_policies(),
        http_client=httpx.AsyncClient(),
    )

    # Mock SSE streaming response for cloud probe (Gemini OpenAI-compatible)
    sse_payload = (
        'data: {"id":"chatcmpl-sse-1","choices":[{"index":0,'
        '"delta":{"content":"{\\"status\\":\\"ok\\","},"finish_reason":null}]}\n\n'
        'data: {"id":"chatcmpl-sse-1","choices":[{"index":0,'
        '"delta":{"content":"\\"summary\\":\\"Enlace operativo y listo para tráfico.\\"}"},'
        '"finish_reason":"stop"}]}\n\n'
        'data: {"id":"chatcmpl-sse-1","choices":[],'
        '"usage":{"prompt_tokens":64,"completion_tokens":24}}\n\n'
        "data: [DONE]\n\n"
    )
    respx.post(
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    ).mock(
        return_value=httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_payload.encode("utf-8"),
        )
    )

    # Mock LiteLLM public reference pricing JSON
    pricing_url = (
        "https://raw.githubusercontent.com/BerriAI/litellm/main/"
        "model_prices_and_context_window.json"
    )
    pricing_route = respx.get(pricing_url).mock(
        return_value=httpx.Response(
            200,
            json={
                "gemini/gemini-3.8-flash": {
                    "input_cost_per_token": 0.00000015,
                    "output_cost_per_token": 0.00000060,
                    "max_input_tokens": 1000000,
                    "max_output_tokens": 8192,
                    "supports_function_calling": True,
                    "supports_vision": True,
                    "supports_response_schema": True,
                }
            },
        )
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Create Gemini gateway and register gemini-3.8-flash
            r_gw = await client.post(
                "/v1/router/providers",
                headers=auth_headers,
                json={
                    "provider_id": "gemini-main",
                    "name": "Gemini Main",
                    "adapter_type": "gemini",
                    "api_key": "AIzaSyProbeSyncKey1234",
                },
            )
            assert r_gw.status_code == 201

            r_reg = await client.post(
                "/v1/router/models",
                headers=auth_headers,
                json={"provider_id": "gemini-main", "provider_model": "gemini-3.8-flash"},
            )
            assert r_reg.status_code == 201
            mid = r_reg.json()["id"]

            # 2. Initially unverified on cost, capabilities, and performance
            d0 = (await client.get("/v1/router/models/detail", headers=auth_headers)).json()[
                "models"
            ][0]
            assert d0["has_unverified_data"] is True
            assert set(d0["unverified_fields"]) == {"cost", "capabilities", "performance"}
            assert "tarifa/coste" in d0["unverified_summary_es"]

            # 3. Cloud probe uses SSE streaming -> measures real decode tok/s and TTFT/base latency
            r_probe = await client.post(f"/v1/router/models/{mid}/probe", headers=auth_headers)
            assert r_probe.status_code == 200
            pdata = r_probe.json()
            assert pdata["ok"] is True
            assert pdata["ttft_ms"] is not None
            assert pdata["measured_decode_tps"] is not None
            assert pdata["measured_decode_tps"] > 0
            assert pdata["performance_calibrated"] is True

            # Performance is now measured; only cost + capabilities remain unverified
            d1 = (await client.get("/v1/router/models/detail", headers=auth_headers)).json()[
                "models"
            ][0]
            assert d1["perf_status"] == "measured"
            assert set(d1["unverified_fields"]) == {"cost", "capabilities"}

            # 4. Preview pricing sync (apply=False) populates cache without modifying model yet
            r_prev = await client.post(
                "/v1/router/models/sync-pricing",
                headers=auth_headers,
                json={"model_ids": [mid], "apply": False},
            )
            assert r_prev.status_code == 200
            prev = r_prev.json()
            assert prev["applied"] is False
            assert prev["used_cache"] is False
            assert prev["matched_count"] == 1
            assert prev["results"][0]["input_per_1m_tokens"] == pytest.approx(0.15)
            assert prev["results"][0]["output_per_1m_tokens"] == pytest.approx(0.60)
            assert prev["results"][0]["max_context_tokens"] == 1000000

            # 5. Simulate offline network error -> sync-pricing falls back to local cache!
            pricing_route.mock(side_effect=httpx.ConnectError("No internet"))
            r_apply = await client.post(
                "/v1/router/models/sync-pricing",
                headers=auth_headers,
                json={"apply": True},
            )
            assert r_apply.status_code == 200
            applied = r_apply.json()
            assert applied["applied"] is True
            assert applied["used_cache"] is True
            assert applied["warning"] is not None

            # Model is now 100% verified!
            d2 = (await client.get("/v1/router/models/detail", headers=auth_headers)).json()[
                "models"
            ][0]
            assert d2["has_unverified_data"] is False
            assert d2["unverified_fields"] == []
            assert d2["input_per_1m_tokens"] == pytest.approx(0.15)
            assert d2["output_per_1m_tokens"] == pytest.approx(0.60)
            assert d2["max_context_tokens"] == 1000000

            # 6. Manual edit can set 0/0 free-tier and keep cost explicitly verified
            r_edit = await client.patch(
                f"/v1/router/models/{mid}",
                headers=auth_headers,
                json={
                    "input_per_1m_tokens": 0.0,
                    "output_per_1m_tokens": 0.0,
                    "mark_cost_verified": True,
                    "pricing_source": "manual-free-tier",
                    "quality_default": 0.91,
                },
            )
            assert r_edit.status_code == 200
            edata = r_edit.json()
            assert edata["cost_status"] == "verified"
            assert edata["has_unverified_data"] is False
            assert edata["quality_default"] == pytest.approx(0.91)

            # 7. Dashboard UI exposes edit form, tariff column, and sync button
            ui_html = (await client.get("/ui")).text
            assert "editModelForm" in ui_html
            assert "syncPricingBtn" in ui_html
            assert "Tarifa (in / out)" in ui_html


@pytest.mark.asyncio
@respx.mock
async def test_pricing_sync_offline_without_cache_returns_503(
    tmp_path: Path,
    auth_headers: dict[str, str],
) -> None:
    """When offline with no cache snapshot, sync-pricing returns a clear HTTP 503 message."""
    app = create_app(
        settings=RuntimeSettings(
            models_config=str(tmp_path / "missing.yaml"),
            policies_config=str(tmp_path / "missing_p.yaml"),
            db_path=str(tmp_path / "offline_no_cache.db"),
        ),
        registry=ModelRegistryConfig(models=[]),
        policies=make_test_policies(),
        http_client=httpx.AsyncClient(),
    )
    pricing_url = (
        "https://raw.githubusercontent.com/BerriAI/litellm/main/"
        "model_prices_and_context_window.json"
    )
    respx.get(pricing_url).mock(side_effect=httpx.ConnectError("Offline"))

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            r = await client.post(
                "/v1/router/models/sync-pricing",
                headers=auth_headers,
                json={"apply": False},
            )
            assert r.status_code == 503
            assert "manualmente en Editar" in r.json()["detail"]

