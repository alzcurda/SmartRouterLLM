"""Tests for SQLite-backed dynamic API Gateways, discovery, hot-reload, pull, and probe."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx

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
