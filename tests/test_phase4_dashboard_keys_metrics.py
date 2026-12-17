"""Phase 4 tests: SQLite multi-app API keys, dashboard UI, alerts, and Prometheus metrics."""

from __future__ import annotations

import httpx
import pytest
import respx


@pytest.mark.asyncio
@respx.mock
async def test_multi_app_sqlite_api_keys_lifecycle_and_rbac(
    router_client: tuple[httpx.AsyncClient, object],
    auth_headers: dict[str, str],
) -> None:
    """Admin creates SQLite client key; client uses it, cannot manage keys, and revoke works."""
    client, _app = router_client

    respx.post("http://ollama.local:11434/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "OK para market-advisor"},
                "done": True,
                "prompt_eval_count": 15,
                "eval_count": 6,
            },
        )
    )

    # 1. Admin creates a client key for market-advisor
    r_create = await client.post(
        "/v1/router/keys",
        headers=auth_headers,
        json={"app_name": "market-advisor", "role": "client"},
    )
    assert r_create.status_code == 201
    created = r_create.json()
    key_id = created["key_id"]
    client_token = created["api_key"]
    assert client_token.startswith("sr_")
    client_headers = {"Authorization": f"Bearer {client_token}"}

    # 2. Client key works on /v1/chat/completions and attributes usage to 'market-advisor'
    r_chat = await client.post(
        "/v1/chat/completions",
        headers=client_headers,
        json={"model": "auto-private", "messages": [{"role": "user", "content": "Hola"}]},
    )
    assert r_chat.status_code == 200
    did = r_chat.headers["X-SmartRouter-Decision-Id"]
    r_dec = await client.get(f"/v1/router/decisions/{did}", headers=client_headers)
    assert r_dec.status_code == 200
    assert r_dec.json()["app"] == "market-advisor"

    # 3. Client key is forbidden (403) from creating or listing keys
    assert (await client.get("/v1/router/keys", headers=client_headers)).status_code == 403
    assert (
        await client.post(
            "/v1/router/keys",
            headers=client_headers,
            json={"app_name": "rogue", "role": "admin"},
        )
    ).status_code == 403

    # 4. Admin lists keys (plaintext/hash never exposed) and revokes it
    r_list = await client.get("/v1/router/keys", headers=auth_headers)
    assert r_list.status_code == 200
    listed = r_list.json()["keys"][0]
    assert listed["key_id"] == key_id
    assert "api_key" not in listed
    assert "key_hash" not in listed
    assert listed["last_used_at"] is not None

    r_rev = await client.delete(f"/v1/router/keys/{key_id}", headers=auth_headers)
    assert r_rev.status_code == 200
    assert r_rev.json()["status"] == "revoked"

    # 5. Revoked key is immediately rejected with 401
    assert (await client.get("/v1/models", headers=client_headers)).status_code == 401


@pytest.mark.asyncio
async def test_dashboard_ui_alerts_models_detail_and_prometheus_metrics(
    router_client: tuple[httpx.AsyncClient, object],
    auth_headers: dict[str, str],
) -> None:
    """Verify /ui HTML, / redirect, /v1/router/alerts, /v1/router/models/detail, and /metrics."""
    client, _app = router_client

    r_root = await client.get("/", follow_redirects=False)
    assert r_root.status_code == 302
    assert r_root.headers["location"] == "/ui"

    r_ui = await client.get("/ui")
    assert r_ui.status_code == 200
    assert "text/html" in r_ui.headers["content-type"]
    assert "Smart Router LLM" in r_ui.text

    r_alerts = await client.get("/v1/router/alerts", headers=auth_headers)
    assert r_alerts.status_code == 200
    assert "alerts" in r_alerts.json()

    r_models = await client.get("/v1/router/models/detail", headers=auth_headers)
    assert r_models.status_code == 200
    assert r_models.json()["count"] == 3

    r_metrics = await client.get("/metrics", headers=auth_headers)
    assert r_metrics.status_code == 200
    assert "smart_router_requests_total" in r_metrics.text
    assert "smart_router_models_enabled 3" in r_metrics.text
