"""Phase 2 tests: priority/model-affinity queue, confirm flow, batch estimate, usage, quotas."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
import respx

from smart_router_llm.dispatcher.queue import ModelAwareScheduler
from smart_router_llm.main import create_app
from smart_router_llm.schemas.config import (
    AuthConfig,
    CapabilitiesConfig,
    ConfirmationConfig,
    CostConfig,
    LimitsConfig,
    ModelEntry,
    ModelRegistryConfig,
    PerformanceConfig,
    PrivacyConfig,
    QualityProfileConfig,
    QueueConfig,
    QuotaConfig,
    RuntimeSettings,
)
from smart_router_llm.schemas.routing import (
    CostType,
    EstimateRange,
    PrivacyLevel,
    TrafficClass,
    VerificationStatus,
)
from tests.conftest import make_test_policies, make_test_registry


@pytest.mark.asyncio
async def test_scheduler_interactive_preempts_batch_and_groups_warm_ollama_model() -> None:
    """Interactive preempts batch; within batch, warm model is grouped before switching."""
    registry = make_test_registry()
    m4b = registry.get_model("ollama-4b")
    m9b = registry.get_model("ollama-9b")
    assert m4b is not None and m9b is not None

    scheduler = ModelAwareScheduler(QueueConfig(enabled=True, max_same_model_streak=5))
    execution_order: list[str] = []
    release_first = asyncio.Event()
    first_entered = asyncio.Event()

    async def _worker(label: str, model: ModelEntry, tc: TrafficClass, hold: bool = False) -> None:
        async with scheduler.acquire(model, traffic_class=tc, estimated_duration_s=1.0):
            execution_order.append(label)
            if hold:
                first_entered.set()
                await release_first.wait()
            await asyncio.sleep(0.01)

    # 1. Start job-1 on ollama-4b (warms ollama-4b) and hold slot
    t1 = asyncio.create_task(_worker("1:4b-hold", m4b, TrafficClass.BATCH, hold=True))
    await first_entered.wait()

    # 2. Enqueue: batch on 9b, then batch on 4b (warm!), then interactive on 9b
    t2 = asyncio.create_task(_worker("2:9b-batch", m9b, TrafficClass.BATCH))
    await asyncio.sleep(0.01)
    t3 = asyncio.create_task(_worker("3:4b-batch-warm", m4b, TrafficClass.BATCH))
    await asyncio.sleep(0.01)
    t4 = asyncio.create_task(_worker("4:9b-interactive", m9b, TrafficClass.INTERACTIVE))
    await asyncio.sleep(0.01)

    # Release first slot:
    # - 4:9b-interactive MUST run next (priority INTERACTIVE > BATCH)
    # - Now 9b is warm, so 2:9b-batch runs before 3:4b-batch-warm!
    release_first.set()
    await asyncio.gather(t1, t2, t3, t4)

    assert execution_order[0] == "1:4b-hold"
    assert execution_order[1] == "4:9b-interactive"
    assert execution_order[2] == "2:9b-batch"
    assert execution_order[3] == "3:4b-batch-warm"


@pytest.mark.asyncio
async def test_scheduler_groups_warm_model_and_prevents_starvation() -> None:
    """Within same priority tier, warm model runs ahead of cold model up to streak limit."""
    registry = make_test_registry()
    m4b = registry.get_model("ollama-4b")
    m9b = registry.get_model("ollama-9b")
    assert m4b is not None and m9b is not None

    scheduler = ModelAwareScheduler(QueueConfig(enabled=True, max_same_model_streak=2))
    order: list[str] = []
    release = asyncio.Event()
    entered = asyncio.Event()

    async def _run(label: str, model: ModelEntry, hold: bool = False) -> None:
        async with scheduler.acquire(model, traffic_class=TrafficClass.BATCH):
            order.append(label)
            if hold:
                entered.set()
                await release.wait()
            await asyncio.sleep(0.005)

    t1 = asyncio.create_task(_run("1:4b", m4b, hold=True))
    await entered.wait()
    t2 = asyncio.create_task(_run("2:9b-waiting", m9b))
    await asyncio.sleep(0.005)
    t3 = asyncio.create_task(_run("3:4b-grouped", m4b))
    await asyncio.sleep(0.005)
    t4 = asyncio.create_task(_run("4:4b-after-streak", m4b))
    await asyncio.sleep(0.005)

    release.set()
    await asyncio.gather(t1, t2, t3, t4)

    # Streak=1 on t1, so t3 (4b) groups ahead of t2 (9b), hitting streak=2;
    # then starvation guard switches to t2 (9b) before t4 (4b)!
    assert order == ["1:4b", "3:4b-grouped", "2:9b-waiting", "4:4b-after-streak"]


@pytest.mark.asyncio
async def test_scheduler_cancelled_waiter_does_not_leak_slot() -> None:
    """Cancelling a queued waiter must remove it cleanly and still let later jobs run."""
    registry = make_test_registry()
    m4b = registry.get_model("ollama-4b")
    assert m4b is not None

    scheduler = ModelAwareScheduler(QueueConfig(enabled=True))
    entered = asyncio.Event()
    release = asyncio.Event()
    ran: list[str] = []

    async def _hold() -> None:
        async with scheduler.acquire(m4b):
            ran.append("hold")
            entered.set()
            await release.wait()

    async def _wait(label: str) -> None:
        async with scheduler.acquire(m4b):
            ran.append(label)

    t1 = asyncio.create_task(_hold())
    await entered.wait()
    t2 = asyncio.create_task(_wait("cancelled"))
    await asyncio.sleep(0.01)
    t3 = asyncio.create_task(_wait("survivor"))
    await asyncio.sleep(0.01)

    t2.cancel()
    with pytest.raises(asyncio.CancelledError):
        await t2

    release.set()
    await asyncio.gather(t1, t3)
    assert ran == ["hold", "survivor"]
    assert scheduler.stats()["total_active"] == 0
    assert scheduler.stats()["total_queued"] == 0


@pytest.mark.asyncio
@respx.mock
async def test_confirm_mode_pauses_over_threshold_and_executes_on_approve(
    tmp_path: Path,
    auth_headers: dict[str, str],
) -> None:
    """mode='confirm' returns 202 when over threshold, then executes on POST /confirm/{id}."""
    policies = make_test_policies()
    policies.confirmation = ConfirmationConfig(
        cost_threshold_eur=0.000001,
        latency_threshold_s=0.1,
        pending_ttl_s=600,
        batch_default_action="auto_approve_under_threshold",
    )
    app = create_app(
        settings=RuntimeSettings(db_path=str(tmp_path / "confirm.db")),
        registry=make_test_registry(),
        policies=policies,
        http_client=httpx.AsyncClient(),
    )

    cloud_route = respx.post("https://gemini.example.test/v1beta/openai/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "gem-confirmed",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Aprobado!"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5},
            },
        )
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            r_pause = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={
                    "model": "auto-fast",
                    "messages": [{"role": "user", "content": "Evalúa este caso."}],
                    "smart_router": {"mode": "confirm"},
                },
            )
            assert r_pause.status_code == 202
            body = r_pause.json()
            assert body["status"] == "awaiting_confirmation"
            assert cloud_route.call_count == 0
            decision_id = body["decision_id"]

            # Approve
            r_ok = await client.post(
                f"/v1/router/confirm/{decision_id}",
                headers=auth_headers,
                json={"action": "approve"},
            )
            assert r_ok.status_code == 200
            assert r_ok.json()["choices"][0]["message"]["content"] == "Aprobado!"
            assert cloud_route.call_count == 1

            # Second confirmation attempt must return 409 Conflict
            r_dup = await client.post(
                f"/v1/router/confirm/{decision_id}",
                headers=auth_headers,
                json={"action": "approve"},
            )
            assert r_dup.status_code == 409


@pytest.mark.asyncio
@respx.mock
async def test_confirm_cancel_and_privacy_override_protection(
    tmp_path: Path,
    auth_headers: dict[str, str],
) -> None:
    """Cancelling marks cancelled; approving private request with cloud override returns 403."""
    policies = make_test_policies()
    policies.confirmation = ConfirmationConfig(
        cost_threshold_eur=0.0,
        latency_threshold_s=0.1,
        pending_ttl_s=600,
        batch_default_action="queue_and_notify",
    )
    app = create_app(
        settings=RuntimeSettings(db_path=str(tmp_path / "confirm2.db")),
        registry=make_test_registry(),
        policies=policies,
        http_client=httpx.AsyncClient(),
    )
    cloud_route = respx.post("https://gemini.example.test/v1beta/openai/chat/completions").mock(
        return_value=httpx.Response(200, json={})
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Pause and cancel
            r1 = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={
                    "model": "auto-private",
                    "messages": [{"role": "user", "content": "Secreto"}],
                    "smart_router": {"mode": "confirm"},
                },
            )
            assert r1.status_code == 202
            did1 = r1.json()["decision_id"]
            r_cancel = await client.post(
                f"/v1/router/confirm/{did1}",
                headers=auth_headers,
                json={"action": "cancel"},
            )
            assert r_cancel.status_code == 200
            assert r_cancel.json()["status"] == "cancelled"

            # 2. Pause private request, try to approve overriding to cloud -> 403!
            r2 = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={
                    "model": "auto-private",
                    "messages": [{"role": "user", "content": "Secreto 2"}],
                    "smart_router": {"mode": "confirm"},
                },
            )
            did2 = r2.json()["decision_id"]
            r_override = await client.post(
                f"/v1/router/confirm/{did2}",
                headers=auth_headers,
                json={"action": "approve", "model_id": "gemini-fast"},
            )
            assert r_override.status_code == 403
            assert cloud_route.call_count == 0


@pytest.mark.asyncio
async def test_batch_estimate_endpoint_aggregates_cost_and_latency(
    router_client: tuple[httpx.AsyncClient, object],
    auth_headers: dict[str, str],
) -> None:
    """POST /v1/router/estimate/batch returns aggregate budget preview for training/eval runs."""
    client, _app = router_client
    resp = await client.post(
        "/v1/router/estimate/batch",
        headers=auth_headers,
        json={
            "requests": [
                {"model": "auto", "messages": [{"role": "user", "content": "Clasifica A"}]},
                {"model": "auto", "messages": [{"role": "user", "content": "Clasifica B"}]},
                {
                    "model": "auto-private",
                    "messages": [{"role": "user", "content": "Extrae C"}],
                },
            ]
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_requests"] == 3
    assert data["unroutable_requests"] == 0
    assert data["recommended_plan_latency_s"]["expected"] > 0
    assert "Lote de 3 peticiones" in data["summary_es"]
    assert len(data["by_model"]) >= 2


@pytest.mark.asyncio
@respx.mock
async def test_subscription_quota_tracking_and_usage_endpoint(
    tmp_path: Path,
    auth_headers: dict[str, str],
) -> None:
    """A subscription_quota model with limit=1 runs once, then is excluded by quota rule."""
    quota_model = ModelEntry(
        id="quota-fast",
        enabled=True,
        provider="openai_compatible",
        provider_model="quota-model-v1",
        model_name_status=VerificationStatus.VERIFIED,
        endpoint="https://quota.example.test/v1",
        auth=AuthConfig(type="bearer_env", env_var="TEST_GEMINI_API_KEY"),
        cost=CostConfig(
            type=CostType.SUBSCRIPTION_QUOTA,
            currency="EUR",
            marginal_cost_per_request=0.0,
            quota=QuotaConfig(unit="requests", limit=1, reset_window="daily"),
            verification_status=VerificationStatus.VERIFIED,
        ),
        privacy=PrivacyConfig(allowed_levels=[PrivacyLevel.PUBLIC]),
        capabilities=CapabilitiesConfig(
            max_context_tokens=128000,
            max_output_tokens=4096,
            json_mode=True,
            strict_json_schema=True,
            tool_calling=True,
            streaming=True,
            strong_languages=["es", "en"],
            verification_status=VerificationStatus.VERIFIED,
        ),
        performance=PerformanceConfig(
            prefill_tokens_per_s=EstimateRange(min=3000.0, expected=6000.0, max=10000.0),
            decode_tokens_per_s=EstimateRange(min=100.0, expected=150.0, max=200.0),
            base_latency_s=EstimateRange(min=0.1, expected=0.2, max=0.5),
            cold_load_s=EstimateRange(min=0.0, expected=0.0, max=0.0),
            verification_status=VerificationStatus.VERIFIED,
        ),
        quality_profile=QualityProfileConfig(default=0.95),
        limits=LimitsConfig(max_concurrency=2, timeout_s=30.0),
    )
    base_reg = make_test_registry()
    reg = ModelRegistryConfig(models=[quota_model, *base_reg.models])

    app = create_app(
        settings=RuntimeSettings(db_path=str(tmp_path / "quota.db")),
        registry=reg,
        policies=make_test_policies(),
        http_client=httpx.AsyncClient(),
    )

    quota_route = respx.post("https://quota.example.test/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "q-1",
                "choices": [{"message": {"role": "assistant", "content": "Desde cuota"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            },
        )
    )
    gemini_route = respx.post("https://gemini.example.test/v1beta/openai/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "g-2",
                "choices": [{"message": {"role": "assistant", "content": "Desde gemini"}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
            },
        )
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1st request uses quota-fast (0 EUR, quality 0.95)
            r1 = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={"model": "auto-fast", "messages": [{"role": "user", "content": "Uno"}]},
            )
            assert r1.status_code == 200
            assert r1.headers["X-SmartRouter-Model"] == "quota-fast"
            assert quota_route.call_count == 1

            # 2nd request sees quota exhausted (1/1) -> falls back to gemini-fast
            r2 = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={"model": "auto-fast", "messages": [{"role": "user", "content": "Dos"}]},
            )
            assert r2.status_code == 200
            assert r2.headers["X-SmartRouter-Model"] == "gemini-fast"
            assert quota_route.call_count == 1
            assert gemini_route.call_count == 1

            # Usage summary reports both requests, spend, budgets, and exhausted quota
            r_usage = await client.get("/v1/router/usage?period=today", headers=auth_headers)
            assert r_usage.status_code == 200
            usage = r_usage.json()
            assert usage["totals"]["total_requests"] == 2
            assert usage["totals"]["total_cost_eur"] > 0
            assert len(usage["by_model"]) == 2
            assert usage["quotas"][0]["model_id"] == "quota-fast"
            assert usage["quotas"][0]["exhausted"] is True

            # Decision inspection & queue stats endpoints
            did = r2.headers["X-SmartRouter-Decision-Id"]
            r_dec = await client.get(f"/v1/router/decisions/{did}", headers=auth_headers)
            assert r_dec.status_code == 200
            assert any(rej["rule"] == "quota" for rej in r_dec.json()["rejected"])

            r_q = await client.get("/v1/router/queue", headers=auth_headers)
            assert r_q.status_code == 200
            assert r_q.json()["enabled"] is True


@pytest.mark.asyncio
@respx.mock
async def test_max_unknown_ratio_validator_escalates_on_excess_no_consta(
    router_client: tuple[httpx.AsyncClient, object],
    auth_headers: dict[str, str],
) -> None:
    """Excess 'no consta' / null fields triggers automatic escalation to next candidate."""
    client, _app = router_client

    respx.post("https://gemini.example.test/v1beta/openai/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "gem-empty",
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {"cliente": "no consta", "nif": "no consta", "importe": None}
                            ),
                        }
                    }
                ],
                "usage": {"prompt_tokens": 30, "completion_tokens": 20},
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
                        {"cliente": "Acme S.L.", "nif": "B12345678", "importe": 150.0}
                    ),
                },
                "done": True,
                "prompt_eval_count": 30,
                "eval_count": 20,
            },
        )
    )

    resp = await client.post(
        "/v1/chat/completions",
        headers=auth_headers,
        json={
            "model": "auto-fast",
            "messages": [{"role": "user", "content": "Extrae cliente, nif e importe."}],
            "response_format": {"type": "json_object"},
            "smart_router": {
                "validation": {
                    "require_valid_json": True,
                    "max_unknown_ratio": 0.4,
                }
            },
        },
    )
    assert resp.status_code == 200
    assert resp.headers["X-SmartRouter-Escalations"] == "1"
    assert json.loads(resp.json()["choices"][0]["message"]["content"])["cliente"] == "Acme S.L."
