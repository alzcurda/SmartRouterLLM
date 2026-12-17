"""Phase 3 tests: feedback, export, calibration, learned classifier, shadow mode, golden eval."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx

from smart_router_llm.learning.classifier import (
    LearnedRoutingArtifact,
    train_routing_artifact,
)
from smart_router_llm.learning.golden_eval import (
    evaluate_case_output,
    load_golden_set,
    run_golden_evaluation,
)
from smart_router_llm.main import create_app
from smart_router_llm.policy.learned_scorer import LearnedScorer
from smart_router_llm.schemas.config import (
    LearningConfig,
    RuntimeSettings,
    ScoringWeights,
    ShadowModeConfig,
)
from smart_router_llm.schemas.routing import Priority, VerificationStatus
from tests.conftest import make_test_policies, make_test_registry


@pytest.mark.asyncio
@respx.mock
async def test_feedback_export_calibration_and_train_pipeline(
    tmp_path: Path,
    auth_headers: dict[str, str],
) -> None:
    """Full loop: execute -> label feedback -> export JSONL -> calibrate -> train LearnedScorer."""
    artifact_path = tmp_path / "learned_scorer.json"
    policies = make_test_policies()
    policies.learning = LearningConfig(
        scorer_type="heuristic",
        artifact_path=str(artifact_path),
    )
    registry = make_test_registry()
    app = create_app(
        settings=RuntimeSettings(db_path=str(tmp_path / "phase3.db")),
        registry=registry,
        policies=policies,
        http_client=httpx.AsyncClient(),
    )

    respx.post("http://ollama.local:11434/api/chat").mock(
        return_value=httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "Respuesta local calibrable"},
                "done": True,
                "prompt_eval_count": 100,
                "eval_count": 20,
                "load_duration": 2_000_000_000,
                "prompt_eval_duration": 2_000_000_000,  # 50 tok/s
                "eval_duration": 2_000_000_000,  # 10 tok/s
                "total_duration": 6_000_000_000,
            },
        )
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            decision_ids: list[str] = []
            for idx in range(4):
                resp = await client.post(
                    "/v1/chat/completions",
                    headers=auth_headers,
                    json={
                        "model": "auto-private",
                        "messages": [{"role": "user", "content": f"Pregunta privada #{idx}"}],
                    },
                )
                assert resp.status_code == 200
                did = resp.headers["X-SmartRouter-Decision-Id"]
                decision_ids.append(did)

                # Label alternating verdicts so classifier sees positive and negative examples
                fb = await client.post(
                    f"/v1/router/decisions/{did}/feedback",
                    headers=auth_headers,
                    json={
                        "verdict": "good" if idx < 3 else "bad",
                        "source": "human",
                        "notes": f"Revisión #{idx}",
                    },
                )
                assert fb.status_code == 201

            # List decisions
            r_list = await client.get("/v1/router/decisions?limit=10", headers=auth_headers)
            assert r_list.status_code == 200
            assert r_list.json()["count"] == 4

            # Export JSONL
            r_exp = await client.get("/v1/router/export?format=jsonl", headers=auth_headers)
            assert r_exp.status_code == 200
            exported_lines = [json.loads(ln) for ln in r_exp.text.strip().splitlines()]
            assert len(exported_lines) == 4
            assert len(exported_lines[0]["feedback"]) == 1
            # Privacy check: export never includes raw prompt text
            assert "prompt_payload_json" not in exported_lines[0]

            # Calibrate from real Ollama timings + feedback
            r_cal = await client.post(
                "/v1/router/calibrate",
                headers=auth_headers,
                json={"min_samples": 1, "apply_live": True, "persist": True},
            )
            assert r_cal.status_code == 200
            cal_body = r_cal.json()
            assert cal_body["models_calibrated"] >= 1
            # Verify measured prefill (~50 tok/s) and decode (~10 tok/s) applied live
            winner_model_id = exported_lines[0]["selected_model"]
            model_obj = registry.get_model(winner_model_id)
            assert model_obj is not None
            assert model_obj.performance.verification_status == VerificationStatus.MEASURED
            assert model_obj.performance.prefill_tokens_per_s.expected == pytest.approx(
                50.0, rel=0.1
            )
            assert model_obj.performance.decode_tokens_per_s.expected == pytest.approx(
                10.0, rel=0.1
            )
            assert model_obj.quality_profile.verification_status == VerificationStatus.CALIBRATED

            # Train lightweight logistic classifier and persist JSON artifact
            r_train = await client.post(
                "/v1/router/train",
                headers=auth_headers,
                json={"min_samples_per_model": 3, "save_artifact": True},
            )
            assert r_train.status_code == 200
            train_data = r_train.json()
            assert train_data["models_trained"] == 1
            assert artifact_path.exists()

            loaded = LearnedRoutingArtifact.load(artifact_path)
            assert winner_model_id in loaded.models


@pytest.mark.asyncio
@respx.mock
async def test_shadow_mode_evaluates_candidate_without_affecting_production(
    tmp_path: Path,
    auth_headers: dict[str, str],
) -> None:
    """Shadow mode logs disagreements and cost delta without altering production model."""
    policies = make_test_policies()
    # Candidate shadow policy heavily prioritizes cost -> prefers free local over Gemini!
    policies.shadow_mode = ShadowModeConfig(
        enabled=True,
        candidate_policy_name="cost-heavy-shadow",
        scorer_type="heuristic",
        scoring_weights_override={
            Priority.SPEED: ScoringWeights(quality=0.05, cost=0.90, speed=0.05),
        },
    )
    app = create_app(
        settings=RuntimeSettings(db_path=str(tmp_path / "shadow.db")),
        registry=make_test_registry(),
        policies=policies,
        http_client=httpx.AsyncClient(),
    )

    respx.post("https://gemini.example.test/v1beta/openai/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "gem-prod",
                "choices": [{"message": {"role": "assistant", "content": "OK prod"}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            },
        )
    )

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={
                    "model": "auto-fast",
                    "messages": [{"role": "user", "content": "Responde rápido"}],
                },
            )
            assert resp.status_code == 200
            # Production still selected gemini-fast!
            assert resp.headers["X-SmartRouter-Model"] == "gemini-fast"

            r_shadow = await client.get(
                "/v1/router/shadow/summary?candidate_policy=cost-heavy-shadow",
                headers=auth_headers,
            )
            assert r_shadow.status_code == 200
            summary = r_shadow.json()
            assert summary["shadow_enabled"] is True
            assert summary["total_evaluated"] == 1
            assert summary["disagreed"] == 1
            assert summary["est_cost_delta_eur"] <= 0.0
            assert summary["transitions"][0]["prod_model"] == "gemini-fast"
            assert summary["transitions"][0]["shadow_model"] in {"ollama-4b", "ollama-9b"}


def test_learned_classifier_trains_and_learned_scorer_degrades_gracefully() -> None:
    """Logistic classifier learns failure patterns and LearnedScorer falls back if untrained."""
    rows = []
    # Simulate ollama-4b succeeding on simple classification and failing on complex code
    for _ in range(6):
        rows.append(
            {
                "task_type": "classification",
                "selected_model": "ollama-4b",
                "signals": {
                    "input_tokens_estimate": {"expected": 40.0},
                    "output_tokens_estimate": {"expected": 20.0},
                    "complexity_score": 0.25,
                    "requires_json_mode": False,
                    "requires_strict_json_schema": False,
                    "requires_tool_calling": False,
                    "has_code_blocks": False,
                    "has_tables": False,
                    "message_count": 1,
                },
                "attempts": [{"model_id": "ollama-4b", "status": "succeeded"}],
                "feedback": [{"verdict": "good"}],
            }
        )
        rows.append(
            {
                "task_type": "code",
                "selected_model": "gemini-fast",
                "signals": {
                    "input_tokens_estimate": {"expected": 5000.0},
                    "output_tokens_estimate": {"expected": 800.0},
                    "complexity_score": 0.90,
                    "requires_json_mode": True,
                    "requires_strict_json_schema": True,
                    "requires_tool_calling": True,
                    "has_code_blocks": True,
                    "has_tables": True,
                    "message_count": 5,
                },
                "attempts": [
                    {"model_id": "ollama-4b", "status": "validation_failed"},
                    {"model_id": "gemini-fast", "status": "succeeded"},
                ],
                "feedback": [],
            }
        )

    artifact = train_routing_artifact(rows, min_samples_per_model=3)
    assert "ollama-4b" in artifact.models
    assert artifact.models["ollama-4b"].train_accuracy >= 0.95

    # Graceful degradation when artifact is None
    scorer = LearnedScorer(make_test_policies(), artifact=None)
    assert scorer.score([], signals=None, priority=Priority.BALANCED, task_type=None) == []  # type: ignore[arg-type]


@respx.mock
def test_golden_eval_respects_budget_confirmation_gate() -> None:
    """run_golden_evaluation must NOT call /v1/chat/completions if user rejects budget."""
    cases = load_golden_set("config/golden_set.example.jsonl")
    assert len(cases) == 3

    est_route = respx.post("http://router.test/v1/router/estimate/batch").mock(
        return_value=httpx.Response(
            200,
            json={
                "total_requests": 3,
                "summary_es": "Lote de 3 peticiones: coste estimado ~0.0010–0.0020 EUR.",
                "by_model": [],
            },
        )
    )
    chat_route = respx.post("http://router.test/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            headers={"X-SmartRouter-Decision-Id": "dec-1"},
            json={
                "model": "gemini-3.8-flash",
                "choices": [{"message": {"content": "positivo"}}],
                "smart_router": {
                    "selected_model": "gemini-3.8-flash",
                    "cost_eur": 0.0002,
                    "latency_ms": 500,
                    "escalations": 0,
                },
            },
        )
    )
    fb_route = respx.post("http://router.test/v1/router/decisions/dec-1/feedback").mock(
        return_value=httpx.Response(201, json={"label_id": "lbl-1"})
    )

    with httpx.Client() as client:
        # 1. User declines confirmation -> 0 completion calls!
        cancelled = run_golden_evaluation(
            client,
            "http://router.test",
            "fake-key",
            cases,
            confirm_fn=lambda _est: False,
        )
        assert cancelled["status"] == "cancelled_by_user"
        assert est_route.call_count == 1
        assert chat_route.call_count == 0

        # 2. User confirms single case -> runs and records golden_eval feedback
        ok_report = run_golden_evaluation(
            client,
            "http://router.test",
            "fake-key",
            cases[:1],
            confirm_fn=lambda _est: True,
        )
        assert ok_report["status"] == "completed"
        assert ok_report["passed_cases"] == 1
        assert ok_report["pass_rate"] == 1.0
        assert chat_route.call_count == 1
        assert fb_route.call_count == 1

    # Unit check on evaluator assertions
    ok, _ = evaluate_case_output('{"empresa": "Acme", "importe": 10}', cases[1].expected)
    assert ok is True
    bad, _ = evaluate_case_output('{"empresa": "Acme"}', cases[1].expected)
    assert bad is False
