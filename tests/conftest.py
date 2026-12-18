"""Shared pytest fixtures for Smart Router LLM unit and integration tests."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from smart_router_llm.main import create_app
from smart_router_llm.schemas.config import (
    AppClientConfig,
    AuthConfig,
    BudgetLimits,
    BudgetsConfig,
    CapabilitiesConfig,
    CostConfig,
    CurrencyConfig,
    EscalationConfig,
    LimitsConfig,
    ModelEntry,
    ModelRegistryConfig,
    PerformanceConfig,
    PoliciesConfig,
    PrivacyConfig,
    QualityProfileConfig,
    RuntimeSettings,
)
from smart_router_llm.schemas.routing import (
    CostType,
    EstimateRange,
    PrivacyLevel,
    TaskType,
    VerificationStatus,
)


def make_test_registry() -> ModelRegistryConfig:
    """Build a deterministic 3-model test registry (2 local Ollama + 1 cloud Gemini)."""
    return ModelRegistryConfig(
        models=[
            ModelEntry(
                id="ollama-4b",
                enabled=True,
                provider="ollama",
                provider_model="qwen2.5:3b",
                model_name_status=VerificationStatus.VERIFIED,
                endpoint="http://ollama.local:11434",
                auth=AuthConfig(type="none"),
                cost=CostConfig(
                    type=CostType.FREE_LOCAL,
                    currency="EUR",
                    verification_status=VerificationStatus.VERIFIED,
                ),
                privacy=PrivacyConfig(
                    allowed_levels=[
                        PrivacyLevel.PUBLIC,
                        PrivacyLevel.PRIVATE,
                        PrivacyLevel.RESTRICTED,
                    ]
                ),
                capabilities=CapabilitiesConfig(
                    max_context_tokens=32768,
                    max_output_tokens=4096,
                    json_mode=True,
                    strict_json_schema=True,
                    tool_calling=True,
                    streaming=True,
                    vision=False,
                    strong_languages=["es", "en"],
                    verification_status=VerificationStatus.VERIFIED,
                ),
                performance=PerformanceConfig(
                    prefill_tokens_per_s=EstimateRange(min=10.0, expected=15.0, max=20.0),
                    decode_tokens_per_s=EstimateRange(min=5.0, expected=8.0, max=12.0),
                    base_latency_s=EstimateRange(min=0.2, expected=0.4, max=0.8),
                    cold_load_s=EstimateRange(min=2.0, expected=5.0, max=10.0),
                    verification_status=VerificationStatus.MEASURED,
                ),
                quality_profile=QualityProfileConfig(
                    default=0.55,
                    by_task={TaskType.CLASSIFICATION: 0.70, TaskType.EXTRACTION: 0.55},
                    verification_status=VerificationStatus.MANUAL,
                ),
                limits=LimitsConfig(max_concurrency=1, timeout_s=600.0),
            ),
            ModelEntry(
                id="ollama-9b",
                enabled=True,
                provider="ollama",
                provider_model="qwen3:8b",
                model_name_status=VerificationStatus.VERIFIED,
                endpoint="http://ollama.local:11434",
                auth=AuthConfig(type="none"),
                cost=CostConfig(
                    type=CostType.FREE_LOCAL,
                    currency="EUR",
                    verification_status=VerificationStatus.VERIFIED,
                ),
                privacy=PrivacyConfig(
                    allowed_levels=[
                        PrivacyLevel.PUBLIC,
                        PrivacyLevel.PRIVATE,
                        PrivacyLevel.RESTRICTED,
                    ]
                ),
                capabilities=CapabilitiesConfig(
                    max_context_tokens=32768,
                    max_output_tokens=4096,
                    json_mode=True,
                    strict_json_schema=True,
                    tool_calling=True,
                    streaming=True,
                    vision=False,
                    strong_languages=["es", "en"],
                    verification_status=VerificationStatus.VERIFIED,
                ),
                performance=PerformanceConfig(
                    prefill_tokens_per_s=EstimateRange(min=4.0, expected=6.0, max=9.0),
                    decode_tokens_per_s=EstimateRange(min=2.0, expected=3.5, max=5.0),
                    base_latency_s=EstimateRange(min=0.3, expected=0.6, max=1.2),
                    cold_load_s=EstimateRange(min=6.0, expected=12.0, max=20.0),
                    verification_status=VerificationStatus.MEASURED,
                ),
                quality_profile=QualityProfileConfig(
                    default=0.72,
                    by_task={TaskType.EXTRACTION: 0.75, TaskType.REASONING: 0.70},
                    verification_status=VerificationStatus.MANUAL,
                ),
                limits=LimitsConfig(max_concurrency=1, timeout_s=1200.0),
            ),
            ModelEntry(
                id="gemini-fast",
                enabled=True,
                provider="openai_compatible",
                provider_model="gemini-test-model",
                model_name_status=VerificationStatus.VERIFIED,
                endpoint="https://gemini.example.test/v1beta/openai",
                auth=AuthConfig(type="bearer_env", env_var="TEST_GEMINI_API_KEY"),
                cost=CostConfig(
                    type=CostType.PER_TOKEN,
                    currency="EUR",
                    input_per_1m_tokens=0.50,
                    output_per_1m_tokens=1.50,
                    verification_status=VerificationStatus.VERIFIED,
                ),
                privacy=PrivacyConfig(allowed_levels=[PrivacyLevel.PUBLIC]),
                capabilities=CapabilitiesConfig(
                    max_context_tokens=1000000,
                    max_output_tokens=8192,
                    json_mode=True,
                    strict_json_schema=True,
                    tool_calling=True,
                    streaming=True,
                    vision=True,
                    strong_languages=["es", "en"],
                    verification_status=VerificationStatus.VERIFIED,
                ),
                performance=PerformanceConfig(
                    prefill_tokens_per_s=EstimateRange(min=2000.0, expected=5000.0, max=10000.0),
                    decode_tokens_per_s=EstimateRange(min=80.0, expected=120.0, max=180.0),
                    base_latency_s=EstimateRange(min=0.3, expected=0.8, max=1.5),
                    cold_load_s=EstimateRange(min=0.0, expected=0.0, max=0.0),
                    verification_status=VerificationStatus.VERIFIED,
                ),
                quality_profile=QualityProfileConfig(
                    default=0.88,
                    by_task={
                        TaskType.EXTRACTION: 0.90,
                        TaskType.REASONING: 0.88,
                        TaskType.CODE: 0.87,
                    },
                    verification_status=VerificationStatus.MANUAL,
                ),
                limits=LimitsConfig(max_concurrency=5, timeout_s=60.0),
            ),
        ]
    )


def make_test_policies(*, daily_eur: float = 5.0, monthly_eur: float = 50.0) -> PoliciesConfig:
    """Build deterministic test policies with a configured test app API key."""
    return PoliciesConfig(
        currency=CurrencyConfig(base="EUR", exchange_rates_to_base={"EUR": 1.0, "USD": 0.92}),
        # Zero backoff keeps same-model retry tests fast and deterministic
        escalation=EscalationConfig(backoff_base_s=0.0),
        budgets=BudgetsConfig(
            **{
                "global": BudgetLimits(
                    daily_eur=daily_eur, monthly_eur=monthly_eur, hard_block=True
                ),
                "by_app": {
                    "test-app": BudgetLimits(
                        daily_eur=daily_eur, monthly_eur=monthly_eur, hard_block=True
                    )
                },
            }
        ),
        apps=[
            AppClientConfig(
                name="test-app",
                api_key_env="TEST_ROUTER_API_KEY",
                include_response_metadata=True,
            )
        ],
    )


@pytest.fixture
def auth_headers(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Configure test API keys in environment and return Bearer header."""
    monkeypatch.setenv("TEST_ROUTER_API_KEY", "sr-test-secret-token")
    monkeypatch.setenv("TEST_GEMINI_API_KEY", "gemini-fake-key")
    return {"Authorization": "Bearer sr-test-secret-token"}


@pytest.fixture
async def router_client(
    tmp_path: Path, auth_headers: dict[str, str]
) -> AsyncIterator[tuple[httpx.AsyncClient, object]]:
    """Create a live ASGI test client backed by a fresh temp SQLite database."""
    del auth_headers
    db_file = tmp_path / "router_test.db"
    settings = RuntimeSettings(db_path=str(db_file))
    provider_http = httpx.AsyncClient()
    app = create_app(
        settings=settings,
        registry=make_test_registry(),
        policies=make_test_policies(),
        http_client=provider_http,
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client, app
    await provider_http.aclose()
