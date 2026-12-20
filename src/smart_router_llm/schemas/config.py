"""Configuration schemas for models.yaml, policies.yaml, and environment settings."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from smart_router_llm.schemas.routing import (
    ContentRetention,
    CostType,
    EstimateRange,
    Priority,
    PrivacyLevel,
    TaskType,
    VerificationStatus,
)


class AuthConfig(BaseModel):
    """Provider credential reference (env var or Fernet-encrypted SQLite ciphertext)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal[
        "none",
        "bearer_env",
        "anthropic_key_env",
        "header_env",
        "bearer_encrypted",
        "anthropic_key_encrypted",
        "header_encrypted",
    ] = "none"
    env_var: str | None = None
    header_name: str | None = None
    secret_enc: str | None = None

    @model_validator(mode="after")
    def _validate_auth(self) -> AuthConfig:
        if self.type in {"bearer_env", "anthropic_key_env", "header_env"} and not self.env_var:
            raise ValueError(f"auth.env_var is required when auth.type={self.type!r}")
        if (
            self.type in {"bearer_encrypted", "anthropic_key_encrypted", "header_encrypted"}
            and not self.secret_enc
        ):
            raise ValueError(f"auth.secret_enc is required when auth.type={self.type!r}")
        if self.type in {"header_env", "header_encrypted"} and not self.header_name:
            raise ValueError(f"auth.header_name is required when auth.type={self.type!r}")
        return self


class QuotaConfig(BaseModel):
    """Subscription quota definition."""

    model_config = ConfigDict(extra="forbid")

    unit: Literal["requests", "tokens"] = "requests"
    limit: int = Field(gt=0)
    reset_window: Literal["daily", "monthly", "rolling_hours"] = "daily"
    reset_hours: int | None = Field(default=None, gt=0)


class CostConfig(BaseModel):
    """Model cost declaration."""

    model_config = ConfigDict(extra="forbid")

    type: CostType
    currency: str = Field(default="EUR", min_length=3, max_length=3)
    input_per_1m_tokens: float = Field(default=0.0, ge=0.0)
    output_per_1m_tokens: float = Field(default=0.0, ge=0.0)
    marginal_cost_per_request: float = Field(default=0.0, ge=0.0)
    quota: QuotaConfig | None = None
    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED
    pricing_source: str | None = None
    pricing_updated_at: str | None = None


class PrivacyConfig(BaseModel):
    """Allowed data sensitivity levels for a model."""

    model_config = ConfigDict(extra="forbid")

    allowed_levels: list[PrivacyLevel] | None = None


class CapabilitiesConfig(BaseModel):
    """Declared technical capabilities of a model."""

    model_config = ConfigDict(extra="forbid")

    max_context_tokens: int = Field(gt=0)
    max_output_tokens: int = Field(default=4096, gt=0)
    json_mode: bool = False
    strict_json_schema: bool = False
    tool_calling: bool = False
    streaming: bool = True
    vision: bool = False
    strong_languages: list[str] = Field(default_factory=lambda: ["en"])
    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED


class PerformanceConfig(BaseModel):
    """Prefill, decode, base, and cold-load performance profile."""

    model_config = ConfigDict(extra="forbid")

    prefill_tokens_per_s: EstimateRange
    decode_tokens_per_s: EstimateRange
    base_latency_s: EstimateRange = Field(
        default_factory=lambda: EstimateRange(min=0.2, expected=0.5, max=1.5)
    )
    cold_load_s: EstimateRange = Field(
        default_factory=lambda: EstimateRange(min=0.0, expected=0.0, max=0.0)
    )
    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED


class QualityProfileConfig(BaseModel):
    """Expected quality scores (0..1), global and per task type."""

    model_config = ConfigDict(extra="forbid")

    default: float = Field(default=0.5, ge=0.0, le=1.0)
    by_task: dict[TaskType, float] = Field(default_factory=dict)
    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED

    @model_validator(mode="after")
    def _validate_scores(self) -> QualityProfileConfig:
        for task, score in self.by_task.items():
            if not (0.0 <= score <= 1.0):
                raise ValueError(f"Quality score for {task} must be within [0, 1]")
        return self

    def score_for(self, task_type: TaskType) -> float:
        """Return expected quality score for the given task type."""
        return self.by_task.get(task_type, self.default)


class LimitsConfig(BaseModel):
    """Concurrency, rate limits, and request timeout."""

    model_config = ConfigDict(extra="forbid")

    max_concurrency: int = Field(default=1, ge=1)
    requests_per_minute: int | None = Field(default=None, ge=1)
    tokens_per_minute: int | None = Field(default=None, ge=1)
    timeout_s: float = Field(default=120.0, gt=0.0)


class ModelHealthConfig(BaseModel):
    """Persisted operational health status updated by probes and permanent errors."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["unknown", "healthy", "degraded", "unavailable", "no_quota"] = "unknown"
    last_checked_at: str | None = None
    last_error: str | None = None
    last_http_status: int | None = None


_DEFAULT_PROVIDER_ENDPOINTS: dict[str, str] = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
}

_DEFAULT_PROVIDER_AUTH: dict[
    str, tuple[Literal["none", "bearer_env", "anthropic_key_env"], str | None]
] = {
    "ollama": ("none", None),
    "gemini": ("bearer_env", "GEMINI_API_KEY"),
    "openai": ("bearer_env", "OPENAI_API_KEY"),
    "anthropic": ("anthropic_key_env", "ANTHROPIC_API_KEY"),
}


class ModelEntry(BaseModel):
    """Single model definition in models.yaml."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=128)
    enabled: bool = True
    provider: Literal["ollama", "gemini", "openai", "openai_compatible", "anthropic"]
    provider_model: str = Field(min_length=1)
    model_name_status: VerificationStatus = VerificationStatus.UNVERIFIED
    endpoint: str | None = None
    auth: AuthConfig | None = None
    cost: CostConfig
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    capabilities: CapabilitiesConfig
    performance: PerformanceConfig
    quality_profile: QualityProfileConfig = Field(default_factory=QualityProfileConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    health: ModelHealthConfig = Field(default_factory=ModelHealthConfig)

    @model_validator(mode="after")
    def _apply_provider_and_privacy_defaults(self) -> ModelEntry:
        """Infer default endpoint/auth for known providers and enforce safe privacy defaults."""
        if not self.endpoint:
            if self.provider == "ollama":
                self.endpoint = os.environ.get("OLLAMA_BASE_URL", "http://ollama:11434")
            elif self.provider in _DEFAULT_PROVIDER_ENDPOINTS:
                self.endpoint = _DEFAULT_PROVIDER_ENDPOINTS[self.provider]
            else:
                raise ValueError(f"endpoint is required for provider={self.provider!r}")

        if self.auth is None:
            auth_type, env_var = _DEFAULT_PROVIDER_AUTH.get(self.provider, ("none", None))
            self.auth = AuthConfig(type=auth_type, env_var=env_var)

        if self.privacy.allowed_levels is None:
            if self.cost.type == CostType.FREE_LOCAL:
                self.privacy.allowed_levels = [
                    PrivacyLevel.PUBLIC,
                    PrivacyLevel.PRIVATE,
                    PrivacyLevel.RESTRICTED,
                ]
            else:
                self.privacy.allowed_levels = [PrivacyLevel.PUBLIC]
        return self

    @property
    def resolved_endpoint(self) -> str:
        """Return non-null endpoint after validation."""
        assert self.endpoint is not None
        return self.endpoint

    @property
    def resolved_auth(self) -> AuthConfig:
        """Return non-null auth config after validation."""
        assert self.auth is not None
        return self.auth

    @property
    def allowed_privacy_levels(self) -> set[PrivacyLevel]:
        """Return allowed privacy levels as a set."""
        return set(self.privacy.allowed_levels or [])

    @property
    def unverified_fields(self) -> list[str]:
        """Return component keys whose verification_status is still UNVERIFIED."""
        fields: list[str] = []
        if self.model_name_status == VerificationStatus.UNVERIFIED:
            fields.append("model_name")
        if self.cost.verification_status == VerificationStatus.UNVERIFIED:
            fields.append("cost")
        if self.capabilities.verification_status == VerificationStatus.UNVERIFIED:
            fields.append("capabilities")
        if self.performance.verification_status == VerificationStatus.UNVERIFIED:
            fields.append("performance")
        if self.quality_profile.verification_status == VerificationStatus.UNVERIFIED:
            fields.append("quality")
        return fields

    @property
    def has_unverified_data(self) -> bool:
        """Return True if any pricing, model name, capability, or perf data is unverified."""
        return bool(self.unverified_fields)


class ModelRegistryConfig(BaseModel):
    """Root schema for models.yaml."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    models: list[ModelEntry] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_ids(self) -> ModelRegistryConfig:
        seen: set[str] = set()
        for model in self.models:
            if model.id in seen:
                raise ValueError(f"Duplicate model id in registry: {model.id!r}")
            seen.add(model.id)
        return self

    def get_model(self, model_id: str) -> ModelEntry | None:
        """Look up a model by its registry id."""
        for model in self.models:
            if model.id == model_id:
                return model
        return None


class CurrencyConfig(BaseModel):
    """Base currency and conversion table."""

    model_config = ConfigDict(extra="forbid")

    base: str = "EUR"
    exchange_rates_to_base: dict[str, float] = Field(default_factory=lambda: {"EUR": 1.0})
    exchange_rates_status: VerificationStatus = VerificationStatus.UNVERIFIED

    def to_base(self, amount: float, currency: str) -> float:
        """Convert an amount from `currency` into base currency."""
        code = currency.upper()
        if code == self.base.upper():
            return amount
        if code not in self.exchange_rates_to_base:
            raise ValueError(f"Missing exchange rate for currency {code!r} -> {self.base!r}")
        return amount * self.exchange_rates_to_base[code]


class AliasRule(BaseModel):
    """Virtual model alias mapping (e.g. auto, auto-cheap, auto-private)."""

    model_config = ConfigDict(extra="forbid")

    priority: Priority = Priority.BALANCED
    privacy: PrivacyLevel = PrivacyLevel.PUBLIC
    description: str = ""


class ScoringWeights(BaseModel):
    """Weights for quality, cost, and speed components."""

    model_config = ConfigDict(extra="forbid")

    quality: float = Field(ge=0.0)
    cost: float = Field(ge=0.0)
    speed: float = Field(ge=0.0)

    def normalized(self) -> tuple[float, float, float]:
        """Return weights summing to 1.0."""
        total = self.quality + self.cost + self.speed
        if total <= 0:
            return (1 / 3, 1 / 3, 1 / 3)
        return (self.quality / total, self.cost / total, self.speed / total)


class HeuristicsConfig(BaseModel):
    """Deterministic analyzer and routing heuristic thresholds."""

    model_config = ConfigDict(extra="forbid")

    long_input_tokens_threshold: int = Field(default=4000, ge=100)
    soft_local_latency_limit_s: float = Field(default=180.0, gt=0.0)
    default_expected_output_tokens: dict[TaskType, int] = Field(
        default_factory=lambda: {
            TaskType.CLASSIFICATION: 64,
            TaskType.EXTRACTION: 512,
            TaskType.SUMMARIZATION: 400,
            TaskType.REASONING: 800,
            TaskType.CODE: 800,
            TaskType.WRITING: 900,
            TaskType.GENERAL: 512,
        }
    )


class EscalationConfig(BaseModel):
    """Escalation and fallback settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    max_escalations: int = Field(default=2, ge=0)
    # Always append the highest-ranked eligible free_local model as final fallback
    # when cloud candidates exhaust max_escalations (still honoring all hard rules).
    always_fallback_to_local: bool = True
    max_total_cost_multiplier: float = Field(default=3.0, ge=1.0)
    cascade_mode: bool = False
    retry_on: list[str] = Field(
        default_factory=lambda: [
            "provider_error",
            "timeout",
            "rate_limited",
            "invalid_json",
            "schema_violation",
            "empty_response",
            "client_validator_failed",
        ]
    )
    # Same-model retries with exponential backoff before falling back to the next candidate
    same_model_retries: int = Field(default=2, ge=0, le=5)
    backoff_base_s: float = Field(default=1.0, ge=0.0)
    backoff_max_s: float = Field(default=8.0, ge=0.0)
    retry_same_model_on_status: list[int] = Field(default_factory=lambda: [429, 503])
    # Max seconds to wait for a free local requests_per_minute slot before falling back
    rate_limit_max_wait_s: float = Field(default=5.0, ge=0.0)
    # In-memory circuit breaker for runtime 404/quota/transient failures
    circuit_breaker_enabled: bool = True
    transient_failure_threshold: int = Field(default=2, ge=1)
    transient_cooldown_s: float = Field(default=60.0, ge=0.0)
    quota_cooldown_s: float = Field(default=600.0, ge=0.0)


class BudgetLimits(BaseModel):
    """Daily/monthly budget thresholds."""

    model_config = ConfigDict(extra="forbid")

    daily_eur: float | None = Field(default=None, ge=0.0)
    monthly_eur: float | None = Field(default=None, ge=0.0)
    warn_at_ratio: float = Field(default=0.8, ge=0.0, le=1.0)
    hard_block: bool = True


class BudgetsConfig(BaseModel):
    """Global and per-app budgets."""

    model_config = ConfigDict(extra="forbid")

    global_budget: BudgetLimits = Field(default_factory=BudgetLimits, alias="global")
    by_app: dict[str, BudgetLimits] = Field(default_factory=dict)


class ConfirmationConfig(BaseModel):
    """Thresholds for confirm mode."""

    model_config = ConfigDict(extra="forbid")

    cost_threshold_eur: float = Field(default=0.05, ge=0.0)
    latency_threshold_s: float = Field(default=300.0, gt=0.0)
    pending_ttl_s: int = Field(default=3600, gt=0)
    batch_default_action: Literal["auto_approve_under_threshold", "queue_and_notify", "block"] = (
        "auto_approve_under_threshold"
    )


class TelemetryConfig(BaseModel):
    """Content retention policy for telemetry logs."""

    model_config = ConfigDict(extra="forbid")

    retention_by_privacy: dict[PrivacyLevel, ContentRetention] = Field(
        default_factory=lambda: {
            PrivacyLevel.PUBLIC: ContentRetention.HASH_ONLY,
            PrivacyLevel.PRIVATE: ContentRetention.HASH_ONLY,
            PrivacyLevel.RESTRICTED: ContentRetention.METADATA_ONLY,
        }
    )
    full_payload_ttl_days: int = Field(default=30, ge=1)
    include_response_metadata_by_default: bool = True

    def retention_for(self, privacy: PrivacyLevel) -> ContentRetention:
        """Return configured content retention mode for a privacy level."""
        default = (
            ContentRetention.METADATA_ONLY
            if privacy == PrivacyLevel.RESTRICTED
            else ContentRetention.HASH_ONLY
        )
        return self.retention_by_privacy.get(privacy, default)


class AppClientConfig(BaseModel):
    """Registered client application identity and API key reference."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=64)
    api_key_env: str = Field(min_length=1)
    default_privacy: PrivacyLevel = PrivacyLevel.PUBLIC
    default_priority: Priority = Priority.BALANCED
    include_response_metadata: bool = True


class QueueConfig(BaseModel):
    """Priority queue and local model grouping configuration."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    max_same_model_streak: int = Field(default=5, ge=1)
    max_queue_size: int = Field(default=200, ge=1)


class LearningConfig(BaseModel):
    """Configuration for active scorer type and offline calibration/training artifacts."""

    model_config = ConfigDict(extra="forbid")

    scorer_type: Literal["heuristic", "learned"] = "heuristic"
    artifact_path: str = "data/learned_scorer.json"
    blend_alpha: float = Field(default=0.65, ge=0.0, le=1.0)
    auto_load_calibrations: bool = True


class ShadowModeConfig(BaseModel):
    """Shadow mode configuration to evaluate a candidate policy without applying it."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    candidate_policy_name: str = "shadow-candidate"
    scorer_type: Literal["heuristic", "learned"] = "learned"
    artifact_path: str = "data/learned_scorer.json"
    blend_alpha: float = Field(default=0.65, ge=0.0, le=1.0)
    scoring_weights_override: dict[Priority, ScoringWeights] | None = None


class PoliciesConfig(BaseModel):
    """Root schema for policies.yaml."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_version: Literal[1] = 1
    currency: CurrencyConfig = Field(default_factory=CurrencyConfig)
    aliases: dict[str, AliasRule] = Field(
        default_factory=lambda: {
            "auto": AliasRule(priority=Priority.BALANCED, privacy=PrivacyLevel.PUBLIC),
            "auto-cheap": AliasRule(priority=Priority.COST, privacy=PrivacyLevel.PUBLIC),
            "auto-fast": AliasRule(priority=Priority.SPEED, privacy=PrivacyLevel.PUBLIC),
            "auto-best": AliasRule(priority=Priority.QUALITY, privacy=PrivacyLevel.PUBLIC),
            "auto-private": AliasRule(priority=Priority.BALANCED, privacy=PrivacyLevel.PRIVATE),
        }
    )
    scoring_weights: dict[Priority, ScoringWeights] = Field(
        default_factory=lambda: {
            Priority.BALANCED: ScoringWeights(quality=0.45, cost=0.30, speed=0.25),
            Priority.COST: ScoringWeights(quality=0.20, cost=0.65, speed=0.15),
            Priority.SPEED: ScoringWeights(quality=0.25, cost=0.15, speed=0.60),
            Priority.QUALITY: ScoringWeights(quality=0.70, cost=0.10, speed=0.20),
        }
    )
    heuristics: HeuristicsConfig = Field(default_factory=HeuristicsConfig)
    escalation: EscalationConfig = Field(default_factory=EscalationConfig)
    budgets: BudgetsConfig = Field(default_factory=BudgetsConfig)
    confirmation: ConfirmationConfig = Field(default_factory=ConfirmationConfig)
    queue: QueueConfig = Field(default_factory=QueueConfig)
    learning: LearningConfig = Field(default_factory=LearningConfig)
    shadow_mode: ShadowModeConfig = Field(default_factory=ShadowModeConfig)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)
    apps: list[AppClientConfig] = Field(default_factory=list)


class RuntimeSettings(BaseSettings):
    """Process environment settings."""

    model_config = SettingsConfigDict(
        env_prefix="SMART_ROUTER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "0.0.0.0"
    port: int = 8088
    log_level: str = "INFO"
    models_config: str = "config/models.yaml"
    policies_config: str = "config/policies.yaml"
    db_path: str = "data/smart_router.db"
    ollama_preload_on_startup: bool = False
    ollama_keep_alive: str | None = None
    ollama_keep_warm_interval_s: int = Field(default=0, ge=0)
