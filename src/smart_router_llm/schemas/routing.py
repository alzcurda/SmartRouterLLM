"""Domain schemas for routing metadata, signals, estimates, and decisions."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PrivacyLevel(StrEnum):
    """Data sensitivity classification for a request."""

    PUBLIC = "public"
    PRIVATE = "private"
    RESTRICTED = "restricted"


class Priority(StrEnum):
    """Optimization preference for candidate scoring."""

    COST = "cost"
    SPEED = "speed"
    QUALITY = "quality"
    BALANCED = "balanced"


class TaskType(StrEnum):
    """High-level task classification."""

    EXTRACTION = "extraction"
    SUMMARIZATION = "summarization"
    REASONING = "reasoning"
    WRITING = "writing"
    CODE = "code"
    CLASSIFICATION = "classification"
    GENERAL = "general"


class RoutingMode(StrEnum):
    """Execution mode requested by the client."""

    AUTO = "auto"
    ESTIMATE = "estimate"
    CONFIRM = "confirm"


class TrafficClass(StrEnum):
    """Queue priority class: interactive preempts normal and batch."""

    INTERACTIVE = "interactive"
    NORMAL = "normal"
    BATCH = "batch"


class ContentRetention(StrEnum):
    """Telemetry payload retention mode."""

    FULL = "full"
    HASH_ONLY = "hash_only"
    METADATA_ONLY = "metadata_only"


class CostType(StrEnum):
    """Billing model of a registered LLM."""

    FREE_LOCAL = "free_local"
    PER_TOKEN = "per_token"
    SUBSCRIPTION_QUOTA = "subscription_quota"


class VerificationStatus(StrEnum):
    """Confidence/provenance status of performance, pricing, or model metadata."""

    VERIFIED = "verified"
    MEASURED = "measured"
    CALIBRATED = "calibrated"
    MANUAL = "manual"
    UNVERIFIED = "unverified"


class EstimateRange(BaseModel):
    """Numeric range expressing uncertainty [min, expected, max]."""

    model_config = ConfigDict(extra="forbid")

    min: float = Field(ge=0.0)
    expected: float = Field(ge=0.0)
    max: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _validate_order(self) -> EstimateRange:
        if not (self.min <= self.expected <= self.max):
            raise ValueError("Range must satisfy min <= expected <= max")
        return self


class LiteralEvidenceRule(BaseModel):
    """Declarative rule checking that cited evidence appears verbatim in input text."""

    model_config = ConfigDict(extra="forbid")

    field_path: str = Field(min_length=1)
    min_match_ratio: float = Field(default=0.9, ge=0.0, le=1.0)


class ValidationRules(BaseModel):
    """Optional client-supplied response validation constraints."""

    model_config = ConfigDict(extra="forbid")

    require_non_empty: bool = True
    min_chars: int = Field(default=0, ge=0)
    require_valid_json: bool = False
    json_schema: dict[str, Any] | None = None
    verify_literal_evidence: LiteralEvidenceRule | None = None
    max_unknown_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    unknown_markers: list[str] = Field(
        default_factory=lambda: ["no consta", "n/a", "desconocido", "unknown", "null", ""]
    )


class RoutingMetadata(BaseModel):
    """Optional per-request routing metadata from body or X-SmartRouter-* headers."""

    model_config = ConfigDict(extra="forbid")

    app: str | None = Field(default=None, min_length=1, max_length=64)
    tag: str | None = Field(default=None, max_length=128)
    privacy: PrivacyLevel | None = None
    priority: Priority | None = None
    task_type: TaskType | None = None
    mode: RoutingMode = RoutingMode.AUTO
    traffic_class: TrafficClass = TrafficClass.NORMAL
    max_cost_eur: float | None = Field(default=None, ge=0.0)
    max_latency_s: float | None = Field(default=None, gt=0.0)
    min_quality: float | None = Field(default=None, ge=0.0, le=1.0)
    allow_escalation: bool = True
    expected_output_tokens: int | None = Field(default=None, ge=1)
    validation: ValidationRules | None = None


class RequestSignals(BaseModel):
    """Computed request features produced by RequestAnalyzer."""

    model_config = ConfigDict(extra="forbid")

    input_chars: int = Field(ge=0)
    input_tokens_estimate: EstimateRange
    output_tokens_estimate: EstimateRange
    message_count: int = Field(ge=1)
    inferred_task_type: TaskType
    requires_json_mode: bool = False
    requires_strict_json_schema: bool = False
    requires_tool_calling: bool = False
    requires_streaming: bool = False
    requires_vision: bool = False
    has_code_blocks: bool = False
    has_tables: bool = False
    detected_language: str = "unknown"
    complexity_score: float = Field(ge=0.0, le=1.0)


class LatencyBreakdown(BaseModel):
    """Component-level latency breakdown (critical for CPU-bound local models)."""

    model_config = ConfigDict(extra="forbid")

    cold_load: EstimateRange
    prefill: EstimateRange
    decode: EstimateRange
    base: EstimateRange
    queue_wait: EstimateRange = Field(
        default_factory=lambda: EstimateRange(min=0.0, expected=0.0, max=0.0)
    )


class CandidateEstimate(BaseModel):
    """Scored eligible candidate model with cost/latency ranges and rationale."""

    model_config = ConfigDict(extra="forbid")

    model_id: str
    provider: str
    cost_type: CostType
    estimated_cost_eur: EstimateRange
    estimated_latency_s: EstimateRange
    latency_breakdown_s: LatencyBreakdown
    expected_quality: float = Field(ge=0.0, le=1.0)
    score: float = Field(ge=0.0, le=1.0)
    reason: str
    contains_unverified_assumptions: bool = False


class RejectedCandidate(BaseModel):
    """Model excluded by a hard rule before scoring."""

    model_config = ConfigDict(extra="forbid")

    model_id: str
    rule: str
    reason: str


class RoutingPlan(BaseModel):
    """Output of PolicyEngine: ordered candidates, rejections, and resolved controls."""

    model_config = ConfigDict(extra="forbid")

    requested_model: str
    resolved_app: str
    resolved_privacy: PrivacyLevel
    resolved_priority: Priority
    resolved_task_type: TaskType
    is_passthrough: bool = False
    signals: RequestSignals
    candidates: list[CandidateEstimate]
    rejected: list[RejectedCandidate]
    summary_es: str
