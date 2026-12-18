"""OpenAI-compatible and Smart Router LLM HTTP routes (Phases 1 & 2)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    StreamingResponse,
)
from pydantic import BaseModel, ConfigDict, Field

from smart_router_llm.api.auth import (
    AuthenticatedApp,
    generate_api_key,
    require_admin_app,
    require_authenticated_app,
)
from smart_router_llm.config.catalog import (
    AdapterType,
    DynamicCatalogManager,
    list_safe_env_credentials,
)
from smart_router_llm.config.pricing_sync import PricingCatalogUnavailableError
from smart_router_llm.dispatcher.executor import RequestDispatcher, RoutingExecutionError
from smart_router_llm.dispatcher.health import ModelHealthTracker
from smart_router_llm.dispatcher.queue import ModelAwareScheduler
from smart_router_llm.learning.calibrator import EmpiricalCalibrator
from smart_router_llm.learning.classifier import train_routing_artifact
from smart_router_llm.ledger.budget import BudgetLedger
from smart_router_llm.ledger.quota import QuotaTracker
from smart_router_llm.policy.engine import PolicyEngine
from smart_router_llm.policy.shadow import ShadowEvaluator
from smart_router_llm.providers.base import ProviderError
from smart_router_llm.providers.registry import ProviderRegistry
from smart_router_llm.schemas.config import ModelRegistryConfig, PoliciesConfig
from smart_router_llm.schemas.openai import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ModelListItem,
    ModelListResponse,
    SmartRouterResponseMetadata,
)
from smart_router_llm.schemas.routing import (
    CostType,
    Priority,
    PrivacyLevel,
    RoutingMetadata,
    RoutingMode,
    RoutingPlan,
    TaskType,
    TrafficClass,
)
from smart_router_llm.telemetry.store import DecisionRecord, TelemetryStore, new_id

router = APIRouter()


class ConfirmActionRequest(BaseModel):
    """Payload for POST /v1/router/confirm/{decision_id}."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["approve", "cancel"]
    model_id: str | None = Field(default=None, min_length=1, max_length=128)


class BatchEstimateRequest(BaseModel):
    """Payload for POST /v1/router/estimate/batch (training/evaluation cost preview)."""

    model_config = ConfigDict(extra="forbid")

    requests: list[ChatCompletionRequest] = Field(min_length=1, max_length=5000)


class FeedbackRequest(BaseModel):
    """Payload for POST /v1/router/decisions/{decision_id}/feedback."""

    model_config = ConfigDict(extra="forbid")

    verdict: Literal["good", "acceptable", "bad"]
    source: Literal["human", "validator", "golden_eval"] = "human"
    score: float | None = Field(default=None, ge=0.0, le=1.0)
    attempt_id: str | None = None
    notes: str | None = Field(default=None, max_length=1000)


class CalibrateRequest(BaseModel):
    """Payload for POST /v1/router/calibrate."""

    model_config = ConfigDict(extra="forbid")

    min_samples: int = Field(default=1, ge=1)
    apply_live: bool = True
    persist: bool = True


class TrainScorerRequest(BaseModel):
    """Payload for POST /v1/router/train."""

    model_config = ConfigDict(extra="forbid")

    min_samples_per_model: int = Field(default=3, ge=1)
    save_artifact: bool = True


class CreateApiKeyRequest(BaseModel):
    """Payload for POST /v1/router/keys."""

    model_config = ConfigDict(extra="forbid")

    app_name: str = Field(min_length=1, max_length=64)
    role: Literal["client", "admin"] = "client"
    include_response_metadata: bool = True


class UpsertProviderRequest(BaseModel):
    """Payload for POST /v1/router/providers."""

    model_config = ConfigDict(extra="forbid")

    provider_id: str | None = Field(default=None, min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=100)
    adapter_type: AdapterType
    endpoint: str | None = None
    auth_type: (
        Literal[
            "none",
            "bearer_env",
            "anthropic_key_env",
            "header_env",
            "bearer_encrypted",
            "anthropic_key_encrypted",
            "header_encrypted",
        ]
        | None
    ) = None
    auth_env_var: str | None = None
    auth_header_name: str | None = None
    api_key: str | None = None
    default_privacy_levels: list[PrivacyLevel] | None = None
    is_enabled: bool = True


class PullOllamaModelRequest(BaseModel):
    """Payload for POST /v1/router/providers/{provider_id}/ollama/pull."""

    model_config = ConfigDict(extra="forbid")

    model_tag: str = Field(min_length=1, max_length=128)


class ReviewDiscoveredModelRequest(BaseModel):
    """Payload for PATCH /v1/router/providers/{provider_id}/discovered/{provider_model}."""

    model_config = ConfigDict(extra="forbid")

    review_status: Literal["new", "approved", "dismissed"] | None = None
    review_notes: str | None = Field(default=None, max_length=500)


class BatchReviewDiscoveredItem(BaseModel):
    """Single item in POST /v1/router/providers/{provider_id}/discovered/review."""

    model_config = ConfigDict(extra="forbid")

    provider_model: str = Field(min_length=1, max_length=160)
    review_status: Literal["new", "approved", "dismissed"] | None = None
    review_notes: str | None = Field(default=None, max_length=500)


class BatchReviewDiscoveredRequest(BaseModel):
    """Batch review payload for discovered models."""

    model_config = ConfigDict(extra="forbid")

    items: list[BatchReviewDiscoveredItem] = Field(min_length=1, max_length=500)


class RegisterModelRequest(BaseModel):
    """Payload for POST /v1/router/models."""

    model_config = ConfigDict(extra="forbid")

    provider_id: str = Field(min_length=1, max_length=64)
    provider_model: str = Field(min_length=1, max_length=160)
    model_id: str | None = Field(default=None, min_length=1, max_length=128)
    enabled: bool = True
    cost_type: CostType | None = None
    currency: str = Field(default="USD", min_length=3, max_length=3)
    input_per_1m_tokens: float = Field(default=0.0, ge=0.0)
    output_per_1m_tokens: float = Field(default=0.0, ge=0.0)
    allowed_privacy_levels: list[PrivacyLevel] | None = None
    max_context_tokens: int | None = Field(default=None, gt=0)
    quality_default: float | None = Field(default=None, ge=0.0, le=1.0)
    timeout_s: float | None = Field(default=None, gt=0.0)


class UpdateModelRequest(BaseModel):
    """Payload for PATCH /v1/router/models/{model_id}."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool | None = None
    cost_type: CostType | None = None
    input_per_1m_tokens: float | None = Field(default=None, ge=0.0)
    output_per_1m_tokens: float | None = Field(default=None, ge=0.0)
    currency: str | None = Field(default=None, min_length=3, max_length=3)
    mark_cost_verified: bool | None = None
    pricing_source: str | None = Field(default=None, max_length=120)
    pricing_updated_at: str | None = Field(default=None, max_length=64)
    max_context_tokens: int | None = Field(default=None, gt=0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    json_mode: bool | None = None
    strict_json_schema: bool | None = None
    tool_calling: bool | None = None
    vision: bool | None = None
    mark_capabilities_verified: bool | None = None
    prefill_expected_tps: float | None = Field(default=None, gt=0.0)
    decode_expected_tps: float | None = Field(default=None, gt=0.0)
    base_latency_expected_s: float | None = Field(default=None, gt=0.0)
    mark_performance_verified: bool | None = None
    quality_default: float | None = Field(default=None, ge=0.0, le=1.0)
    timeout_s: float | None = Field(default=None, gt=0.0)
    # 0 = sin límite local de peticiones/min
    requests_per_minute: int | None = Field(default=None, ge=0)
    allowed_privacy_levels: list[PrivacyLevel] | None = None


class SyncPricingRequest(BaseModel):
    """Payload for POST /v1/router/models/sync-pricing."""

    model_config = ConfigDict(extra="forbid")

    model_ids: list[str] | None = None
    apply: bool = False


_DASHBOARD_HTML = (Path(__file__).resolve().parent.parent / "ui" / "dashboard.html").read_text(
    encoding="utf-8"
)


def _ascii_safe_header(value: str, max_len: int = 240) -> str:
    """Sanitize header value for strict HTTP/1.1 latin-1 compliance."""
    cleaned = value.replace("\r", " ").replace("\n", " ").strip()
    encoded = cleaned.encode("ascii", errors="replace").decode("ascii")
    return encoded[:max_len]


_LOCAL_ONLY_HEADERS = ("x-local-only", "x-smartrouter-local-only")
_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}


def _parse_local_only_header(headers: Any) -> bool:
    """Return True if any local-only header is truthy; reject ambiguous values with 400."""
    result = False
    for name in _LOCAL_ONLY_HEADERS:
        raw = headers.get(name)
        if raw is None or raw.strip() == "":
            continue
        value = raw.strip().lower()
        if value in _TRUTHY:
            result = True
        elif value not in _FALSY:
            raise HTTPException(
                status_code=400,
                detail=f"Valor inválido en cabecera '{name}': use true/false.",
            )
    return result


def _extract_routing_metadata(
    request_body: ChatCompletionRequest,
    http_request: Request,
) -> RoutingMetadata:
    """Merge X-SmartRouter-* HTTP headers with body `smart_router` (body wins)."""
    headers = http_request.headers
    merged: dict[str, Any] = {}

    header_map: dict[str, str] = {
        "x-smartrouter-app": "app",
        "x-smartrouter-tag": "tag",
        "x-smartrouter-privacy": "privacy",
        "x-smartrouter-priority": "priority",
        "x-smartrouter-task-type": "task_type",
        "x-smartrouter-mode": "mode",
        "x-smartrouter-traffic-class": "traffic_class",
        "x-smartrouter-max-cost-eur": "max_cost_eur",
        "x-smartrouter-max-latency-s": "max_latency_s",
        "x-smartrouter-min-quality": "min_quality",
    }

    for hdr_name, field_name in header_map.items():
        val = headers.get(hdr_name)
        if val is not None and val.strip() != "":
            merged[field_name] = val.strip()

    if request_body.smart_router is not None:
        body_data = request_body.smart_router.model_dump(exclude_unset=True)
        merged.update(body_data)

    local_only = _parse_local_only_header(headers)

    try:
        if "privacy" in merged and isinstance(merged["privacy"], str):
            merged["privacy"] = PrivacyLevel(merged["privacy"].lower())
        if local_only:
            # Hard override: `x-local-only: true` can only tighten privacy, never relax it
            # (body `smart_router.privacy` does not win here).
            current = merged.get("privacy", PrivacyLevel.PUBLIC)
            if current not in (PrivacyLevel.PRIVATE, PrivacyLevel.RESTRICTED):
                merged["privacy"] = PrivacyLevel.PRIVATE
        if "priority" in merged and isinstance(merged["priority"], str):
            merged["priority"] = Priority(merged["priority"].lower())
        if "task_type" in merged and isinstance(merged["task_type"], str):
            merged["task_type"] = TaskType(merged["task_type"].lower())
        if "mode" in merged and isinstance(merged["mode"], str):
            merged["mode"] = RoutingMode(merged["mode"].lower())
        if "traffic_class" in merged and isinstance(merged["traffic_class"], str):
            merged["traffic_class"] = TrafficClass(merged["traffic_class"].lower())
        return RoutingMetadata.model_validate(merged)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Metadatos smart_router inválidos: {exc}",
        ) from exc


def _attach_router_headers(response: Response, meta: SmartRouterResponseMetadata) -> None:
    response.headers["X-SmartRouter-Decision-Id"] = meta.decision_id
    response.headers["X-SmartRouter-Model"] = meta.selected_model
    response.headers["X-SmartRouter-Provider"] = meta.provider
    response.headers["X-SmartRouter-Reason"] = _ascii_safe_header(meta.reason)
    response.headers["X-SmartRouter-Escalations"] = str(meta.escalations)
    response.headers["X-SmartRouter-Cost-Eur"] = f"{meta.cost_eur:.6f}"


def _build_estimate_body(
    *,
    decision_id: str,
    status_label: str,
    plan: RoutingPlan,
    expires_at: str | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "decision_id": decision_id,
        "status": status_label,
        "input_tokens_estimate": plan.signals.input_tokens_estimate.model_dump(mode="json"),
        "output_tokens_estimate": plan.signals.output_tokens_estimate.model_dump(mode="json"),
        "recommended_model": plan.candidates[0].model_id if plan.candidates else None,
        "summary_es": plan.summary_es,
        "options": [c.model_dump(mode="json") for c in plan.candidates],
        "rejected": [r.model_dump(mode="json") for r in plan.rejected],
    }
    if expires_at is not None:
        body["expires_at"] = expires_at
        body["confirm_url"] = f"/v1/router/confirm/{decision_id}"
    return body


def _exceeds_confirmation_threshold(plan: RoutingPlan, policies: PoliciesConfig) -> bool:
    if not plan.candidates:
        return False
    best = plan.candidates[0]
    cfg = policies.confirmation
    return (
        best.estimated_cost_eur.expected > cfg.cost_threshold_eur
        or best.estimated_latency_s.expected > cfg.latency_threshold_s
    )


@router.get("/", include_in_schema=False)
async def root_redirect() -> RedirectResponse:
    """Redirect root URL to the integrated minimal web dashboard."""
    return RedirectResponse(url="/ui", status_code=302)


@router.get("/ui", response_class=HTMLResponse, include_in_schema=False)
async def dashboard_ui() -> HTMLResponse:
    """Serve the integrated zero-dependency HTML/CSS/JS dashboard."""
    return HTMLResponse(content=_DASHBOARD_HTML)


@router.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics(
    http_request: Request,
    _auth_app: AuthenticatedApp = Depends(require_authenticated_app),
) -> PlainTextResponse:
    """Expose lightweight Prometheus text-format metrics for homelab monitoring."""
    store: TelemetryStore = http_request.app.state.store
    registry: ModelRegistryConfig = http_request.app.state.registry
    scheduler: ModelAwareScheduler = http_request.app.state.scheduler

    summary = await store.get_usage_summary()
    totals = summary["totals"]
    q_stats = scheduler.stats()
    enabled_count = sum(1 for m in registry.models if m.enabled)

    lines = [
        "# HELP smart_router_requests_total Total completed routing decisions.",
        "# TYPE smart_router_requests_total counter",
        f"smart_router_requests_total {totals['total_requests']}",
        "# HELP smart_router_escalations_total Total automatic model escalations.",
        "# TYPE smart_router_escalations_total counter",
        f"smart_router_escalations_total {totals['total_escalations']}",
        "# HELP smart_router_cost_eur_total Cumulative spend in EUR.",
        "# TYPE smart_router_cost_eur_total counter",
        f"smart_router_cost_eur_total {totals['total_cost_eur']:.6f}",
        "# HELP smart_router_queue_active Currently active in-flight model slots.",
        "# TYPE smart_router_queue_active gauge",
        f"smart_router_queue_active {q_stats['total_active']}",
        "# HELP smart_router_queue_queued Currently queued requests waiting for slots.",
        "# TYPE smart_router_queue_queued gauge",
        f"smart_router_queue_queued {q_stats['total_queued']}",
        "# HELP smart_router_models_enabled Enabled models in the active registry.",
        "# TYPE smart_router_models_enabled gauge",
        f"smart_router_models_enabled {enabled_count}",
    ]
    for m in summary["by_model"]:
        mid = str(m["model_id"]).replace('"', '\\"')
        lines.append(f'smart_router_model_requests_total{{model="{mid}"}} {m["requests"]}')
    return PlainTextResponse(
        content="\n".join(lines) + "\n",
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@router.get("/v1/router/alerts")
async def router_alerts(
    http_request: Request,
    _auth_app: AuthenticatedApp = Depends(require_authenticated_app),
) -> dict[str, Any]:
    """Compute live operational alerts (budgets, quotas, unverified data, escalations)."""
    store: TelemetryStore = http_request.app.state.store
    policies: PoliciesConfig = http_request.app.state.policies
    registry: ModelRegistryConfig = http_request.app.state.registry
    budget_ledger: BudgetLedger = http_request.app.state.budget_ledger
    quota_tracker: QuotaTracker = http_request.app.state.quota_tracker

    alerts: list[dict[str, str]] = []
    now = datetime.now(UTC)
    snap = await budget_ledger.get_snapshot(app="default", now=now)
    g_lim = policies.budgets.global_budget

    if g_lim.daily_eur and g_lim.daily_eur > 0:
        ratio = snap.global_daily_eur / g_lim.daily_eur
        if ratio >= 1.0:
            alerts.append(
                {
                    "code": "budget_daily_exceeded",
                    "severity": "critical",
                    "message": (
                        f"Presupuesto diario global alcanzado "
                        f"({snap.global_daily_eur:.4f} / {g_lim.daily_eur:.2f} EUR)."
                    ),
                }
            )
        elif ratio >= g_lim.warn_at_ratio:
            alerts.append(
                {
                    "code": "budget_daily_warning",
                    "severity": "warning",
                    "message": (
                        f"Presupuesto diario al {ratio * 100:.0f}% "
                        f"({snap.global_daily_eur:.4f} / {g_lim.daily_eur:.2f} EUR)."
                    ),
                }
            )

    if g_lim.monthly_eur and g_lim.monthly_eur > 0:
        ratio = snap.global_monthly_eur / g_lim.monthly_eur
        if ratio >= 1.0:
            alerts.append(
                {
                    "code": "budget_monthly_exceeded",
                    "severity": "critical",
                    "message": (
                        f"Presupuesto mensual global alcanzado "
                        f"({snap.global_monthly_eur:.4f} / {g_lim.monthly_eur:.2f} EUR)."
                    ),
                }
            )
        elif ratio >= g_lim.warn_at_ratio:
            alerts.append(
                {
                    "code": "budget_monthly_warning",
                    "severity": "warning",
                    "message": (
                        f"Presupuesto mensual al {ratio * 100:.0f}% "
                        f"({snap.global_monthly_eur:.4f} / {g_lim.monthly_eur:.2f} EUR)."
                    ),
                }
            )

    quotas = await quota_tracker.snapshot_all(registry.models, now=now)
    for q in quotas.values():
        if q.exhausted:
            alerts.append(
                {
                    "code": "quota_exhausted",
                    "severity": "warning",
                    "message": (
                        f"Cuota agotada en '{q.model_id}' "
                        f"({q.used}/{q.limit} {q.unit}, ventana {q.reset_window})."
                    ),
                }
            )

    unverified = [m.id for m in registry.models if m.enabled and m.has_unverified_data]
    if unverified:
        alerts.append(
            {
                "code": "unverified_model_data",
                "severity": "info",
                "message": (
                    "Modelos activos con tarifas o velocidades sin verificar: "
                    + ", ".join(unverified)
                    + "."
                ),
            }
        )

    today_iso = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
    today_summary = await store.get_usage_summary(since_iso=today_iso)
    tot_req = today_summary["totals"]["total_requests"]
    tot_esc = today_summary["totals"]["total_escalations"]
    if tot_req >= 5 and (tot_esc / tot_req) >= 0.4:
        alerts.append(
            {
                "code": "high_escalation_rate",
                "severity": "warning",
                "message": (
                    f"Tasa alta de escalados hoy ({tot_esc} escalados en {tot_req} peticiones)."
                ),
            }
        )

    disc_counts = await store.get_discovered_counts_by_provider()
    pending_parts = [
        f"{pid}: {c['pending_review_count']}"
        for pid, c in sorted(disc_counts.items())
        if c.get("pending_review_count", 0) > 0
    ]
    if pending_parts:
        alerts.append(
            {
                "code": "pending_discovered_models",
                "severity": "info",
                "message": "Modelos nuevos por evaluar en Bandeja ("
                + ", ".join(pending_parts)
                + ").",
            }
        )

    health_tracker: ModelHealthTracker | None = getattr(
        http_request.app.state, "health_tracker", None
    )
    if health_tracker is not None:
        for mid, info in sorted(health_tracker.snapshot().items()):
            rem = info.get("remaining_s", 0.0)
            rem_txt = "permanente" if rem < 0 else f"{rem:.0f} s"
            alerts.append(
                {
                    "code": "model_circuit_breaker",
                    "severity": "warning",
                    "message": (
                        f"Modelo '{mid}' en pausa ({info.get('state')}, {rem_txt}): "
                        f"{info.get('reason')}"
                    ),
                }
            )

    return {"count": len(alerts), "alerts": alerts}


_UNVERIFIED_FIELD_LABELS_ES: dict[str, str] = {
    "model_name": "nombre del modelo",
    "cost": "tarifa/coste",
    "capabilities": "capacidades",
    "performance": "velocidad",
    "quality": "calidad",
}


def _unverified_summary_es(fields: list[str]) -> str:
    if not fields:
        return "Todos los datos principales verificados."
    labels = [_UNVERIFIED_FIELD_LABELS_ES.get(f, f) for f in fields]
    return "Sin verificar: " + ", ".join(labels) + "."


@router.get("/v1/router/models/detail")
async def router_models_detail(
    http_request: Request,
    _auth_app: AuthenticatedApp = Depends(require_authenticated_app),
) -> dict[str, Any]:
    """Return detailed model registry metadata for the dashboard."""
    registry: ModelRegistryConfig = http_request.app.state.registry
    catalog: DynamicCatalogManager = http_request.app.state.catalog
    health_tracker: ModelHealthTracker | None = getattr(
        http_request.app.state, "health_tracker", None
    )
    cb_snapshot = health_tracker.snapshot() if health_tracker is not None else {}
    items = []
    for m in registry.models:
        unverified_fields = m.unverified_fields
        items.append(
            {
                "id": m.id,
                "provider_id": catalog.provider_id_for_model(m.id),
                "provider_name": catalog.provider_name_for_model(m.id),
                "enabled": m.enabled,
                "provider": m.provider,
                "provider_model": m.provider_model,
                "cost_type": str(m.cost.type),
                "currency": m.cost.currency,
                "input_per_1m_tokens": m.cost.input_per_1m_tokens,
                "output_per_1m_tokens": m.cost.output_per_1m_tokens,
                "cost_status": str(m.cost.verification_status),
                "pricing_source": m.cost.pricing_source,
                "pricing_updated_at": m.cost.pricing_updated_at,
                "allowed_privacy_levels": sorted(str(p) for p in m.allowed_privacy_levels),
                "max_context_tokens": m.capabilities.max_context_tokens,
                "max_output_tokens": m.capabilities.max_output_tokens,
                "json_mode": m.capabilities.json_mode,
                "strict_json_schema": m.capabilities.strict_json_schema,
                "tool_calling": m.capabilities.tool_calling,
                "vision": m.capabilities.vision,
                "capabilities_status": str(m.capabilities.verification_status),
                "prefill_expected_tps": m.performance.prefill_tokens_per_s.expected,
                "decode_expected_tps": m.performance.decode_tokens_per_s.expected,
                "base_latency_expected_s": m.performance.base_latency_s.expected,
                "cold_load_expected_s": m.performance.cold_load_s.expected,
                "perf_status": str(m.performance.verification_status),
                "quality_default": m.quality_profile.default,
                "quality_status": str(m.quality_profile.verification_status),
                "timeout_s": m.limits.timeout_s,
                "requests_per_minute": m.limits.requests_per_minute,
                "health_status": m.health.status,
                "health_last_checked_at": m.health.last_checked_at,
                "health_last_error": m.health.last_error,
                "health_last_http_status": m.health.last_http_status,
                "cooldown": cb_snapshot.get(m.id),
                "has_unverified_data": m.has_unverified_data,
                "unverified_fields": unverified_fields,
                "unverified_summary_es": _unverified_summary_es(unverified_fields),
            }
        )
    return {"count": len(items), "models": items}


@router.get("/v1/router/providers")
async def list_providers(
    http_request: Request,
    _auth_app: AuthenticatedApp = Depends(require_authenticated_app),
) -> dict[str, Any]:
    """List configured API Gateways (providers) and safe env var readiness."""
    catalog: DynamicCatalogManager = http_request.app.state.catalog
    providers = await catalog.list_providers()
    return {
        "count": len(providers),
        "providers": providers,
        "env_credentials": list_safe_env_credentials(),
    }


@router.post("/v1/router/providers", status_code=201)
async def upsert_provider(
    body: UpsertProviderRequest,
    http_request: Request,
    _admin: AuthenticatedApp = Depends(require_admin_app),
) -> dict[str, Any]:
    """Create or update an API Gateway in SQLite (admin only, hot-reloads)."""
    catalog: DynamicCatalogManager = http_request.app.state.catalog
    try:
        saved = await catalog.upsert_provider(
            provider_id=body.provider_id,
            name=body.name,
            adapter_type=body.adapter_type,
            endpoint=body.endpoint,
            auth_type=body.auth_type,
            auth_env_var=body.auth_env_var,
            auth_header_name=body.auth_header_name,
            api_key=body.api_key,
            default_privacy_levels=(
                [str(p) for p in body.default_privacy_levels]
                if body.default_privacy_levels is not None
                else None
            ),
            is_enabled=body.is_enabled,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return saved


@router.delete("/v1/router/providers/{provider_id}")
async def delete_provider(
    provider_id: str,
    http_request: Request,
    _admin: AuthenticatedApp = Depends(require_admin_app),
) -> dict[str, Any]:
    """Delete an API Gateway from SQLite (admin only)."""
    catalog: DynamicCatalogManager = http_request.app.state.catalog
    deleted = await catalog.delete_provider(provider_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Proveedor '{provider_id}' no encontrado.")
    return {"provider_id": provider_id, "status": "deleted"}


@router.get("/v1/router/providers/{provider_id}/discover")
async def discover_provider_models(
    provider_id: str,
    http_request: Request,
    include_non_chat: bool = False,
    _admin: AuthenticatedApp = Depends(require_admin_app),
) -> dict[str, Any]:
    """Discover available models live from a configured API Gateway and persist history."""
    catalog: DynamicCatalogManager = http_request.app.state.catalog
    try:
        return await catalog.discover_models(provider_id, include_non_chat=include_non_chat)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Error descubriendo modelos en '{provider_id}': {exc}",
        ) from exc


@router.get("/v1/router/providers/{provider_id}/discovered")
async def list_provider_discovered_history(
    provider_id: str,
    http_request: Request,
    status: Literal["all", "new", "approved", "dismissed"] = "all",
    include_non_chat: bool = False,
    only_listed: bool = True,
    _auth_app: AuthenticatedApp = Depends(require_authenticated_app),
) -> dict[str, Any]:
    """List persisted discovered model history from SQLite without external API calls."""
    catalog: DynamicCatalogManager = http_request.app.state.catalog
    try:
        return await catalog.list_discovered_history(
            provider_id,
            status=status,
            include_non_chat=include_non_chat,
            only_listed=only_listed,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/v1/router/providers/{provider_id}/discovered/review")
async def batch_review_discovered_models(
    provider_id: str,
    body: BatchReviewDiscoveredRequest,
    http_request: Request,
    _admin: AuthenticatedApp = Depends(require_admin_app),
) -> dict[str, Any]:
    """Batch-update review_status and notes on discovered models (admin only)."""
    catalog: DynamicCatalogManager = http_request.app.state.catalog
    try:
        return await catalog.review_discovered_models(
            provider_id,
            [item.model_dump() for item in body.items],
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.patch("/v1/router/providers/{provider_id}/discovered/{provider_model:path}")
async def review_single_discovered_model(
    provider_id: str,
    provider_model: str,
    body: ReviewDiscoveredModelRequest,
    http_request: Request,
    _admin: AuthenticatedApp = Depends(require_admin_app),
) -> dict[str, Any]:
    """Update review_status/notes for a single discovered model in SQLite (admin only)."""
    catalog: DynamicCatalogManager = http_request.app.state.catalog
    try:
        res = await catalog.review_discovered_models(
            provider_id,
            [
                {
                    "provider_model": provider_model,
                    "review_status": body.review_status,
                    "review_notes": body.review_notes,
                }
            ],
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if res["updated"] == 0:
        raise HTTPException(
            status_code=404,
            detail=f"Modelo descubierto '{provider_model}' no encontrado en '{provider_id}'.",
        )
    return {
        "provider_id": provider_id,
        "provider_model": provider_model,
        "review_status": body.review_status,
        "review_notes": body.review_notes,
    }


@router.post("/v1/router/providers/{provider_id}/ollama/pull")
async def pull_ollama_model(
    provider_id: str,
    body: PullOllamaModelRequest,
    http_request: Request,
    _admin: AuthenticatedApp = Depends(require_admin_app),
) -> dict[str, Any]:
    """Download a model tag inside an Ollama API Gateway."""
    catalog: DynamicCatalogManager = http_request.app.state.catalog
    try:
        return await catalog.pull_ollama_model(provider_id, body.model_tag)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Error descargando '{body.model_tag}' en Ollama: {exc}",
        ) from exc


@router.post("/v1/router/models", status_code=201)
async def register_model(
    body: RegisterModelRequest,
    http_request: Request,
    _admin: AuthenticatedApp = Depends(require_admin_app),
) -> dict[str, Any]:
    """Register a model from an existing API Gateway in SQLite and hot-reload."""
    catalog: DynamicCatalogManager = http_request.app.state.catalog
    try:
        entry = await catalog.register_model(
            provider_id=body.provider_id,
            provider_model=body.provider_model,
            model_id=body.model_id,
            enabled=body.enabled,
            cost_type=body.cost_type,
            currency=body.currency,
            input_per_1m_tokens=body.input_per_1m_tokens,
            output_per_1m_tokens=body.output_per_1m_tokens,
            allowed_privacy_levels=body.allowed_privacy_levels,
            max_context_tokens=body.max_context_tokens,
            quality_default=body.quality_default,
            timeout_s=body.timeout_s,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"id": entry.id, "enabled": entry.enabled, "provider": entry.provider}


@router.post("/v1/router/models/sync-pricing")
async def sync_models_pricing(
    body: SyncPricingRequest,
    http_request: Request,
    _admin: AuthenticatedApp = Depends(require_admin_app),
) -> dict[str, Any]:
    """Fetch (or read cached) reference tariffs & specs from public catalog (admin only)."""
    catalog: DynamicCatalogManager = http_request.app.state.catalog
    db_path = Path(str(http_request.app.state.settings.db_path))
    cache_path = db_path.parent / "pricing_catalog_cache.json"
    try:
        return await catalog.sync_pricing(
            model_ids=body.model_ids,
            apply=body.apply,
            cache_path=cache_path,
        )
    except PricingCatalogUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.patch("/v1/router/models/{model_id}")
async def update_model(
    model_id: str,
    body: UpdateModelRequest,
    http_request: Request,
    _admin: AuthenticatedApp = Depends(require_admin_app),
) -> dict[str, Any]:
    """Toggle enabled state or update pricing/capabilities/quality/timeout in hot reload."""
    catalog: DynamicCatalogManager = http_request.app.state.catalog
    try:
        entry = await catalog.update_model(
            model_id,
            enabled=body.enabled,
            cost_type=body.cost_type,
            input_per_1m_tokens=body.input_per_1m_tokens,
            output_per_1m_tokens=body.output_per_1m_tokens,
            currency=body.currency,
            mark_cost_verified=body.mark_cost_verified,
            pricing_source=body.pricing_source,
            pricing_updated_at=body.pricing_updated_at,
            max_context_tokens=body.max_context_tokens,
            max_output_tokens=body.max_output_tokens,
            json_mode=body.json_mode,
            strict_json_schema=body.strict_json_schema,
            tool_calling=body.tool_calling,
            vision=body.vision,
            mark_capabilities_verified=body.mark_capabilities_verified,
            prefill_expected_tps=body.prefill_expected_tps,
            decode_expected_tps=body.decode_expected_tps,
            base_latency_expected_s=body.base_latency_expected_s,
            mark_performance_verified=body.mark_performance_verified,
            quality_default=body.quality_default,
            timeout_s=body.timeout_s,
            requests_per_minute=body.requests_per_minute,
            allowed_privacy_levels=body.allowed_privacy_levels,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "id": entry.id,
        "enabled": entry.enabled,
        "cost_status": str(entry.cost.verification_status),
        "capabilities_status": str(entry.capabilities.verification_status),
        "perf_status": str(entry.performance.verification_status),
        "quality_default": entry.quality_profile.default,
        "has_unverified_data": entry.has_unverified_data,
        "unverified_fields": entry.unverified_fields,
        "unverified_summary_es": _unverified_summary_es(entry.unverified_fields),
    }


@router.delete("/v1/router/models/{model_id}")
async def delete_model(
    model_id: str,
    http_request: Request,
    _admin: AuthenticatedApp = Depends(require_admin_app),
) -> dict[str, Any]:
    """Delete a model from SQLite and hot-reload."""
    catalog: DynamicCatalogManager = http_request.app.state.catalog
    deleted = await catalog.delete_model(model_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Modelo '{model_id}' no encontrado.")
    return {"model_id": model_id, "status": "deleted"}


@router.post("/v1/router/models/{model_id}/probe")
async def probe_model(
    model_id: str,
    http_request: Request,
    _admin: AuthenticatedApp = Depends(require_admin_app),
) -> dict[str, Any]:
    """Run a quick live connectivity and speed probe against a registered model."""
    catalog: DynamicCatalogManager = http_request.app.state.catalog
    providers: ProviderRegistry = http_request.app.state.providers
    try:
        return await catalog.probe_model(model_id, providers)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/v1/router/keys")
async def list_api_keys(
    http_request: Request,
    _admin: AuthenticatedApp = Depends(require_admin_app),
) -> dict[str, Any]:
    """List DB-managed multi-app/user API keys (admin only)."""
    store: TelemetryStore = http_request.app.state.store
    keys = await store.list_api_keys()
    return {"count": len(keys), "keys": keys}


@router.post("/v1/router/keys", status_code=201)
async def create_api_key(
    body: CreateApiKeyRequest,
    http_request: Request,
    _admin: AuthenticatedApp = Depends(require_admin_app),
) -> dict[str, Any]:
    """Create a new DB-managed API key; plaintext token is returned only once (admin only)."""
    store: TelemetryStore = http_request.app.state.store
    plaintext, prefix, digest = generate_api_key()
    record = await store.create_api_key(
        app_name=body.app_name,
        key_prefix=prefix,
        key_hash=digest,
        role=body.role,
        include_response_metadata=body.include_response_metadata,
    )
    return {**record, "api_key": plaintext}


@router.delete("/v1/router/keys/{key_id}")
async def revoke_api_key(
    key_id: str,
    http_request: Request,
    _admin: AuthenticatedApp = Depends(require_admin_app),
) -> dict[str, Any]:
    """Revoke a DB-managed API key immediately (admin only)."""
    store: TelemetryStore = http_request.app.state.store
    revoked = await store.revoke_api_key(key_id)
    if not revoked:
        raise HTTPException(
            status_code=404,
            detail=f"Clave '{key_id}' no encontrada o ya revocada.",
        )
    return {"key_id": key_id, "status": "revoked"}


@router.get("/healthz")
async def healthz(request: Request) -> dict[str, Any]:
    """Lightweight health check verifying SQLite, loaded registry, and queue depth."""
    store: TelemetryStore = request.app.state.store
    registry: ModelRegistryConfig = request.app.state.registry
    scheduler: ModelAwareScheduler = request.app.state.scheduler
    db_ok = await store.health_check()
    enabled_models = [m.id for m in registry.models if m.enabled]
    q_stats = scheduler.stats()
    return {
        "status": "ok" if db_ok else "degraded",
        "db_ok": db_ok,
        "enabled_models_count": len(enabled_models),
        "queue": {
            "active": q_stats["total_active"],
            "queued": q_stats["total_queued"],
        },
    }


@router.get("/v1/models", response_model=ModelListResponse)
async def list_models(
    request: Request,
    _app: AuthenticatedApp = Depends(require_authenticated_app),
) -> ModelListResponse:
    """Expose virtual routing aliases and enabled concrete models."""
    policies: PoliciesConfig = request.app.state.policies
    registry: ModelRegistryConfig = request.app.state.registry

    items: list[ModelListItem] = [
        ModelListItem(id=alias_name, owned_by="smart-router-llm") for alias_name in policies.aliases
    ]
    items.extend(
        ModelListItem(id=model.id, owned_by=model.provider)
        for model in registry.models
        if model.enabled
    )
    return ModelListResponse(data=items)


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(
    payload: ChatCompletionRequest,
    http_request: Request,
    response: Response,
    auth_app: AuthenticatedApp = Depends(require_authenticated_app),
) -> ChatCompletionResponse | JSONResponse | StreamingResponse:
    """OpenAI-compatible chat completions endpoint with Smart Router LLM routing."""
    metadata = _extract_routing_metadata(payload, http_request)
    policy_engine: PolicyEngine = http_request.app.state.policy_engine
    dispatcher: RequestDispatcher = http_request.app.state.dispatcher
    store: TelemetryStore = http_request.app.state.store
    policies: PoliciesConfig = http_request.app.state.policies

    plan = await policy_engine.plan(
        request=payload,
        metadata=metadata,
        authenticated_app=auth_app.name,
    )

    if metadata.mode == RoutingMode.ESTIMATE:
        decision_id = new_id()
        retention = policies.telemetry.retention_for(plan.resolved_privacy)
        await store.save_decision(
            DecisionRecord(
                decision_id=decision_id,
                app=plan.resolved_app,
                tag=metadata.tag,
                requested_model=plan.requested_model,
                mode=str(metadata.mode),
                privacy_level=plan.resolved_privacy,
                priority=str(plan.resolved_priority),
                task_type=str(plan.resolved_task_type),
                policy_version=http_request.app.state.policy_version,
                signals=plan.signals.model_dump(mode="json"),
                candidates=[c.model_dump(mode="json") for c in plan.candidates],
                rejected=[r.model_dump(mode="json") for r in plan.rejected],
                selected_model=plan.candidates[0].model_id if plan.candidates else None,
                selection_reason=plan.summary_es,
                status="estimated",
                escalation_count=0,
                total_input_tokens=0,
                total_output_tokens=0,
                total_cost_eur=0.0,
                total_latency_ms=0,
                content_retention=retention,
                prompt_messages=[m.model_dump(exclude_none=True) for m in payload.messages],
            )
        )
        return JSONResponse(
            status_code=200,
            headers={"X-SmartRouter-Decision-Id": decision_id},
            content=_build_estimate_body(
                decision_id=decision_id, status_label="estimated", plan=plan
            ),
        )

    if metadata.mode == RoutingMode.CONFIRM and plan.candidates:
        over_threshold = _exceeds_confirmation_threshold(plan, policies)
        action_policy = policies.confirmation.batch_default_action
        must_pause = over_threshold or action_policy == "queue_and_notify"
        if must_pause:
            if action_policy == "block" and over_threshold:
                raise HTTPException(
                    status_code=402,
                    detail={
                        "error": {
                            "message": (
                                f"Petición bloqueada por política de confirmación: "
                                f"{plan.summary_es}"
                            ),
                            "type": "confirmation_blocked",
                        }
                    },
                )
            decision_id = new_id()
            expires_at = (
                datetime.now(UTC) + timedelta(seconds=policies.confirmation.pending_ttl_s)
            ).isoformat()
            retention = policies.telemetry.retention_for(plan.resolved_privacy)
            await store.save_decision(
                DecisionRecord(
                    decision_id=decision_id,
                    app=plan.resolved_app,
                    tag=metadata.tag,
                    requested_model=plan.requested_model,
                    mode=str(metadata.mode),
                    privacy_level=plan.resolved_privacy,
                    priority=str(plan.resolved_priority),
                    task_type=str(plan.resolved_task_type),
                    policy_version=http_request.app.state.policy_version,
                    signals=plan.signals.model_dump(mode="json"),
                    candidates=[c.model_dump(mode="json") for c in plan.candidates],
                    rejected=[r.model_dump(mode="json") for r in plan.rejected],
                    selected_model=plan.candidates[0].model_id,
                    selection_reason=plan.summary_es,
                    status="awaiting_confirmation",
                    escalation_count=0,
                    total_input_tokens=0,
                    total_output_tokens=0,
                    total_cost_eur=0.0,
                    total_latency_ms=0,
                    content_retention=retention,
                    prompt_messages=[m.model_dump(exclude_none=True) for m in payload.messages],
                )
            )
            resolved_meta_payload = metadata.model_copy(
                update={
                    "privacy": plan.resolved_privacy,
                    "priority": plan.resolved_priority,
                    "task_type": plan.resolved_task_type,
                }
            ).model_dump(mode="json")
            await store.save_pending_confirmation(
                decision_id=decision_id,
                expires_at=expires_at,
                app=plan.resolved_app,
                include_response_metadata=auth_app.include_response_metadata,
                request_payload=payload.model_dump(mode="json", exclude={"smart_router"}),
                metadata_payload=resolved_meta_payload,
            )
            return JSONResponse(
                status_code=202,
                headers={"X-SmartRouter-Decision-Id": decision_id},
                content=_build_estimate_body(
                    decision_id=decision_id,
                    status_label="awaiting_confirmation",
                    plan=plan,
                    expires_at=expires_at,
                ),
            )

    if payload.stream:
        try:
            stream_res = await dispatcher.dispatch_stream(plan, payload, metadata)
        except RoutingExecutionError as exc:
            raise HTTPException(
                status_code=exc.http_status,
                detail={
                    "error": {
                        "message": str(exc),
                        "type": exc.error_type,
                        "decision_id": exc.decision_id,
                    }
                },
            ) from exc

        headers = {
            "X-SmartRouter-Decision-Id": stream_res.metadata.decision_id,
            "X-SmartRouter-Model": stream_res.metadata.selected_model,
            "X-SmartRouter-Provider": stream_res.metadata.provider,
            "X-SmartRouter-Reason": _ascii_safe_header(stream_res.metadata.reason),
            "X-SmartRouter-Escalations": str(stream_res.metadata.escalations),
        }
        return StreamingResponse(
            stream_res.stream,
            media_type="text/event-stream",
            headers=headers,
        )

    try:
        result = await dispatcher.dispatch(
            plan=plan,
            request=payload,
            metadata=metadata,
            include_response_metadata=auth_app.include_response_metadata,
        )
    except RoutingExecutionError as exc:
        raise HTTPException(
            status_code=exc.http_status,
            detail={
                "error": {
                    "message": str(exc),
                    "type": exc.error_type,
                    "decision_id": exc.decision_id,
                }
            },
        ) from exc

    _attach_router_headers(response, result.metadata)
    shadow_evaluator: ShadowEvaluator = http_request.app.state.shadow_evaluator
    await shadow_evaluator.evaluate(
        decision_id=result.metadata.decision_id,
        prod_plan=plan,
        request=payload,
        metadata=metadata,
        authenticated_app=auth_app.name,
    )
    return result.response


@router.post("/v1/router/estimate", response_model=None)
async def router_estimate(
    payload: ChatCompletionRequest,
    http_request: Request,
    response: Response,
    auth_app: AuthenticatedApp = Depends(require_authenticated_app),
) -> ChatCompletionResponse | JSONResponse | StreamingResponse:
    """Dedicated endpoint for cost/latency estimation without executing any model."""
    meta = (
        payload.smart_router.model_copy(update={"mode": RoutingMode.ESTIMATE})
        if (payload.smart_router is not None)
        else RoutingMetadata(mode=RoutingMode.ESTIMATE)
    )
    forced_payload = payload.model_copy(update={"smart_router": meta, "stream": False})
    return await chat_completions(
        payload=forced_payload,
        http_request=http_request,
        response=response,
        auth_app=auth_app,
    )


@router.post("/v1/router/estimate/batch")
async def router_estimate_batch(
    batch: BatchEstimateRequest,
    http_request: Request,
    auth_app: AuthenticatedApp = Depends(require_authenticated_app),
) -> dict[str, Any]:
    """Estimate total cost and runtime ranges for a training or evaluation batch."""
    policy_engine: PolicyEngine = http_request.app.state.policy_engine

    total_cost = {"min": 0.0, "expected": 0.0, "max": 0.0}
    total_latency = {"min": 0.0, "expected": 0.0, "max": 0.0}
    by_model: dict[str, dict[str, Any]] = {}
    unroutable = 0
    has_unverified = False

    for item in batch.requests:
        meta = item.smart_router or RoutingMetadata(mode=RoutingMode.ESTIMATE)
        plan = await policy_engine.plan(
            request=item,
            metadata=meta,
            authenticated_app=auth_app.name,
        )
        if not plan.candidates:
            unroutable += 1
            continue
        best = plan.candidates[0]
        total_cost["min"] += best.estimated_cost_eur.min
        total_cost["expected"] += best.estimated_cost_eur.expected
        total_cost["max"] += best.estimated_cost_eur.max
        total_latency["min"] += best.estimated_latency_s.min
        total_latency["expected"] += best.estimated_latency_s.expected
        total_latency["max"] += best.estimated_latency_s.max
        has_unverified = has_unverified or best.contains_unverified_assumptions

        # Also accumulate per-model comparison across all eligible options
        for opt in plan.candidates:
            entry = by_model.setdefault(
                opt.model_id,
                {
                    "model_id": opt.model_id,
                    "provider": opt.provider,
                    "cost_type": str(opt.cost_type),
                    "eligible_requests": 0,
                    "recommended_count": 0,
                    "estimated_cost_eur": {"min": 0.0, "expected": 0.0, "max": 0.0},
                    "estimated_latency_s": {"min": 0.0, "expected": 0.0, "max": 0.0},
                },
            )
            entry["eligible_requests"] += 1
            if opt.model_id == best.model_id:
                entry["recommended_count"] += 1
            entry["estimated_cost_eur"]["min"] += opt.estimated_cost_eur.min
            entry["estimated_cost_eur"]["expected"] += opt.estimated_cost_eur.expected
            entry["estimated_cost_eur"]["max"] += opt.estimated_cost_eur.max
            entry["estimated_latency_s"]["min"] += opt.estimated_latency_s.min
            entry["estimated_latency_s"]["expected"] += opt.estimated_latency_s.expected
            entry["estimated_latency_s"]["max"] += opt.estimated_latency_s.max

    for entry in by_model.values():
        for k in ("min", "expected", "max"):
            entry["estimated_cost_eur"][k] = round(entry["estimated_cost_eur"][k], 6)
            entry["estimated_latency_s"][k] = round(entry["estimated_latency_s"][k], 2)

    rounded_cost = {k: round(v, 6) for k, v in total_cost.items()}
    rounded_lat = {k: round(v, 2) for k, v in total_latency.items()}
    lat_label = (
        f"~{rounded_lat['min'] / 60.0:.1f}–{rounded_lat['max'] / 60.0:.1f} min"
        if rounded_lat["max"] >= 120.0
        else f"~{rounded_lat['min']:.1f}–{rounded_lat['max']:.1f} s"
    )
    summary_es = (
        f"Lote de {len(batch.requests)} peticiones ({unroutable} no enrutables): "
        f"coste estimado ~{rounded_cost['min']:.4f}–{rounded_cost['max']:.4f} EUR, "
        f"tiempo acumulado estimado {lat_label}."
    )
    return {
        "total_requests": len(batch.requests),
        "unroutable_requests": unroutable,
        "recommended_plan_cost_eur": rounded_cost,
        "recommended_plan_latency_s": rounded_lat,
        "contains_unverified_assumptions": has_unverified,
        "summary_es": summary_es,
        "by_model": sorted(
            by_model.values(),
            key=lambda m: (-m["recommended_count"], m["estimated_cost_eur"]["expected"]),
        ),
    }


@router.post("/v1/router/confirm/{decision_id}", response_model=None)
async def confirm_decision(
    decision_id: str,
    body: ConfirmActionRequest,
    http_request: Request,
    response: Response,
    _auth_app: AuthenticatedApp = Depends(require_authenticated_app),
) -> ChatCompletionResponse | JSONResponse:
    """Approve (optionally overriding model_id) or cancel a pending confirmation."""
    store: TelemetryStore = http_request.app.state.store
    policy_engine: PolicyEngine = http_request.app.state.policy_engine
    dispatcher: RequestDispatcher = http_request.app.state.dispatcher

    pending = await store.get_pending_confirmation(decision_id)
    if pending is None:
        raise HTTPException(
            status_code=404,
            detail=f"No existe confirmación pendiente con decision_id='{decision_id}'.",
        )
    if pending["status"] != "pending":
        raise HTTPException(
            status_code=409,
            detail=(
                f"La confirmación '{decision_id}' ya fue procesada (estado='{pending['status']}')."
            ),
        )

    expires_at = datetime.fromisoformat(pending["expires_at"])
    if datetime.now(UTC) > expires_at:
        await store.update_pending_confirmation_status(decision_id, "expired")
        await store.update_decision_status(
            decision_id, "cancelled", "Confirmación expirada por TTL."
        )
        raise HTTPException(
            status_code=410,
            detail=f"La confirmación '{decision_id}' ha expirado.",
        )

    if body.action == "cancel":
        await store.update_pending_confirmation_status(decision_id, "cancelled")
        await store.update_decision_status(
            decision_id, "cancelled", "Cancelada explícitamente por el cliente."
        )
        return JSONResponse(
            status_code=200,
            content={"decision_id": decision_id, "status": "cancelled"},
        )

    # Approve and execute (still enforcing all hard rules!)
    raw_req = json.loads(pending["request_json"])
    raw_meta = json.loads(pending["metadata_json"])
    if body.model_id is not None:
        raw_req["model"] = body.model_id
    req_obj = ChatCompletionRequest.model_validate(raw_req)
    meta_obj = RoutingMetadata.model_validate(raw_meta).model_copy(
        update={"mode": RoutingMode.AUTO}
    )

    plan = await policy_engine.plan(
        request=req_obj,
        metadata=meta_obj,
        authenticated_app=str(pending["app"]),
    )
    await store.update_pending_confirmation_status(decision_id, "approved")

    try:
        result = await dispatcher.dispatch(
            plan=plan,
            request=req_obj,
            metadata=meta_obj,
            include_response_metadata=bool(pending["include_response_metadata"]),
            decision_id=decision_id,
        )
    except RoutingExecutionError as exc:
        raise HTTPException(
            status_code=exc.http_status,
            detail={
                "error": {
                    "message": str(exc),
                    "type": exc.error_type,
                    "decision_id": exc.decision_id,
                }
            },
        ) from exc

    _attach_router_headers(response, result.metadata)
    shadow_evaluator: ShadowEvaluator = http_request.app.state.shadow_evaluator
    await shadow_evaluator.evaluate(
        decision_id=result.metadata.decision_id,
        prod_plan=plan,
        request=req_obj,
        metadata=meta_obj,
        authenticated_app=str(pending["app"]),
    )
    return result.response


@router.get("/v1/router/usage")
async def router_usage(
    http_request: Request,
    period: Literal["today", "month", "all"] = Query(default="month"),
    since: str | None = Query(default=None),
    until: str | None = Query(default=None),
    app: str | None = Query(default=None),
    _auth_app: AuthenticatedApp = Depends(require_authenticated_app),
) -> dict[str, Any]:
    """Return spend, token usage, budget remaining, and subscription quota summary."""
    store: TelemetryStore = http_request.app.state.store
    policies: PoliciesConfig = http_request.app.state.policies
    registry: ModelRegistryConfig = http_request.app.state.registry
    budget_ledger: BudgetLedger = http_request.app.state.budget_ledger
    quota_tracker: QuotaTracker = http_request.app.state.quota_tracker

    now = datetime.now(UTC)
    effective_since = since
    if effective_since is None:
        if period == "today":
            effective_since = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        elif period == "month":
            effective_since = now.replace(
                day=1, hour=0, minute=0, second=0, microsecond=0
            ).isoformat()

    summary = await store.get_usage_summary(since_iso=effective_since, until_iso=until, app=app)
    snapshot = await budget_ledger.get_snapshot(app=app or "default", now=now)
    g_lim = policies.budgets.global_budget
    quotas_map = await quota_tracker.snapshot_all(registry.models, now=now)

    return {
        "period": period,
        "since": effective_since,
        "until": until,
        "currency": policies.currency.base,
        **summary,
        "budgets": {
            "global": {
                "daily_spent_eur": round(snapshot.global_daily_eur, 6),
                "daily_limit_eur": g_lim.daily_eur,
                "daily_remaining_eur": (
                    round(max(0.0, g_lim.daily_eur - snapshot.global_daily_eur), 6)
                    if g_lim.daily_eur is not None
                    else None
                ),
                "monthly_spent_eur": round(snapshot.global_monthly_eur, 6),
                "monthly_limit_eur": g_lim.monthly_eur,
                "monthly_remaining_eur": (
                    round(max(0.0, g_lim.monthly_eur - snapshot.global_monthly_eur), 6)
                    if g_lim.monthly_eur is not None
                    else None
                ),
            }
        },
        "quotas": [
            {
                "model_id": q.model_id,
                "unit": q.unit,
                "limit": q.limit,
                "used": q.used,
                "remaining": q.remaining,
                "reset_window": q.reset_window,
                "exhausted": q.exhausted,
            }
            for q in quotas_map.values()
        ],
    }


@router.get("/v1/router/queue")
async def router_queue(
    http_request: Request,
    _auth_app: AuthenticatedApp = Depends(require_authenticated_app),
) -> dict[str, Any]:
    """Inspect active concurrency, queue depth, and warm Ollama model per pool."""
    scheduler: ModelAwareScheduler = http_request.app.state.scheduler
    return scheduler.stats()


@router.get("/v1/router/decisions")
async def list_decisions(
    http_request: Request,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    status: str | None = Query(default=None),
    app: str | None = Query(default=None),
    model_id: str | None = Query(default=None),
    _auth_app: AuthenticatedApp = Depends(require_authenticated_app),
) -> dict[str, Any]:
    """List recent routing decisions with optional filters."""
    store: TelemetryStore = http_request.app.state.store
    items = await store.list_decisions(
        limit=limit, offset=offset, status=status, app=app, model_id=model_id
    )
    return {"count": len(items), "offset": offset, "items": items}


@router.get("/v1/router/decisions/{decision_id}")
async def get_decision_detail(
    decision_id: str,
    http_request: Request,
    _auth_app: AuthenticatedApp = Depends(require_authenticated_app),
) -> dict[str, Any]:
    """Inspect a stored routing decision, its attempts, and its feedback labels."""
    store: TelemetryStore = http_request.app.state.store
    decision = await store.get_decision(decision_id)
    if decision is None:
        raise HTTPException(
            status_code=404,
            detail=f"Decisión '{decision_id}' no encontrada.",
        )
    attempts = await store.get_attempts(decision_id)
    feedback = await store.get_feedback(decision_id)
    return {
        "decision_id": decision["decision_id"],
        "created_at": decision["created_at"],
        "app": decision["app"],
        "tag": decision["tag"],
        "requested_model": decision["requested_model"],
        "mode": decision["mode"],
        "privacy_level": decision["privacy_level"],
        "priority": decision["priority"],
        "task_type": decision["task_type"],
        "selected_model": decision["selected_model"],
        "selection_reason": decision["selection_reason"],
        "status": decision["status"],
        "escalation_count": decision["escalation_count"],
        "total_input_tokens": decision["total_input_tokens"],
        "total_output_tokens": decision["total_output_tokens"],
        "total_cost_eur": decision["total_cost_eur"],
        "total_latency_ms": decision["total_latency_ms"],
        "content_retention": decision["content_retention"],
        "signals": json.loads(decision["signals_json"]),
        "candidates": json.loads(decision["candidates_json"]),
        "rejected": json.loads(decision["rejected_json"]),
        "attempts": attempts,
        "feedback": feedback,
    }


@router.post("/v1/router/decisions/{decision_id}/feedback", status_code=201)
async def add_decision_feedback(
    decision_id: str,
    body: FeedbackRequest,
    http_request: Request,
    _auth_app: AuthenticatedApp = Depends(require_authenticated_app),
) -> dict[str, Any]:
    """Attach a good/acceptable/bad label to a recorded routing decision."""
    store: TelemetryStore = http_request.app.state.store
    existing = await store.get_decision(decision_id)
    if existing is None:
        raise HTTPException(
            status_code=404,
            detail=f"Decisión '{decision_id}' no encontrada.",
        )
    label_id = await store.save_feedback(
        decision_id=decision_id,
        source=body.source,
        verdict=body.verdict,
        score=body.score,
        attempt_id=body.attempt_id,
        notes=body.notes,
    )
    return {
        "label_id": label_id,
        "decision_id": decision_id,
        "verdict": body.verdict,
        "source": body.source,
    }


@router.get("/v1/router/export", response_model=None)
async def export_training_dataset(
    http_request: Request,
    format: Literal["jsonl", "json"] = Query(default="jsonl"),
    since: str | None = Query(default=None),
    limit: int = Query(default=5000, ge=1, le=50000),
    _auth_app: AuthenticatedApp = Depends(require_authenticated_app),
) -> PlainTextResponse | JSONResponse:
    """Export structured decisions, attempts, and feedback for offline training."""
    store: TelemetryStore = http_request.app.state.store
    rows = await store.export_training_rows(since_iso=since, limit=limit)
    if format == "json":
        return JSONResponse(status_code=200, content={"count": len(rows), "rows": rows})
    body = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    if body:
        body += "\n"
    return PlainTextResponse(content=body, media_type="application/x-ndjson")


@router.post("/v1/router/calibrate")
async def calibrate_models(
    body: CalibrateRequest,
    http_request: Request,
    _auth_app: AuthenticatedApp = Depends(require_authenticated_app),
) -> dict[str, Any]:
    """Calibrate prefill/decode/cold-load speeds and quality profiles from real SQLite data."""
    store: TelemetryStore = http_request.app.state.store
    registry: ModelRegistryConfig = http_request.app.state.registry
    calibrator = EmpiricalCalibrator(store)
    report = await calibrator.calibrate(
        registry=registry,
        min_samples=body.min_samples,
        apply_live=body.apply_live,
        persist=body.persist,
    )
    return {
        "models_calibrated": report.models_calibrated,
        "applied_live": body.apply_live,
        "persisted": body.persist,
        "calibrations": report.calibrations,
    }


@router.post("/v1/router/train")
async def train_learned_scorer(
    body: TrainScorerRequest,
    http_request: Request,
    _auth_app: AuthenticatedApp = Depends(require_authenticated_app),
) -> dict[str, Any]:
    """Train the lightweight logistic LearnedScorer from recorded telemetry and feedback."""
    store: TelemetryStore = http_request.app.state.store
    policies: PoliciesConfig = http_request.app.state.policies
    rows = await store.export_training_rows(limit=20000)
    artifact = train_routing_artifact(rows, min_samples_per_model=body.min_samples_per_model)
    saved_to: str | None = None
    if body.save_artifact and artifact.models:
        artifact.save(policies.learning.artifact_path)
        saved_to = policies.learning.artifact_path
    return {
        "total_samples": artifact.total_samples,
        "models_trained": len(artifact.models),
        "saved_to": saved_to,
        "metrics": {
            mid: {
                "sample_count": entry.sample_count,
                "train_accuracy": entry.train_accuracy,
                "train_log_loss": entry.train_log_loss,
            }
            for mid, entry in artifact.models.items()
        },
    }


@router.get("/v1/router/shadow/summary")
async def shadow_summary(
    http_request: Request,
    candidate_policy: str | None = Query(default=None),
    _auth_app: AuthenticatedApp = Depends(require_authenticated_app),
) -> dict[str, Any]:
    """Compare shadow-mode candidate policy decisions against production."""
    store: TelemetryStore = http_request.app.state.store
    shadow_evaluator: ShadowEvaluator = http_request.app.state.shadow_evaluator
    summary = await store.get_shadow_summary(candidate_policy=candidate_policy)
    return {"shadow_enabled": shadow_evaluator.enabled, **summary}
