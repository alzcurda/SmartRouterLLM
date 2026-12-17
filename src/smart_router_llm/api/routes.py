"""OpenAI-compatible and Smart Router LLM HTTP routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from smart_router_llm.api.auth import AuthenticatedApp, require_authenticated_app
from smart_router_llm.dispatcher.executor import RequestDispatcher, RoutingExecutionError
from smart_router_llm.policy.engine import PolicyEngine
from smart_router_llm.schemas.config import ModelRegistryConfig, PoliciesConfig
from smart_router_llm.schemas.openai import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ModelListItem,
    ModelListResponse,
    SmartRouterResponseMetadata,
)
from smart_router_llm.schemas.routing import (
    Priority,
    PrivacyLevel,
    RoutingMetadata,
    RoutingMode,
    TaskType,
)
from smart_router_llm.telemetry.store import DecisionRecord, TelemetryStore, new_id

router = APIRouter()


def _ascii_safe_header(value: str, max_len: int = 240) -> str:
    """Sanitize header value for strict HTTP/1.1 latin-1 compliance."""
    cleaned = value.replace("\r", " ").replace("\n", " ").strip()
    encoded = cleaned.encode("ascii", errors="replace").decode("ascii")
    return encoded[:max_len]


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

    try:
        # Validate enum / float conversions cleanly
        if "privacy" in merged and isinstance(merged["privacy"], str):
            merged["privacy"] = PrivacyLevel(merged["privacy"].lower())
        if "priority" in merged and isinstance(merged["priority"], str):
            merged["priority"] = Priority(merged["priority"].lower())
        if "task_type" in merged and isinstance(merged["task_type"], str):
            merged["task_type"] = TaskType(merged["task_type"].lower())
        if "mode" in merged and isinstance(merged["mode"], str):
            merged["mode"] = RoutingMode(merged["mode"].lower())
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


@router.get("/healthz")
async def healthz(request: Request) -> dict[str, Any]:
    """Lightweight health check verifying SQLite and loaded registry."""
    store: TelemetryStore = request.app.state.store
    registry: ModelRegistryConfig = request.app.state.registry
    db_ok = await store.health_check()
    enabled_models = [m.id for m in registry.models if m.enabled]
    return {
        "status": "ok" if db_ok else "degraded",
        "db_ok": db_ok,
        "enabled_models_count": len(enabled_models),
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
            content={
                "decision_id": decision_id,
                "status": "estimated",
                "input_tokens_estimate": plan.signals.input_tokens_estimate.model_dump(mode="json"),
                "output_tokens_estimate": plan.signals.output_tokens_estimate.model_dump(
                    mode="json"
                ),
                "recommended_model": plan.candidates[0].model_id if plan.candidates else None,
                "summary_es": plan.summary_es,
                "options": [c.model_dump(mode="json") for c in plan.candidates],
                "rejected": [r.model_dump(mode="json") for r in plan.rejected],
            },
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
    return result.response
