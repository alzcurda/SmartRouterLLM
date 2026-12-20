"""RequestDispatcher executing ranked candidates with validation, escalation, and logging."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

from smart_router_llm.dispatcher.health import ModelHealthTracker
from smart_router_llm.dispatcher.queue import ModelAwareScheduler, QueueFullError
from smart_router_llm.dispatcher.rate_limit import (
    LocalRateLimitError,
    ModelRateLimiter,
    backoff_delay_s,
    should_retry_same_model,
)
from smart_router_llm.ledger.budget import calculate_cost_eur
from smart_router_llm.providers.base import ProviderError, ProviderRateLimitError, ProviderResult
from smart_router_llm.providers.registry import ProviderRegistry
from smart_router_llm.schemas.config import ModelEntry, ModelRegistryConfig, PoliciesConfig
from smart_router_llm.schemas.openai import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChoiceMessage,
    CompletionChoice,
    SmartRouterResponseMetadata,
    UsageStats,
)
from smart_router_llm.schemas.routing import (
    CandidateEstimate,
    CostType,
    RoutingMetadata,
    RoutingPlan,
)
from smart_router_llm.telemetry.store import (
    AttemptRecord,
    DecisionRecord,
    TelemetryStore,
    new_id,
    utc_now_iso,
)
from smart_router_llm.validation.validator import ResponseValidator

logger = logging.getLogger(__name__)


class RoutingExecutionError(Exception):
    """Error raised when a request cannot be routed or all candidates fail."""

    def __init__(
        self,
        message: str,
        *,
        http_status: int,
        decision_id: str,
        error_type: str = "routing_error",
    ) -> None:
        super().__init__(message)
        self.http_status = http_status
        self.decision_id = decision_id
        self.error_type = error_type


@dataclass(slots=True)
class DispatchResult:
    """Completed response plus explainability metadata for headers and response body."""

    response: ChatCompletionResponse
    metadata: SmartRouterResponseMetadata


@dataclass(slots=True)
class StreamDispatchResult:
    """Streaming generator plus decision metadata for HTTP headers."""

    stream: AsyncIterator[str]
    metadata: SmartRouterResponseMetadata


def _status_for_rejections(plan: RoutingPlan, registry: ModelRegistryConfig) -> int:
    if plan.is_passthrough and registry.get_model(plan.requested_model) is None:
        return 404
    rules = {r.rule for r in plan.rejected}
    if "privacy" in rules:
        return 403
    if "budget" in rules or "quota" in rules:
        return 429
    if "unhealthy" in rules:
        return 503
    return 422


class RequestDispatcher:
    """Executes routing plans with automatic escalation/fallback and SQLite telemetry."""

    def __init__(
        self,
        registry: ModelRegistryConfig,
        policies: PoliciesConfig,
        providers: ProviderRegistry,
        store: TelemetryStore,
        policy_version: str,
        scheduler: ModelAwareScheduler | None = None,
        validator: ResponseValidator | None = None,
        rate_limiter: ModelRateLimiter | None = None,
        health_tracker: ModelHealthTracker | None = None,
        on_permanent_unavailable: Callable[[str, str], Awaitable[None]] | None = None,
    ) -> None:
        self._registry = registry
        self._policies = policies
        self._providers = providers
        self._store = store
        self._policy_version = policy_version
        self._scheduler = scheduler or ModelAwareScheduler(policies.queue)
        self._validator = validator or ResponseValidator()
        self._rate_limiter = rate_limiter or ModelRateLimiter()
        self._health_tracker = health_tracker
        self._on_permanent_unavailable = on_permanent_unavailable

    @property
    def rate_limiter(self) -> ModelRateLimiter:
        """Expose the shared per-model requests-per-minute limiter."""
        return self._rate_limiter

    def _select_candidates(
        self, plan: RoutingPlan, allow_escalation: bool
    ) -> list[CandidateEstimate]:
        esc_cfg = self._policies.escalation
        max_attempts = 1 + (esc_cfg.max_escalations if allow_escalation else 0)
        selected = list(plan.candidates[:max_attempts])
        if not allow_escalation or not esc_cfg.always_fallback_to_local:
            return selected

        def _is_local(cand: CandidateEstimate) -> bool:
            model = self._registry.get_model(cand.model_id)
            return model is not None and model.cost.type == CostType.FREE_LOCAL

        if any(_is_local(c) for c in selected):
            return selected

        for extra in plan.candidates[max_attempts:]:
            if _is_local(extra):
                selected.append(extra)
                break
        return selected

    async def dispatch(
        self,
        plan: RoutingPlan,
        request: ChatCompletionRequest,
        metadata: RoutingMetadata,
        include_response_metadata: bool = True,
        decision_id: str | None = None,
    ) -> DispatchResult:
        """Execute a non-streaming routing plan with validation and escalation."""
        decision_id = decision_id or new_id()
        retention = self._policies.telemetry.retention_for(plan.resolved_privacy)
        prompt_messages = [m.model_dump(exclude_none=True) for m in request.messages]

        if not plan.candidates:
            status_code = _status_for_rejections(plan, self._registry)
            await self._store.save_decision(
                DecisionRecord(
                    decision_id=decision_id,
                    app=plan.resolved_app,
                    tag=metadata.tag,
                    requested_model=plan.requested_model,
                    mode=str(metadata.mode),
                    privacy_level=plan.resolved_privacy,
                    priority=str(plan.resolved_priority),
                    task_type=str(plan.resolved_task_type),
                    policy_version=self._policy_version,
                    signals=plan.signals.model_dump(mode="json"),
                    candidates=[],
                    rejected=[r.model_dump(mode="json") for r in plan.rejected],
                    selected_model=None,
                    selection_reason=plan.summary_es,
                    status="rejected_policy",
                    escalation_count=0,
                    total_input_tokens=0,
                    total_output_tokens=0,
                    total_cost_eur=0.0,
                    total_latency_ms=0,
                    content_retention=retention,
                    prompt_messages=prompt_messages,
                )
            )
            detail = plan.summary_es
            if plan.rejected:
                reasons = "; ".join(f"{r.model_id}: {r.reason}" for r in plan.rejected[:3])
                detail = f"{detail} Detalle: {reasons}"
            raise RoutingExecutionError(
                detail,
                http_status=status_code,
                decision_id=decision_id,
                error_type="policy_rejected",
            )

        esc_cfg = self._policies.escalation
        allow_escalation = esc_cfg.enabled and metadata.allow_escalation and not plan.is_passthrough
        selected_candidates = self._select_candidates(plan, allow_escalation)

        initial_est_cost = selected_candidates[0].estimated_cost_eur.expected
        cost_cap = (
            initial_est_cost * esc_cfg.max_total_cost_multiplier if initial_est_cost > 0.0 else None
        )

        # Save initial decision row first so foreign keys on execution_attempts succeed
        await self._store.save_decision(
            DecisionRecord(
                decision_id=decision_id,
                app=plan.resolved_app,
                tag=metadata.tag,
                requested_model=plan.requested_model,
                mode=str(metadata.mode),
                privacy_level=plan.resolved_privacy,
                priority=str(plan.resolved_priority),
                task_type=str(plan.resolved_task_type),
                policy_version=self._policy_version,
                signals=plan.signals.model_dump(mode="json"),
                candidates=[c.model_dump(mode="json") for c in plan.candidates],
                rejected=[r.model_dump(mode="json") for r in plan.rejected],
                selected_model=selected_candidates[0].model_id,
                selection_reason=selected_candidates[0].reason,
                status="in_progress",
                escalation_count=0,
                total_input_tokens=0,
                total_output_tokens=0,
                total_cost_eur=0.0,
                total_latency_ms=0,
                content_retention=retention,
                prompt_messages=prompt_messages,
            )
        )

        total_started = time.perf_counter()
        total_input_tokens = 0
        total_output_tokens = 0
        total_cost_eur = 0.0
        last_error_msg = "Ningún candidato completó la petición."
        last_http_status = 502

        for idx, cand in enumerate(selected_candidates):
            model = self._registry.get_model(cand.model_id)
            if model is None:
                continue

            if (
                idx > 0
                and cost_cap is not None
                and cand.estimated_cost_eur.expected > 0.0
                and total_cost_eur + cand.estimated_cost_eur.expected > cost_cap
            ):
                last_error_msg = (
                    f"Escalado detenido antes de '{cand.model_id}' por techo de coste "
                    f"({cost_cap:.4f} EUR)."
                )
                continue

            attempt_id = new_id()
            attempt_started_iso = utc_now_iso()
            attempt_t0 = time.perf_counter()

            try:
                async with self._scheduler.acquire(
                    model,
                    traffic_class=metadata.traffic_class,
                    estimated_duration_s=cand.estimated_latency_s.expected,
                ):
                    result = await self._invoke_model(model, request)
            except QueueFullError as exc:
                attempt_ms = int(round((time.perf_counter() - attempt_t0) * 1000.0))
                last_error_msg = str(exc)
                last_http_status = 503
                await self._store.save_attempt(
                    AttemptRecord(
                        attempt_id=attempt_id,
                        decision_id=decision_id,
                        attempt_index=idx,
                        model_id=model.id,
                        provider=model.provider,
                        started_at=attempt_started_iso,
                        finished_at=utc_now_iso(),
                        status="rate_limited",
                        http_status=503,
                        error_detail=last_error_msg[:500],
                        total_ms=attempt_ms,
                    )
                )
                if "rate_limited" in esc_cfg.retry_on and idx + 1 < len(selected_candidates):
                    continue
                break
            except ProviderError as exc:
                attempt_ms = int(round((time.perf_counter() - attempt_t0) * 1000.0))
                last_error_msg = str(exc)
                last_http_status = exc.http_status or 502
                if self._health_tracker is not None and not isinstance(exc, LocalRateLimitError):
                    action = self._health_tracker.record_failure(model.id, exc)
                    if action == "permanent" and self._on_permanent_unavailable is not None:
                        await self._on_permanent_unavailable(model.id, last_error_msg[:300])
                await self._store.save_attempt(
                    AttemptRecord(
                        attempt_id=attempt_id,
                        decision_id=decision_id,
                        attempt_index=idx,
                        model_id=model.id,
                        provider=model.provider,
                        started_at=attempt_started_iso,
                        finished_at=utc_now_iso(),
                        status=exc.error_code,
                        http_status=exc.http_status,
                        error_detail=str(exc)[:500],
                        total_ms=attempt_ms,
                    )
                )
                if (
                    exc.retryable
                    and exc.error_code in esc_cfg.retry_on
                    and idx + 1 < len(selected_candidates)
                ):
                    logger.warning(
                        "Escalando petición %s tras fallo de proveedor en '%s' (%s) -> '%s'",
                        decision_id,
                        model.id,
                        exc.error_code,
                        selected_candidates[idx + 1].model_id,
                    )
                    continue
                break

            if self._health_tracker is not None:
                self._health_tracker.record_success(model.id)

            attempt_cost = calculate_cost_eur(
                model=model,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                currency=self._policies.currency,
            )
            total_input_tokens += result.input_tokens
            total_output_tokens += result.output_tokens
            total_cost_eur = round(total_cost_eur + attempt_cost, 6)

            validation = self._validator.validate(result, request, metadata)
            if not validation.passed:
                last_error_msg = "; ".join(validation.errors)
                last_http_status = 502
                await self._store.save_attempt(
                    AttemptRecord(
                        attempt_id=attempt_id,
                        decision_id=decision_id,
                        attempt_index=idx,
                        model_id=model.id,
                        provider=model.provider,
                        started_at=attempt_started_iso,
                        finished_at=utc_now_iso(),
                        status="validation_failed",
                        http_status=200,
                        error_detail=last_error_msg[:500],
                        validation_passed=False,
                        validation_errors=validation.errors,
                        input_tokens=result.input_tokens,
                        output_tokens=result.output_tokens,
                        load_ms=result.load_ms,
                        prefill_ms=result.prefill_ms,
                        decode_ms=result.decode_ms,
                        total_ms=result.total_ms,
                        cost_eur=attempt_cost,
                    )
                )
                should_retry = any(code in esc_cfg.retry_on for code in validation.error_codes)
                if should_retry and idx + 1 < len(selected_candidates):
                    logger.warning(
                        "Escalando petición %s tras fallo de validación en '%s' (%s) -> '%s'",
                        decision_id,
                        model.id,
                        validation.error_codes,
                        selected_candidates[idx + 1].model_id,
                    )
                    continue
                break

            # Success!
            total_latency_ms = int(round((time.perf_counter() - total_started) * 1000.0))
            await self._store.save_attempt(
                AttemptRecord(
                    attempt_id=attempt_id,
                    decision_id=decision_id,
                    attempt_index=idx,
                    model_id=model.id,
                    provider=model.provider,
                    started_at=attempt_started_iso,
                    finished_at=utc_now_iso(),
                    status="succeeded",
                    http_status=200,
                    validation_passed=True,
                    validation_errors=[],
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    load_ms=result.load_ms,
                    prefill_ms=result.prefill_ms,
                    decode_ms=result.decode_ms,
                    total_ms=result.total_ms,
                    cost_eur=attempt_cost,
                )
            )

            reason = self._build_final_reason(cand, idx, selected_candidates)
            sr_meta = SmartRouterResponseMetadata(
                decision_id=decision_id,
                selected_model=model.id,
                provider=model.provider,
                reason=reason,
                escalations=idx,
                cost_eur=total_cost_eur,
                latency_ms=total_latency_ms,
                validation_passed=True,
            )
            completion = ChatCompletionResponse(
                id=f"chatcmpl-{decision_id}",
                created=int(time.time()),
                model=model.id,
                choices=[
                    CompletionChoice(
                        index=0,
                        message=ChoiceMessage(
                            content=result.content,
                            tool_calls=result.tool_calls,
                        ),
                        finish_reason=result.finish_reason,
                    )
                ],
                usage=UsageStats(
                    prompt_tokens=result.input_tokens,
                    completion_tokens=result.output_tokens,
                    total_tokens=result.input_tokens + result.output_tokens,
                ),
                smart_router=sr_meta if include_response_metadata else None,
            )

            await self._store.save_decision(
                DecisionRecord(
                    decision_id=decision_id,
                    app=plan.resolved_app,
                    tag=metadata.tag,
                    requested_model=plan.requested_model,
                    mode=str(metadata.mode),
                    privacy_level=plan.resolved_privacy,
                    priority=str(plan.resolved_priority),
                    task_type=str(plan.resolved_task_type),
                    policy_version=self._policy_version,
                    signals=plan.signals.model_dump(mode="json"),
                    candidates=[c.model_dump(mode="json") for c in plan.candidates],
                    rejected=[r.model_dump(mode="json") for r in plan.rejected],
                    selected_model=model.id,
                    selection_reason=reason,
                    status="succeeded",
                    escalation_count=idx,
                    total_input_tokens=total_input_tokens,
                    total_output_tokens=total_output_tokens,
                    total_cost_eur=total_cost_eur,
                    total_latency_ms=total_latency_ms,
                    content_retention=retention,
                    prompt_messages=prompt_messages,
                    response_payload=completion.model_dump(mode="json"),
                )
            )
            return DispatchResult(response=completion, metadata=sr_meta)

        # All attempted candidates failed
        total_latency_ms = int(round((time.perf_counter() - total_started) * 1000.0))
        await self._store.save_decision(
            DecisionRecord(
                decision_id=decision_id,
                app=plan.resolved_app,
                tag=metadata.tag,
                requested_model=plan.requested_model,
                mode=str(metadata.mode),
                privacy_level=plan.resolved_privacy,
                priority=str(plan.resolved_priority),
                task_type=str(plan.resolved_task_type),
                policy_version=self._policy_version,
                signals=plan.signals.model_dump(mode="json"),
                candidates=[c.model_dump(mode="json") for c in plan.candidates],
                rejected=[r.model_dump(mode="json") for r in plan.rejected],
                selected_model=selected_candidates[-1].model_id,
                selection_reason=(
                    f"Fallo tras {len(selected_candidates)} intento(s): {last_error_msg}"
                ),
                status="failed",
                escalation_count=max(0, len(selected_candidates) - 1),
                total_input_tokens=total_input_tokens,
                total_output_tokens=total_output_tokens,
                total_cost_eur=total_cost_eur,
                total_latency_ms=total_latency_ms,
                content_retention=retention,
                prompt_messages=prompt_messages,
            )
        )
        raise RoutingExecutionError(
            f"Todos los candidatos fallaron: {last_error_msg}",
            http_status=last_http_status,
            decision_id=decision_id,
            error_type="upstream_failed",
        )

    async def dispatch_stream(
        self,
        plan: RoutingPlan,
        request: ChatCompletionRequest,
        metadata: RoutingMetadata,
    ) -> StreamDispatchResult:
        """Open a streaming completion with pre-first-token fallback across candidates."""
        decision_id = new_id()
        retention = self._policies.telemetry.retention_for(plan.resolved_privacy)
        prompt_messages = [m.model_dump(exclude_none=True) for m in request.messages]

        if not plan.candidates:
            status_code = _status_for_rejections(plan, self._registry)
            await self._store.save_decision(
                DecisionRecord(
                    decision_id=decision_id,
                    app=plan.resolved_app,
                    tag=metadata.tag,
                    requested_model=plan.requested_model,
                    mode=str(metadata.mode),
                    privacy_level=plan.resolved_privacy,
                    priority=str(plan.resolved_priority),
                    task_type=str(plan.resolved_task_type),
                    policy_version=self._policy_version,
                    signals=plan.signals.model_dump(mode="json"),
                    candidates=[],
                    rejected=[r.model_dump(mode="json") for r in plan.rejected],
                    selected_model=None,
                    selection_reason=plan.summary_es,
                    status="rejected_policy",
                    escalation_count=0,
                    total_input_tokens=0,
                    total_output_tokens=0,
                    total_cost_eur=0.0,
                    total_latency_ms=0,
                    content_retention=retention,
                    prompt_messages=prompt_messages,
                )
            )
            raise RoutingExecutionError(
                plan.summary_es,
                http_status=status_code,
                decision_id=decision_id,
                error_type="policy_rejected",
            )

        # Pick the first candidate with a free local requests/min slot (pre-first-token fallback)
        esc_cfg = self._policies.escalation
        allow_escalation = esc_cfg.enabled and metadata.allow_escalation and not plan.is_passthrough
        selected_candidates = self._select_candidates(plan, allow_escalation)
        chosen: tuple[int, CandidateEstimate, ModelEntry] | None = None
        last_limit_msg = "Ningún candidato disponible para streaming."
        for idx, option in enumerate(selected_candidates):
            option_model = self._registry.get_model(option.model_id)
            if option_model is None:
                continue
            try:
                await self._rate_limiter.acquire(option_model, esc_cfg.rate_limit_max_wait_s)
            except ProviderRateLimitError as exc:
                last_limit_msg = str(exc)
                logger.warning("Streaming %s: %s", decision_id, exc)
                continue
            chosen = (idx, option, option_model)
            break

        if chosen is None:
            await self._store.save_decision(
                DecisionRecord(
                    decision_id=decision_id,
                    app=plan.resolved_app,
                    tag=metadata.tag,
                    requested_model=plan.requested_model,
                    mode=str(metadata.mode),
                    privacy_level=plan.resolved_privacy,
                    priority=str(plan.resolved_priority),
                    task_type=str(plan.resolved_task_type),
                    policy_version=self._policy_version,
                    signals=plan.signals.model_dump(mode="json"),
                    candidates=[c.model_dump(mode="json") for c in plan.candidates],
                    rejected=[r.model_dump(mode="json") for r in plan.rejected],
                    selected_model=None,
                    selection_reason=last_limit_msg,
                    status="failed",
                    escalation_count=0,
                    total_input_tokens=0,
                    total_output_tokens=0,
                    total_cost_eur=0.0,
                    total_latency_ms=0,
                    content_retention=retention,
                    prompt_messages=prompt_messages,
                )
            )
            raise RoutingExecutionError(
                last_limit_msg,
                http_status=429,
                decision_id=decision_id,
                error_type="rate_limited",
            )

        stream_idx, cand, model = chosen
        adapter = self._providers.get(model.provider)
        completion_id = f"chatcmpl-{decision_id}"
        started = time.perf_counter()

        sr_meta = SmartRouterResponseMetadata(
            decision_id=decision_id,
            selected_model=model.id,
            provider=model.provider,
            reason=cand.reason,
            escalations=stream_idx,
            cost_eur=cand.estimated_cost_eur.expected,
            latency_ms=0,
            validation_passed=None,
        )

        async def _stream_and_log() -> AsyncIterator[str]:
            status = "succeeded"
            error_msg: str | None = None
            try:
                async with self._scheduler.acquire(
                    model,
                    traffic_class=metadata.traffic_class,
                    estimated_duration_s=cand.estimated_latency_s.expected,
                ):
                    async for chunk in adapter.stream(model, request, completion_id):
                        yield chunk
                if self._health_tracker is not None:
                    self._health_tracker.record_success(model.id)
            except (ProviderError, QueueFullError) as exc:
                status = "failed"
                error_msg = str(exc)
                if (
                    isinstance(exc, ProviderError)
                    and not isinstance(exc, LocalRateLimitError)
                    and self._health_tracker is not None
                ):
                    action = self._health_tracker.record_failure(model.id, exc)
                    if action == "permanent" and self._on_permanent_unavailable is not None:
                        await self._on_permanent_unavailable(model.id, error_msg[:300])
                raise
            finally:
                total_ms = int(round((time.perf_counter() - started) * 1000.0))
                await self._store.save_decision(
                    DecisionRecord(
                        decision_id=decision_id,
                        app=plan.resolved_app,
                        tag=metadata.tag,
                        requested_model=plan.requested_model,
                        mode=str(metadata.mode),
                        privacy_level=plan.resolved_privacy,
                        priority=str(plan.resolved_priority),
                        task_type=str(plan.resolved_task_type),
                        policy_version=self._policy_version,
                        signals=plan.signals.model_dump(mode="json"),
                        candidates=[c.model_dump(mode="json") for c in plan.candidates],
                        rejected=[r.model_dump(mode="json") for r in plan.rejected],
                        selected_model=model.id,
                        selection_reason=error_msg or cand.reason,
                        status=status,
                        escalation_count=stream_idx,
                        total_input_tokens=None,
                        total_output_tokens=None,
                        total_cost_eur=cand.estimated_cost_eur.expected,
                        total_latency_ms=total_ms,
                        content_retention=retention,
                        prompt_messages=prompt_messages,
                    )
                )

        return StreamDispatchResult(stream=_stream_and_log(), metadata=sr_meta)

    async def _invoke_model(
        self, model: ModelEntry, request: ChatCompletionRequest
    ) -> ProviderResult:
        """Invoke `model` honoring its local requests/min limit and same-model backoff.

        - The local limiter waits up to `rate_limit_max_wait_s`; beyond that it raises
          `rate_limited` so the dispatcher falls back without burning upstream quota.
        - Upstream statuses in `retry_same_model_on_status` (default 429/503) are retried
          on the same model up to `same_model_retries` times with exponential backoff.
        """
        adapter = self._providers.get(model.provider)
        cfg = self._policies.escalation
        retries = 0
        while True:
            await self._rate_limiter.acquire(model, cfg.rate_limit_max_wait_s)
            try:
                return await adapter.complete(model, request)
            except ProviderError as exc:
                if retries >= cfg.same_model_retries or not should_retry_same_model(
                    cfg, exc.http_status
                ):
                    raise
                delay = backoff_delay_s(cfg, retries)
                retries += 1
                logger.warning(
                    "Reintento %d/%d en '%s' tras HTTP %s; esperando %.2f s",
                    retries,
                    cfg.same_model_retries,
                    model.id,
                    exc.http_status,
                    delay,
                )
                await asyncio.sleep(delay)

    def _build_final_reason(
        self,
        winner: CandidateEstimate,
        attempt_idx: int,
        attempted: list[CandidateEstimate],
    ) -> str:
        if attempt_idx == 0:
            return winner.reason
        previous = ", ".join(c.model_id for c in attempted[:attempt_idx])
        return f"Escalado a '{winner.model_id}' tras fallo en [{previous}]. {winner.reason}"
