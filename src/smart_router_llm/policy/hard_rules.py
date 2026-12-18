"""Non-negotiable hard rules filter (privacy, capabilities, context, budgets, caps)."""

from __future__ import annotations

from smart_router_llm.dispatcher.health import ModelHealthTracker
from smart_router_llm.dispatcher.queue import ModelAwareScheduler
from smart_router_llm.estimator.cost_latency import CostLatencyEstimator
from smart_router_llm.ledger.budget import BudgetLedger, BudgetSnapshot
from smart_router_llm.ledger.quota import QuotaStatus
from smart_router_llm.policy.base import EligibleCandidate
from smart_router_llm.schemas.config import ModelEntry
from smart_router_llm.schemas.routing import (
    PrivacyLevel,
    RejectedCandidate,
    RequestSignals,
    RoutingMetadata,
    TaskType,
)


class HardRulesFilter:
    """Applies mandatory non-negotiable rules before any scoring takes place."""

    def __init__(
        self,
        estimator: CostLatencyEstimator,
        budget_ledger: BudgetLedger,
        scheduler: ModelAwareScheduler | None = None,
        health_tracker: ModelHealthTracker | None = None,
    ) -> None:
        self._estimator = estimator
        self._budget_ledger = budget_ledger
        self._scheduler = scheduler
        self._health_tracker = health_tracker

    def filter(
        self,
        models: list[ModelEntry],
        signals: RequestSignals,
        metadata: RoutingMetadata,
        resolved_app: str,
        resolved_privacy: PrivacyLevel,
        resolved_task: TaskType,
        budget_snapshot: BudgetSnapshot,
        quota_snapshot: dict[str, QuotaStatus] | None = None,
    ) -> tuple[list[EligibleCandidate], list[RejectedCandidate]]:
        """Partition models into eligible candidates and rejected models with explicit reasons."""
        eligible: list[EligibleCandidate] = []
        rejected: list[RejectedCandidate] = []
        quotas = quota_snapshot or {}

        for model in models:
            rejection = self._check_model(
                model=model,
                signals=signals,
                metadata=metadata,
                resolved_app=resolved_app,
                resolved_privacy=resolved_privacy,
                resolved_task=resolved_task,
                budget_snapshot=budget_snapshot,
                quota_status=quotas.get(model.id),
            )
            if isinstance(rejection, RejectedCandidate):
                rejected.append(rejection)
            else:
                eligible.append(rejection)

        return eligible, rejected

    def _check_model(
        self,
        model: ModelEntry,
        signals: RequestSignals,
        metadata: RoutingMetadata,
        resolved_app: str,
        resolved_privacy: PrivacyLevel,
        resolved_task: TaskType,
        budget_snapshot: BudgetSnapshot,
        quota_status: QuotaStatus | None = None,
    ) -> EligibleCandidate | RejectedCandidate:
        if not model.enabled:
            return RejectedCandidate(
                model_id=model.id,
                rule="disabled",
                reason="Modelo deshabilitado en el registro YAML.",
            )

        if self._health_tracker is not None:
            blocked, block_reason, remaining_s = self._health_tracker.is_blocked(model.id)
            if blocked:
                suffix = (
                    " (marcado no disponible)."
                    if remaining_s < 0
                    else f" (enfriamiento restante: {remaining_s:.0f} s)."
                )
                return RejectedCandidate(
                    model_id=model.id,
                    rule="unhealthy",
                    reason=f"{block_reason or 'Modelo temporalmente bloqueado'}{suffix}",
                )

        # 1. Privacy — NEVER negotiable
        if resolved_privacy not in model.allowed_privacy_levels:
            return RejectedCandidate(
                model_id=model.id,
                rule="privacy",
                reason=(
                    f"Privacidad '{resolved_privacy}' no autorizada para '{model.id}' "
                    f"(solo permite: {sorted(str(p) for p in model.allowed_privacy_levels)})."
                ),
            )

        # 2. Required capabilities
        caps = model.capabilities
        if signals.requires_strict_json_schema and not caps.strict_json_schema:
            return RejectedCandidate(
                model_id=model.id,
                rule="capability",
                reason="No soporta strict_json_schema requerido por la petición.",
            )
        if signals.requires_json_mode and not (caps.json_mode or caps.strict_json_schema):
            return RejectedCandidate(
                model_id=model.id,
                rule="capability",
                reason="No soporta json_mode requerido por la petición.",
            )
        if signals.requires_tool_calling and not caps.tool_calling:
            return RejectedCandidate(
                model_id=model.id,
                rule="capability",
                reason="No soporta tool_calling requerido por la petición.",
            )
        if signals.requires_streaming and not caps.streaming:
            return RejectedCandidate(
                model_id=model.id,
                rule="capability",
                reason="No soporta streaming requerido por la petición.",
            )
        if signals.requires_vision and not caps.vision:
            return RejectedCandidate(
                model_id=model.id,
                rule="capability",
                reason="No soporta entrada multimodal (vision) requerida por la petición.",
            )

        # 3. Context window
        required_context = int(
            signals.input_tokens_estimate.max + signals.output_tokens_estimate.expected
        )
        if required_context > caps.max_context_tokens:
            return RejectedCandidate(
                model_id=model.id,
                rule="context_window",
                reason=(
                    f"Contexto estimado ({required_context} tokens) excede "
                    f"max_context_tokens ({caps.max_context_tokens})."
                ),
            )

        # 3b. Subscription quota
        if quota_status is not None and quota_status.exhausted:
            return RejectedCandidate(
                model_id=model.id,
                rule="quota",
                reason=(
                    f"Cuota de suscripción agotada ({quota_status.used}/{quota_status.limit} "
                    f"{quota_status.unit} en ventana '{quota_status.reset_window}')."
                ),
            )

        assume_warm = self._scheduler.is_model_warm(model) if self._scheduler else False
        queue_wait = (
            self._scheduler.estimate_wait_s(model, metadata.traffic_class)
            if self._scheduler
            else None
        )
        estimate = self._estimator.estimate(
            model, signals, assume_warm=assume_warm, queue_wait_s=queue_wait
        )

        # 4. Global & app budgets
        budget_check = self._budget_ledger.check_candidate(
            model=model,
            estimated_cost_eur=estimate.cost_eur.expected,
            app=resolved_app,
            snapshot=budget_snapshot,
        )
        if not budget_check.allowed:
            return RejectedCandidate(
                model_id=model.id,
                rule="budget",
                reason=budget_check.reason or "Supera el presupuesto configurado.",
            )

        # 5. Per-request explicit constraints
        if metadata.max_cost_eur is not None and estimate.cost_eur.expected > metadata.max_cost_eur:
            return RejectedCandidate(
                model_id=model.id,
                rule="max_cost",
                reason=(
                    f"Coste estimado ({estimate.cost_eur.expected:.4f} EUR) supera "
                    f"max_cost_eur ({metadata.max_cost_eur:.4f} EUR)."
                ),
            )

        if (
            metadata.max_latency_s is not None
            and estimate.latency_s.expected > metadata.max_latency_s
        ):
            return RejectedCandidate(
                model_id=model.id,
                rule="max_latency",
                reason=(
                    f"Latencia estimada ({estimate.latency_s.expected:.1f} s) supera "
                    f"max_latency_s ({metadata.max_latency_s:.1f} s)."
                ),
            )

        expected_quality = model.quality_profile.score_for(resolved_task)
        if metadata.min_quality is not None and expected_quality < metadata.min_quality:
            return RejectedCandidate(
                model_id=model.id,
                rule="min_quality",
                reason=(
                    f"Calidad esperada ({expected_quality:.2f}) inferior a "
                    f"min_quality ({metadata.min_quality:.2f})."
                ),
            )

        return EligibleCandidate(model=model, estimate=estimate)
