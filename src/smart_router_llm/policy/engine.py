"""Deterministic PolicyEngine with heuristic scorer and explainable Spanish rationales."""

from __future__ import annotations

import math

from smart_router_llm.analyzer.request_analyzer import RequestAnalyzer
from smart_router_llm.dispatcher.health import ModelHealthTracker
from smart_router_llm.dispatcher.queue import ModelAwareScheduler
from smart_router_llm.estimator.cost_latency import CostLatencyEstimator
from smart_router_llm.ledger.budget import BudgetLedger
from smart_router_llm.ledger.quota import QuotaTracker
from smart_router_llm.policy.base import EligibleCandidate, ScoredCandidate, Scorer
from smart_router_llm.policy.hard_rules import HardRulesFilter
from smart_router_llm.schemas.config import (
    ModelEntry,
    ModelRegistryConfig,
    PoliciesConfig,
    ScoringWeights,
)
from smart_router_llm.schemas.openai import ChatCompletionRequest
from smart_router_llm.schemas.routing import (
    CandidateEstimate,
    CostType,
    Priority,
    PrivacyLevel,
    RequestSignals,
    RoutingMetadata,
    RoutingPlan,
    TaskType,
)


class HeuristicScorer(Scorer):
    """Deterministic multi-criteria scorer combining quality, cost, speed, and complexity."""

    def __init__(self, policies: PoliciesConfig) -> None:
        self._policies = policies

    def score(
        self,
        candidates: list[EligibleCandidate],
        signals: RequestSignals,
        priority: Priority,
        task_type: TaskType,
    ) -> list[ScoredCandidate]:
        if not candidates:
            return []

        base_weights = self._policies.scoring_weights.get(
            priority, ScoringWeights(quality=0.45, cost=0.30, speed=0.25)
        )
        w_quality, w_cost, w_speed = base_weights.normalized()

        # In balanced mode, high complexity shifts weight modestly toward quality
        if priority == Priority.BALANCED and signals.complexity_score >= 0.65:
            shift = min(0.18, (signals.complexity_score - 0.55) * 0.4)
            w_quality = min(0.75, w_quality + shift)
            rem = 1.0 - w_quality
            orig_cs = max(w_cost + w_speed, 1e-6)
            w_cost = rem * (w_cost / orig_cs)
            w_speed = rem * (w_speed / orig_cs)

        max_cost = max((c.estimate.cost_eur.expected for c in candidates), default=0.0)
        soft_local_limit = self._policies.heuristics.soft_local_latency_limit_s

        scored: list[ScoredCandidate] = []
        for cand in candidates:
            quality = cand.model.quality_profile.score_for(task_type)

            # Language fit nudge
            if (
                signals.detected_language != "unknown"
                and signals.detected_language not in cand.model.capabilities.strong_languages
            ):
                quality = max(0.0, quality - 0.08)

            # Cost score in [0, 1] (free = 1.0)
            est_cost = cand.estimate.cost_eur.expected
            if est_cost <= 0.0:
                cost_score = 1.0
            elif max_cost > 0.0:
                cost_score = max(0.0, 1.0 - (est_cost / max_cost) * 0.85)
            else:
                cost_score = 1.0

            # Speed score in [0, 1] using smooth log-scale decay over seconds
            est_lat = max(0.05, cand.estimate.latency_s.expected)
            speed_score = 1.0 / (1.0 + math.log1p(est_lat) / 2.2)

            total = w_quality * quality + w_cost * cost_score + w_speed * speed_score

            # Penalize very slow local runs when priority is not cost
            latency_note = ""
            if (
                cand.model.cost.type == CostType.FREE_LOCAL
                and priority != Priority.COST
                and est_lat > soft_local_limit
            ):
                penalty = min(0.25, ((est_lat - soft_local_limit) / soft_local_limit) * 0.15)
                total = max(0.0, total - penalty)
                latency_note = " (penalizado por latencia local elevada)"

            reason = (
                f"Prioridad '{priority}', tarea '{task_type}', "
                f"complejidad {signals.complexity_score:.2f}: "
                f"calidad={quality:.2f}, coste≈{est_cost:.4f} EUR, latencia≈{est_lat:.1f} s"
                f"{latency_note}."
            )
            scored.append(
                ScoredCandidate(
                    candidate=cand,
                    expected_quality=round(quality, 3),
                    score=round(min(1.0, max(0.0, total)), 4),
                    reason=reason,
                )
            )

        # In cascade mode, try cheapest eligible model first (still respecting hard rules)
        if self._policies.escalation.cascade_mode and priority != Priority.QUALITY:
            scored.sort(
                key=lambda s: (
                    s.candidate.estimate.cost_eur.expected,
                    -s.score,
                    s.candidate.model.id,
                )
            )
        else:
            scored.sort(
                key=lambda s: (
                    -s.score,
                    s.candidate.estimate.cost_eur.expected,
                    s.candidate.model.id,
                )
            )
        return scored


class PolicyEngine:
    """Coordinates request analysis, alias resolution, hard filters, and candidate scoring."""

    def __init__(
        self,
        registry: ModelRegistryConfig,
        policies: PoliciesConfig,
        budget_ledger: BudgetLedger,
        quota_tracker: QuotaTracker | None = None,
        scheduler: ModelAwareScheduler | None = None,
        scorer: Scorer | None = None,
        health_tracker: ModelHealthTracker | None = None,
    ) -> None:
        self._registry = registry
        self._policies = policies
        self._budget_ledger = budget_ledger
        self._quota_tracker = quota_tracker
        self._analyzer = RequestAnalyzer(policies.heuristics)
        self._estimator = CostLatencyEstimator(policies.currency)
        self._hard_rules = HardRulesFilter(
            self._estimator,
            budget_ledger,
            scheduler=scheduler,
            health_tracker=health_tracker,
        )
        self._scorer = scorer or HeuristicScorer(policies)

    async def plan(
        self,
        request: ChatCompletionRequest,
        metadata: RoutingMetadata,
        authenticated_app: str,
    ) -> RoutingPlan:
        """Build an explainable RoutingPlan (ordered candidates + hard-rule rejections)."""
        resolved_app = metadata.app or authenticated_app
        app_cfg = next((a for a in self._policies.apps if a.name == resolved_app), None)

        alias = self._policies.aliases.get(request.model)
        is_passthrough = alias is None

        # Determine effective privacy (stricter wins between alias and metadata)
        privacy_rank = {
            PrivacyLevel.PUBLIC: 0,
            PrivacyLevel.PRIVATE: 1,
            PrivacyLevel.RESTRICTED: 2,
        }
        base_privacy = app_cfg.default_privacy if app_cfg else PrivacyLevel.PUBLIC
        if alias is not None and privacy_rank[alias.privacy] > privacy_rank[base_privacy]:
            base_privacy = alias.privacy
        if metadata.privacy is not None:
            if alias is not None and privacy_rank[alias.privacy] > privacy_rank[metadata.privacy]:
                resolved_privacy = alias.privacy
            else:
                resolved_privacy = metadata.privacy
        else:
            resolved_privacy = base_privacy

        # Determine effective priority
        if metadata.priority is not None:
            resolved_priority = metadata.priority
        elif alias is not None:
            resolved_priority = alias.priority
        elif app_cfg is not None:
            resolved_priority = app_cfg.default_priority
        else:
            resolved_priority = Priority.BALANCED

        signals = self._analyzer.analyze(request, metadata)
        resolved_task = metadata.task_type or signals.inferred_task_type
        budget_snapshot = await self._budget_ledger.get_snapshot(app=resolved_app)

        target_models: list[ModelEntry]
        if is_passthrough:
            direct_model = self._registry.get_model(request.model)
            target_models = [direct_model] if direct_model is not None else []
        else:
            target_models = list(self._registry.models)

        projected_tokens = int(
            signals.input_tokens_estimate.expected + signals.output_tokens_estimate.expected
        )
        quota_snapshot = (
            await self._quota_tracker.snapshot_all(target_models, projected_tokens=projected_tokens)
            if self._quota_tracker is not None
            else {}
        )

        eligible, rejected = self._hard_rules.filter(
            models=target_models,
            signals=signals,
            metadata=metadata,
            resolved_app=resolved_app,
            resolved_privacy=resolved_privacy,
            resolved_task=resolved_task,
            budget_snapshot=budget_snapshot,
            quota_snapshot=quota_snapshot,
        )

        scored = self._scorer.score(
            candidates=eligible,
            signals=signals,
            priority=resolved_priority,
            task_type=resolved_task,
        )

        candidates = [
            CandidateEstimate(
                model_id=item.candidate.model.id,
                provider=item.candidate.model.provider,
                cost_type=item.candidate.model.cost.type,
                estimated_cost_eur=item.candidate.estimate.cost_eur,
                estimated_latency_s=item.candidate.estimate.latency_s,
                latency_breakdown_s=item.candidate.estimate.latency_breakdown_s,
                expected_quality=item.expected_quality,
                score=item.score,
                reason=item.reason,
                contains_unverified_assumptions=item.candidate.estimate.contains_unverified_assumptions,
            )
            for item in scored
        ]

        summary_es = self._build_summary_es(
            requested_model=request.model,
            is_passthrough=is_passthrough,
            candidates=candidates,
            rejected_count=len(rejected),
            resolved_privacy=resolved_privacy,
        )

        return RoutingPlan(
            requested_model=request.model,
            resolved_app=resolved_app,
            resolved_privacy=resolved_privacy,
            resolved_priority=resolved_priority,
            resolved_task_type=resolved_task,
            is_passthrough=is_passthrough,
            signals=signals,
            candidates=candidates,
            rejected=rejected,
            summary_es=summary_es,
        )

    def _format_latency_range(self, low_s: float, high_s: float) -> str:
        if high_s >= 120.0:
            return f"~{low_s / 60.0:.1f}–{high_s / 60.0:.1f} min"
        return f"~{low_s:.1f}–{high_s:.1f} s"

    def _build_summary_es(
        self,
        requested_model: str,
        is_passthrough: bool,
        candidates: list[CandidateEstimate],
        rejected_count: int,
        resolved_privacy: PrivacyLevel,
    ) -> str:
        if not candidates:
            if is_passthrough and self._registry.get_model(requested_model) is None:
                return f"El modelo solicitado '{requested_model}' no existe en el registro YAML."
            return (
                f"Ningún modelo cumple las reglas activas para '{requested_model}' "
                f"(privacidad='{resolved_privacy}', {rejected_count} descartados)."
            )

        best = candidates[0]
        cost_str = (
            "gratis (local)"
            if best.cost_type == CostType.FREE_LOCAL
            else f"~{best.estimated_cost_eur.min:.4f}–{best.estimated_cost_eur.max:.4f} EUR"
        )
        lat_str = self._format_latency_range(
            best.estimated_latency_s.min, best.estimated_latency_s.max
        )
        if len(candidates) == 1:
            return f"Recomendado '{best.model_id}' ({cost_str}, {lat_str})."

        alt = candidates[1]
        alt_cost = (
            "gratis (local)"
            if alt.cost_type == CostType.FREE_LOCAL
            else f"~{alt.estimated_cost_eur.min:.4f}–{alt.estimated_cost_eur.max:.4f} EUR"
        )
        alt_lat = self._format_latency_range(
            alt.estimated_latency_s.min, alt.estimated_latency_s.max
        )
        return (
            f"Recomendado '{best.model_id}' ({cost_str}, {lat_str}); "
            f"alternativa '{alt.model_id}' ({alt_cost}, {alt_lat})."
        )
