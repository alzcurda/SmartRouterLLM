"""LearnedScorer blending auditable logistic predictions with graceful fallback to heuristics."""

from __future__ import annotations

import logging
import math

from smart_router_llm.learning.classifier import LearnedRoutingArtifact
from smart_router_llm.policy.base import EligibleCandidate, ScoredCandidate, Scorer
from smart_router_llm.policy.engine import HeuristicScorer
from smart_router_llm.schemas.config import PoliciesConfig, ScoringWeights
from smart_router_llm.schemas.routing import CostType, Priority, RequestSignals, TaskType

logger = logging.getLogger(__name__)


class LearnedScorer(Scorer):
    """Pluggable Scorer using a trained LearnedRoutingArtifact with safe heuristic fallback."""

    def __init__(
        self,
        policies: PoliciesConfig,
        artifact: LearnedRoutingArtifact | None,
        *,
        blend_alpha: float = 0.65,
    ) -> None:
        self._policies = policies
        self._artifact = artifact
        self._blend_alpha = min(1.0, max(0.0, blend_alpha))
        self._fallback = HeuristicScorer(policies)

    def score(
        self,
        candidates: list[EligibleCandidate],
        signals: RequestSignals,
        priority: Priority,
        task_type: TaskType,
    ) -> list[ScoredCandidate]:
        if not candidates or self._artifact is None or not self._artifact.models:
            return self._fallback.score(candidates, signals, priority, task_type)

        try:
            return self._score_with_artifact(candidates, signals, priority, task_type)
        except Exception:
            logger.exception("LearnedScorer falló; degradando a HeuristicScorer.")
            return self._fallback.score(candidates, signals, priority, task_type)

    def _score_with_artifact(
        self,
        candidates: list[EligibleCandidate],
        signals: RequestSignals,
        priority: Priority,
        task_type: TaskType,
    ) -> list[ScoredCandidate]:
        assert self._artifact is not None
        base_weights = self._policies.scoring_weights.get(
            priority, ScoringWeights(quality=0.45, cost=0.30, speed=0.25)
        )
        w_quality, w_cost, w_speed = base_weights.normalized()
        max_cost = max((c.estimate.cost_eur.expected for c in candidates), default=0.0)
        soft_local_limit = self._policies.heuristics.soft_local_latency_limit_s

        scored: list[ScoredCandidate] = []
        for cand in candidates:
            prior_q = cand.model.quality_profile.score_for(task_type)
            pred_prob = self._artifact.predict_success_prob(cand.model.id, signals, task_type)
            if pred_prob is not None:
                quality = self._blend_alpha * pred_prob + (1.0 - self._blend_alpha) * prior_q
                ml_note = f", P(ok)={pred_prob:.2f} [learned]"
            else:
                quality = prior_q
                ml_note = " [prior]"

            est_cost = cand.estimate.cost_eur.expected
            if est_cost <= 0.0:
                cost_score = 1.0
            elif max_cost > 0.0:
                cost_score = max(0.0, 1.0 - (est_cost / max_cost) * 0.85)
            else:
                cost_score = 1.0

            est_lat = max(0.05, cand.estimate.latency_s.expected)
            speed_score = 1.0 / (1.0 + math.log1p(est_lat) / 2.2)
            total = w_quality * quality + w_cost * cost_score + w_speed * speed_score

            if (
                cand.model.cost.type == CostType.FREE_LOCAL
                and priority != Priority.COST
                and est_lat > soft_local_limit
            ):
                penalty = min(0.25, ((est_lat - soft_local_limit) / soft_local_limit) * 0.15)
                total = max(0.0, total - penalty)

            reason = (
                f"LearnedScorer prioridad '{priority}', tarea '{task_type}': "
                f"calidad={quality:.2f}{ml_note}, coste≈{est_cost:.4f} EUR, "
                f"latencia≈{est_lat:.1f} s."
            )
            scored.append(
                ScoredCandidate(
                    candidate=cand,
                    expected_quality=round(quality, 3),
                    score=round(min(1.0, max(0.0, total)), 4),
                    reason=reason,
                )
            )

        scored.sort(
            key=lambda s: (
                -s.score,
                s.candidate.estimate.cost_eur.expected,
                s.candidate.model.id,
            )
        )
        return scored
