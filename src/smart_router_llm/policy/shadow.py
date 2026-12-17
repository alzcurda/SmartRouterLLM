"""Shadow mode evaluator running a candidate policy alongside production safely."""

from __future__ import annotations

import logging
from pathlib import Path

from smart_router_llm.dispatcher.queue import ModelAwareScheduler
from smart_router_llm.learning.classifier import LearnedRoutingArtifact
from smart_router_llm.ledger.budget import BudgetLedger
from smart_router_llm.ledger.quota import QuotaTracker
from smart_router_llm.policy.base import Scorer
from smart_router_llm.policy.engine import HeuristicScorer, PolicyEngine
from smart_router_llm.policy.learned_scorer import LearnedScorer
from smart_router_llm.schemas.config import (
    ModelRegistryConfig,
    PoliciesConfig,
    ShadowModeConfig,
)
from smart_router_llm.schemas.openai import ChatCompletionRequest
from smart_router_llm.schemas.routing import RoutingMetadata, RoutingPlan
from smart_router_llm.telemetry.store import TelemetryStore

logger = logging.getLogger(__name__)


def _build_shadow_scorer(shadow_policies: PoliciesConfig, shadow_cfg: ShadowModeConfig) -> Scorer:
    if shadow_cfg.scorer_type == "learned":
        path = Path(shadow_cfg.artifact_path)
        artifact = LearnedRoutingArtifact.load(path) if path.exists() else None
        return LearnedScorer(shadow_policies, artifact, blend_alpha=shadow_cfg.blend_alpha)
    return HeuristicScorer(shadow_policies)


class ShadowEvaluator:
    """Evaluates a candidate policy without altering production routing or failing requests."""

    def __init__(
        self,
        *,
        registry: ModelRegistryConfig,
        policies: PoliciesConfig,
        budget_ledger: BudgetLedger,
        quota_tracker: QuotaTracker,
        scheduler: ModelAwareScheduler,
        store: TelemetryStore,
    ) -> None:
        self._cfg = policies.shadow_mode
        self._store = store
        self._engine: PolicyEngine | None = None

        if self._cfg.enabled:
            shadow_policies = policies.model_copy(deep=True)
            if self._cfg.scoring_weights_override:
                shadow_policies.scoring_weights.update(self._cfg.scoring_weights_override)
            scorer = _build_shadow_scorer(shadow_policies, self._cfg)
            self._engine = PolicyEngine(
                registry=registry,
                policies=shadow_policies,
                budget_ledger=budget_ledger,
                quota_tracker=quota_tracker,
                scheduler=scheduler,
                scorer=scorer,
            )

    @property
    def enabled(self) -> bool:
        """Return True if shadow evaluation is active."""
        return self._cfg.enabled and self._engine is not None

    async def evaluate(
        self,
        *,
        decision_id: str,
        prod_plan: RoutingPlan,
        request: ChatCompletionRequest,
        metadata: RoutingMetadata,
        authenticated_app: str,
    ) -> None:
        """Run shadow policy and persist comparison; never raises into production path."""
        if not self.enabled or self._engine is None:
            return
        try:
            shadow_plan = await self._engine.plan(
                request=request,
                metadata=metadata,
                authenticated_app=authenticated_app,
            )
            prod_best = prod_plan.candidates[0] if prod_plan.candidates else None
            shadow_best = shadow_plan.candidates[0] if shadow_plan.candidates else None
            await self._store.save_shadow_evaluation(
                decision_id=decision_id,
                candidate_policy=self._cfg.candidate_policy_name,
                prod_model=prod_best.model_id if prod_best else None,
                shadow_model=shadow_best.model_id if shadow_best else None,
                prod_est_cost_eur=prod_best.estimated_cost_eur.expected if prod_best else 0.0,
                shadow_est_cost_eur=(
                    shadow_best.estimated_cost_eur.expected if shadow_best else 0.0
                ),
                prod_est_latency_s=prod_best.estimated_latency_s.expected if prod_best else 0.0,
                shadow_est_latency_s=(
                    shadow_best.estimated_latency_s.expected if shadow_best else 0.0
                ),
                shadow_reason=shadow_best.reason if shadow_best else shadow_plan.summary_es,
            )
        except Exception:
            logger.exception(
                "Error en shadow mode para decision_id=%s (ignorado en producción).",
                decision_id,
            )
