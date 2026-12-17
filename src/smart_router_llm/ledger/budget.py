"""Budget enforcement and real cost computation in base currency (EUR)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime

from smart_router_llm.schemas.config import BudgetLimits, CurrencyConfig, ModelEntry, PoliciesConfig
from smart_router_llm.schemas.routing import CostType
from smart_router_llm.telemetry.store import TelemetryStore

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class BudgetSnapshot:
    """Current daily and monthly spend for global and app scopes."""

    global_daily_eur: float
    global_monthly_eur: float
    app_daily_eur: float
    app_monthly_eur: float


@dataclass(slots=True)
class BudgetCheckResult:
    """Outcome of checking a candidate's estimated cost against active budgets."""

    allowed: bool
    warning: bool = False
    reason: str | None = None


def calculate_cost_eur(
    model: ModelEntry,
    input_tokens: int,
    output_tokens: int,
    currency: CurrencyConfig,
) -> float:
    """Calculate monetary cost in base currency (EUR) for a given token usage."""
    if model.cost.type == CostType.FREE_LOCAL:
        return 0.0
    if model.cost.type == CostType.SUBSCRIPTION_QUOTA:
        return currency.to_base(model.cost.marginal_cost_per_request, model.cost.currency)

    raw_cost = (input_tokens / 1_000_000.0) * model.cost.input_per_1m_tokens + (
        output_tokens / 1_000_000.0
    ) * model.cost.output_per_1m_tokens
    return currency.to_base(raw_cost, model.cost.currency)


class BudgetLedger:
    """Checks global and per-application daily/monthly spend limits."""

    def __init__(self, store: TelemetryStore, policies: PoliciesConfig) -> None:
        self._store = store
        self._policies = policies

    async def get_snapshot(self, app: str, now: datetime | None = None) -> BudgetSnapshot:
        """Query current UTC day and UTC month spend from SQLite."""
        current = now or datetime.now(UTC)
        day_start = current.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        month_start = current.replace(day=1, hour=0, minute=0, second=0, microsecond=0).isoformat()

        global_daily = await self._store.get_spend_eur(day_start)
        global_monthly = await self._store.get_spend_eur(month_start)
        app_daily = await self._store.get_spend_eur(day_start, app=app)
        app_monthly = await self._store.get_spend_eur(month_start, app=app)

        return BudgetSnapshot(
            global_daily_eur=global_daily,
            global_monthly_eur=global_monthly,
            app_daily_eur=app_daily,
            app_monthly_eur=app_monthly,
        )

    def check_candidate(
        self,
        model: ModelEntry,
        estimated_cost_eur: float,
        app: str,
        snapshot: BudgetSnapshot,
    ) -> BudgetCheckResult:
        """Evaluate whether a candidate respects configured global and app budgets."""
        if model.cost.type == CostType.FREE_LOCAL or estimated_cost_eur <= 0.0:
            return BudgetCheckResult(allowed=True)

        global_limits = self._policies.budgets.global_budget
        global_check = self._check_scope(
            scope_label="global",
            limits=global_limits,
            daily_spent=snapshot.global_daily_eur,
            monthly_spent=snapshot.global_monthly_eur,
            projected_cost=estimated_cost_eur,
        )
        if not global_check.allowed:
            return global_check

        app_limits = self._policies.budgets.by_app.get(app)
        warning = global_check.warning
        if app_limits is not None:
            app_check = self._check_scope(
                scope_label=f"app '{app}'",
                limits=app_limits,
                daily_spent=snapshot.app_daily_eur,
                monthly_spent=snapshot.app_monthly_eur,
                projected_cost=estimated_cost_eur,
            )
            if not app_check.allowed:
                return app_check
            warning = warning or app_check.warning

        return BudgetCheckResult(allowed=True, warning=warning)

    def _check_scope(
        self,
        scope_label: str,
        limits: BudgetLimits,
        daily_spent: float,
        monthly_spent: float,
        projected_cost: float,
    ) -> BudgetCheckResult:
        warning = False
        if limits.daily_eur is not None:
            projected_daily = daily_spent + projected_cost
            if projected_daily > limits.daily_eur:
                msg = (
                    f"Supera presupuesto diario {scope_label} "
                    f"({projected_daily:.4f} EUR > {limits.daily_eur:.2f} EUR)"
                )
                if limits.hard_block:
                    return BudgetCheckResult(allowed=False, warning=True, reason=msg)
                logger.warning("Budget soft warning: %s", msg)
                warning = True
            elif (
                limits.daily_eur > 0 and projected_daily >= limits.daily_eur * limits.warn_at_ratio
            ):
                logger.warning(
                    "Presupuesto diario %s al %.0f%% (%.4f / %.2f EUR)",
                    scope_label,
                    (projected_daily / limits.daily_eur) * 100.0,
                    projected_daily,
                    limits.daily_eur,
                )
                warning = True

        if limits.monthly_eur is not None:
            projected_monthly = monthly_spent + projected_cost
            if projected_monthly > limits.monthly_eur:
                msg = (
                    f"Supera presupuesto mensual {scope_label} "
                    f"({projected_monthly:.4f} EUR > {limits.monthly_eur:.2f} EUR)"
                )
                if limits.hard_block:
                    return BudgetCheckResult(allowed=False, warning=True, reason=msg)
                logger.warning("Budget soft warning: %s", msg)
                warning = True
            elif (
                limits.monthly_eur > 0
                and projected_monthly >= limits.monthly_eur * limits.warn_at_ratio
            ):
                logger.warning(
                    "Presupuesto mensual %s al %.0f%% (%.4f / %.2f EUR)",
                    scope_label,
                    (projected_monthly / limits.monthly_eur) * 100.0,
                    projected_monthly,
                    limits.monthly_eur,
                )
                warning = True

        return BudgetCheckResult(allowed=True, warning=warning)
