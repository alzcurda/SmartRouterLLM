"""Subscription quota tracking for models with `cost.type == subscription_quota`."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from smart_router_llm.schemas.config import ModelEntry, QuotaConfig
from smart_router_llm.schemas.routing import CostType
from smart_router_llm.telemetry.store import TelemetryStore


@dataclass(slots=True)
class QuotaStatus:
    """Remaining quota snapshot for a subscription_quota model."""

    model_id: str
    unit: str
    limit: int
    used: int
    remaining: int
    reset_window: str
    exhausted: bool


def _window_start_iso(quota: QuotaConfig, now: datetime) -> str:
    if quota.reset_window == "daily":
        return now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
    if quota.reset_window == "monthly":
        return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0).isoformat()
    hours = quota.reset_hours or 24
    return (now - timedelta(hours=hours)).isoformat()


class QuotaTracker:
    """Evaluates remaining request/token quotas for subscription-based models."""

    def __init__(self, store: TelemetryStore) -> None:
        self._store = store

    async def get_status(
        self,
        model: ModelEntry,
        *,
        projected_tokens: int = 0,
        now: datetime | None = None,
    ) -> QuotaStatus | None:
        """Compute current quota status for `model`, or None if not quota-based."""
        if model.cost.type != CostType.SUBSCRIPTION_QUOTA or model.cost.quota is None:
            return None

        quota = model.cost.quota
        current = now or datetime.now(UTC)
        since_iso = _window_start_iso(quota, current)
        req_count, total_tokens = await self._store.get_model_usage_since(model.id, since_iso)

        if quota.unit == "requests":
            used = req_count
            projected = used + 1
        else:
            used = total_tokens
            projected = used + max(1, projected_tokens)

        remaining = max(0, quota.limit - used)
        exhausted = projected > quota.limit
        return QuotaStatus(
            model_id=model.id,
            unit=quota.unit,
            limit=quota.limit,
            used=used,
            remaining=remaining,
            reset_window=quota.reset_window,
            exhausted=exhausted,
        )

    async def snapshot_all(
        self,
        models: list[ModelEntry],
        *,
        projected_tokens: int = 0,
        now: datetime | None = None,
    ) -> dict[str, QuotaStatus]:
        """Return quota statuses keyed by model_id for all subscription_quota models."""
        result: dict[str, QuotaStatus] = {}
        for model in models:
            status = await self.get_status(model, projected_tokens=projected_tokens, now=now)
            if status is not None:
                result[model.id] = status
        return result
