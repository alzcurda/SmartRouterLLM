"""In-memory model health tracker, circuit breaker, and probe error classification."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from smart_router_llm.providers.base import ProviderError
from smart_router_llm.schemas.config import EscalationConfig

_QUOTA_MARKERS = (
    "exceeded your current quota",
    "check your plan and billing",
    "limit: 0",
    "insufficient_quota",
    "quota exceeded",
)


def is_quota_exhausted_error(exc: ProviderError) -> bool:
    """Return True if a 429 error comes from upstream quota/billing exhaustion (not local RPM)."""
    if exc.http_status != 429:
        return False
    msg = str(exc).lower()
    if "límite local de" in msg:
        return False
    return any(marker in msg for marker in _QUOTA_MARKERS)


def classify_probe_error(
    exc: ProviderError,
) -> tuple[Literal["unavailable", "no_quota", "degraded"], bool]:
    """Classify a probe failure into persisted health status and whether to auto-disable."""
    if exc.http_status == 404:
        return ("unavailable", True)
    if is_quota_exhausted_error(exc):
        return ("no_quota", True)
    return ("degraded", False)


@dataclass(slots=True)
class _ModelCircuitState:
    permanent_unavailable: bool = False
    cooldown_until: float = 0.0
    cooldown_reason: str | None = None
    consecutive_transient_failures: int = 0
    state_label: str = "healthy"


class ModelHealthTracker:
    """In-memory circuit breaker protecting traffic from broken, exhausted, or overloaded models."""

    def __init__(
        self,
        cfg: EscalationConfig,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._cfg = cfg
        self._clock = clock
        self._states: dict[str, _ModelCircuitState] = {}

    def is_blocked(self, model_id: str) -> tuple[bool, str | None, float]:
        """Return `(blocked, reason, remaining_s)` (-1.0 for permanent unavailability)."""
        if not self._cfg.circuit_breaker_enabled:
            return (False, None, 0.0)
        state = self._states.get(model_id)
        if state is None:
            return (False, None, 0.0)
        if state.permanent_unavailable:
            return (True, state.cooldown_reason, -1.0)
        now = self._clock()
        if now < state.cooldown_until:
            return (True, state.cooldown_reason, round(state.cooldown_until - now, 1))
        if state.cooldown_until > 0.0:
            state.cooldown_until = 0.0
            state.cooldown_reason = None
            state.state_label = "healthy"
        return (False, None, 0.0)

    def record_success(self, model_id: str) -> None:
        """Clear any failure counters or cooldown after a successful upstream call."""
        self._states.pop(model_id, None)

    def record_failure(
        self,
        model_id: str,
        exc: ProviderError,
    ) -> Literal["permanent", "quota_cooldown", "transient_cooldown", "none"]:
        """Update circuit breaker state after an upstream failure and return action taken."""
        if not self._cfg.circuit_breaker_enabled:
            return "none"

        state = self._states.setdefault(model_id, _ModelCircuitState())
        summary = str(exc).strip()[:200] or type(exc).__name__

        if exc.http_status == 404:
            state.permanent_unavailable = True
            state.cooldown_until = 0.0
            state.cooldown_reason = f"HTTP 404: {summary}"
            state.consecutive_transient_failures = 0
            state.state_label = "unavailable"
            return "permanent"

        if is_quota_exhausted_error(exc):
            state.cooldown_until = self._clock() + self._cfg.quota_cooldown_s
            state.cooldown_reason = f"Cuota agotada (HTTP 429): {summary}"
            state.consecutive_transient_failures = 0
            state.state_label = "no_quota"
            return "quota_cooldown"

        is_transient = exc.error_code in {"timeout", "provider_error", "rate_limited"} and (
            exc.http_status in {429, 503, 504} or exc.http_status is None or exc.http_status >= 500
        )
        if is_transient:
            state.consecutive_transient_failures += 1
            if state.consecutive_transient_failures >= self._cfg.transient_failure_threshold:
                state.cooldown_until = self._clock() + self._cfg.transient_cooldown_s
                state.cooldown_reason = f"Fallos transitorios repetidos: {summary}"
                state.consecutive_transient_failures = 0
                state.state_label = "degraded"
                return "transient_cooldown"
        return "none"

    def clear(self, model_id: str) -> None:
        """Reset health state for `model_id` (e.g. after manual probe or re-enable)."""
        self._states.pop(model_id, None)

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Return currently blocked/cooling models with remaining seconds."""
        if not self._cfg.circuit_breaker_enabled:
            return {}
        now = self._clock()
        out: dict[str, dict[str, Any]] = {}
        for model_id in list(self._states.keys()):
            blocked, reason, remaining = self.is_blocked(model_id)
            if not blocked:
                continue
            state = self._states[model_id]
            out[model_id] = {
                "state": state.state_label,
                "reason": reason,
                "remaining_s": remaining,
                "checked_at": now,
            }
        return out
