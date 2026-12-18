"""In-memory per-model requests-per-minute limiter and same-model retry backoff helpers."""

from __future__ import annotations

import asyncio
import random
import time
from collections import deque
from collections.abc import Callable

from smart_router_llm.providers.base import ProviderRateLimitError
from smart_router_llm.schemas.config import EscalationConfig, ModelEntry

_WINDOW_S = 60.0


class LocalRateLimitError(ProviderRateLimitError):
    """Raised when the local in-memory requests/min limit blocks before calling upstream."""


class ModelRateLimiter:
    """Sliding-window limiter enforcing `limits.requests_per_minute` per registry model id.

    State lives only in memory (a deque of timestamps per model), so it costs a few
    hundred bytes per model and resets on restart. Limits are read from the model entry
    on every call, so hot-reloaded registries take effect immediately.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._events: dict[str, deque[float]] = {}
        self._lock = asyncio.Lock()

    def _prune(self, events: deque[float], now: float) -> None:
        while events and now - events[0] >= _WINDOW_S:
            events.popleft()

    async def acquire(self, model: ModelEntry, max_wait_s: float) -> float:
        """Reserve one request slot for `model`, waiting up to `max_wait_s` if saturated.

        Returns the seconds actually waited. Raises `ProviderRateLimitError` (code
        `rate_limited`) when the next free slot is further away than `max_wait_s`, so the
        dispatcher can fall back to the next candidate instead of blocking.
        """
        rpm = model.limits.requests_per_minute
        if rpm is None:
            return 0.0

        waited = 0.0
        while True:
            async with self._lock:
                now = self._clock()
                events = self._events.setdefault(model.id, deque())
                self._prune(events, now)
                if len(events) < rpm:
                    events.append(now)
                    return waited
                wait_s = _WINDOW_S - (now - events[0])

            if waited + wait_s > max_wait_s:
                raise LocalRateLimitError(
                    f"Límite local de {rpm} peticiones/min alcanzado para '{model.id}' "
                    f"(próximo hueco en {wait_s:.1f} s > espera máxima "
                    f"{max_wait_s - waited:.1f} s).",
                    http_status=429,
                )
            await asyncio.sleep(wait_s)
            waited += wait_s

    def usage(self, model_id: str) -> int:
        """Return requests counted in the current 60 s window for `model_id`."""
        events = self._events.get(model_id)
        if not events:
            return 0
        self._prune(events, self._clock())
        return len(events)


def backoff_delay_s(cfg: EscalationConfig, retry_index: int) -> float:
    """Exponential backoff with equal jitter: random in [c/2, c], c = min(max, base * 2**i)."""
    ceiling = min(cfg.backoff_max_s, cfg.backoff_base_s * (2**retry_index))
    if ceiling <= 0.0:
        return 0.0
    return random.uniform(ceiling / 2.0, ceiling)


def should_retry_same_model(cfg: EscalationConfig, http_status: int | None) -> bool:
    """Return True if an upstream HTTP status warrants retrying the same model."""
    return http_status is not None and http_status in cfg.retry_same_model_on_status
