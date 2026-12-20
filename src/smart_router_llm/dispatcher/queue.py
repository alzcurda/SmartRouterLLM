"""Priority queue and model-affinity scheduler for local Ollama and concurrent cloud models."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from smart_router_llm.schemas.config import ModelEntry, QueueConfig
from smart_router_llm.schemas.routing import EstimateRange, TrafficClass

_TRAFFIC_PRIORITY: dict[TrafficClass, int] = {
    TrafficClass.INTERACTIVE: 0,
    TrafficClass.NORMAL: 1,
    TrafficClass.BATCH: 2,
}


class QueueFullError(Exception):
    """Raised when a pool queue has reached its configured max_queue_size."""


@dataclass
class _QueuedWaiter:
    model_id: str
    provider_model: str
    traffic_class: TrafficClass
    estimated_duration_s: float
    enqueued_at: float
    seq: int
    future: asyncio.Future[None]
    cancelled: bool = False


@dataclass
class _PoolState:
    max_concurrency: int
    active_count: int = 0
    active_estimated_s: float = 0.0
    last_loaded_model: str | None = None
    same_model_streak: int = 0
    waiters: list[_QueuedWaiter] = field(default_factory=list)


class ModelAwareScheduler:
    """In-process asyncio scheduler with traffic priorities and Ollama warm-model grouping."""

    def __init__(self, config: QueueConfig | None = None) -> None:
        self._config = config or QueueConfig()
        self._pools: dict[str, _PoolState] = {}
        self._seq = 0

    def _pool_key(self, model: ModelEntry) -> str:
        # Local Ollama instances share a single RAM/CPU slot per endpoint to avoid reload thrashing
        if model.provider == "ollama":
            return f"ollama:{model.resolved_endpoint.rstrip('/')}"
        return f"model:{model.id}"

    def _get_pool(self, model: ModelEntry) -> _PoolState:
        key = self._pool_key(model)
        pool = self._pools.get(key)
        if pool is None:
            concurrency = 1 if model.provider == "ollama" else max(1, model.limits.max_concurrency)
            pool = _PoolState(max_concurrency=concurrency)
            self._pools[key] = pool
        return pool

    def is_model_warm(self, model: ModelEntry) -> bool:
        """Return True if `model` is the most recently loaded model on its Ollama endpoint."""
        if model.provider != "ollama":
            return True
        pool = self._pools.get(self._pool_key(model))
        return pool is not None and pool.last_loaded_model == model.provider_model

    def mark_model_warm(self, model: ModelEntry) -> None:
        """Record `model` as the currently loaded warm model on its Ollama endpoint."""
        if model.provider != "ollama":
            return
        pool = self._get_pool(model)
        pool.last_loaded_model = model.provider_model

    def is_pool_busy(self, model: ModelEntry) -> bool:
        """Return True if the model's pool has an active request or queued waiter."""
        pool = self._pools.get(self._pool_key(model))
        return bool(
            pool is not None
            and (pool.active_count > 0 or any(not w.cancelled for w in pool.waiters))
        )

    def estimate_wait_s(
        self, model: ModelEntry, traffic_class: TrafficClass = TrafficClass.NORMAL
    ) -> EstimateRange:
        """Estimate queued wait range in seconds for a request targeting `model`."""
        if not self._config.enabled:
            return EstimateRange(min=0.0, expected=0.0, max=0.0)
        pool = self._pools.get(self._pool_key(model))
        if pool is None or pool.active_count < pool.max_concurrency:
            return EstimateRange(min=0.0, expected=0.0, max=0.0)

        my_prio = _TRAFFIC_PRIORITY[traffic_class]
        ahead_s = pool.active_estimated_s / max(1, pool.max_concurrency)
        for waiter in pool.waiters:
            if waiter.cancelled:
                continue
            w_prio = _TRAFFIC_PRIORITY[waiter.traffic_class]
            if w_prio <= my_prio:
                ahead_s += waiter.estimated_duration_s / max(1, pool.max_concurrency)

        return EstimateRange(
            min=round(max(0.0, ahead_s * 0.5), 2),
            expected=round(max(0.0, ahead_s), 2),
            max=round(max(0.0, ahead_s * 1.6), 2),
        )

    @asynccontextmanager
    async def acquire(
        self,
        model: ModelEntry,
        *,
        traffic_class: TrafficClass = TrafficClass.NORMAL,
        estimated_duration_s: float = 5.0,
    ) -> AsyncIterator[int]:
        """Acquire an execution slot for `model`, yielding queue wait time in milliseconds."""
        if not self._config.enabled:
            yield 0
            return

        pool = self._get_pool(model)
        started_wait = time.perf_counter()

        if pool.active_count < pool.max_concurrency and not pool.waiters:
            pool.active_count += 1
            pool.active_estimated_s += estimated_duration_s
            self._record_model_start(pool, model)
            try:
                yield 0
            finally:
                self._release(pool, estimated_duration_s)
            return

        active_waiters = sum(1 for w in pool.waiters if not w.cancelled)
        if active_waiters >= self._config.max_queue_size:
            raise QueueFullError(
                f"Cola llena para '{model.id}' "
                f"({self._config.max_queue_size} peticiones en espera)."
            )

        loop = asyncio.get_running_loop()
        self._seq += 1
        waiter = _QueuedWaiter(
            model_id=model.id,
            provider_model=model.provider_model,
            traffic_class=traffic_class,
            estimated_duration_s=estimated_duration_s,
            enqueued_at=started_wait,
            seq=self._seq,
            future=loop.create_future(),
        )
        pool.waiters.append(waiter)

        try:
            await waiter.future
        except BaseException:
            waiter.cancelled = True
            if waiter in pool.waiters:
                pool.waiters.remove(waiter)
            # If slot was already handed off right before cancellation, release it cleanly
            if waiter.future.done() and not waiter.future.cancelled():
                self._release(pool, estimated_duration_s)
            raise

        waited_ms = int(round((time.perf_counter() - started_wait) * 1000.0))
        try:
            yield waited_ms
        finally:
            self._release(pool, estimated_duration_s)

    def _record_model_start(self, pool: _PoolState, model: ModelEntry) -> None:
        if model.provider != "ollama":
            return
        if pool.last_loaded_model == model.provider_model:
            pool.same_model_streak += 1
        else:
            pool.last_loaded_model = model.provider_model
            pool.same_model_streak = 1

    def _pick_next_waiter(self, pool: _PoolState) -> _QueuedWaiter | None:
        pool.waiters = [w for w in pool.waiters if not w.cancelled]
        if not pool.waiters:
            return None

        # 1. Always serve the highest priority tier present (INTERACTIVE > NORMAL > BATCH)
        best_prio = min(_TRAFFIC_PRIORITY[w.traffic_class] for w in pool.waiters)
        tier = [w for w in pool.waiters if _TRAFFIC_PRIORITY[w.traffic_class] == best_prio]

        # 2. Within that tier, prefer the currently warm model to avoid Ollama reloads
        #    unless the starvation guard (max_same_model_streak) has been reached.
        chosen: _QueuedWaiter | None = None
        if (
            pool.last_loaded_model is not None
            and pool.same_model_streak < self._config.max_same_model_streak
        ):
            warm_matches = [w for w in tier if w.provider_model == pool.last_loaded_model]
            if warm_matches:
                chosen = min(warm_matches, key=lambda w: w.seq)

        if chosen is None:
            chosen = min(tier, key=lambda w: w.seq)

        pool.waiters.remove(chosen)
        return chosen

    def _release(self, pool: _PoolState, finished_duration_s: float) -> None:
        pool.active_count = max(0, pool.active_count - 1)
        pool.active_estimated_s = max(0.0, pool.active_estimated_s - finished_duration_s)

        while pool.active_count < pool.max_concurrency:
            nxt = self._pick_next_waiter(pool)
            if nxt is None:
                break
            if nxt.future.done():
                continue
            pool.active_count += 1
            pool.active_estimated_s += nxt.estimated_duration_s
            if pool.last_loaded_model == nxt.provider_model:
                pool.same_model_streak += 1
            else:
                pool.last_loaded_model = nxt.provider_model
                pool.same_model_streak = 1
            nxt.future.set_result(None)

    def stats(self) -> dict[str, Any]:
        """Return live concurrency, queue depth, and warm-model state per pool."""
        pools_info: dict[str, Any] = {}
        total_active = 0
        total_queued = 0
        for key, pool in self._pools.items():
            queued = sum(1 for w in pool.waiters if not w.cancelled)
            total_active += pool.active_count
            total_queued += queued
            pools_info[key] = {
                "max_concurrency": pool.max_concurrency,
                "active": pool.active_count,
                "queued": queued,
                "warm_model": pool.last_loaded_model,
                "same_model_streak": pool.same_model_streak,
            }
        return {
            "enabled": self._config.enabled,
            "total_active": total_active,
            "total_queued": total_queued,
            "pools": pools_info,
        }
