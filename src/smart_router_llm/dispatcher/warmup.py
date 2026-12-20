"""Ollama startup preload and periodic keep-warm watchdog."""

from __future__ import annotations

import asyncio
import logging

from smart_router_llm.dispatcher.queue import ModelAwareScheduler
from smart_router_llm.providers.base import ProviderError
from smart_router_llm.providers.ollama import OllamaAdapter, ollama_model_matches
from smart_router_llm.schemas.config import ModelEntry, ModelRegistryConfig
from smart_router_llm.schemas.routing import TrafficClass

logger = logging.getLogger(__name__)


def select_ollama_preload_targets(registry: ModelRegistryConfig) -> list[ModelEntry]:
    """Select at most one enabled Ollama model per unique normalized endpoint."""
    seen_endpoints: set[str] = set()
    targets: list[ModelEntry] = []
    for model in registry.models:
        if not model.enabled or model.provider != "ollama":
            continue
        endpoint_key = model.resolved_endpoint.rstrip("/")
        if endpoint_key in seen_endpoints:
            continue
        seen_endpoints.add(endpoint_key)
        targets.append(model)
    return targets


async def warmup_ollama_target(
    model: ModelEntry,
    *,
    adapter: OllamaAdapter,
    scheduler: ModelAwareScheduler,
    keep_alive: int | str | None,
    force_if_loaded: bool = False,
) -> bool:
    """Ensure `model` is loaded in Ollama without evicting a different active model."""
    if scheduler.is_pool_busy(model):
        logger.debug("Omitiendo precarga de %s: pool ocupado.", model.id)
        return False

    loaded = await adapter.list_loaded_models(model.resolved_endpoint, auth=model.resolved_auth)
    target_already_loaded = any(ollama_model_matches(name, model.provider_model) for name in loaded)

    if target_already_loaded:
        if not force_if_loaded:
            scheduler.mark_model_warm(model)
            return True
    elif loaded:
        logger.info(
            "Omitiendo precarga de %s (%s): ya hay otro modelo cargado en %s (%s).",
            model.id,
            model.provider_model,
            model.resolved_endpoint,
            ", ".join(loaded),
        )
        return False

    async with scheduler.acquire(
        model,
        traffic_class=TrafficClass.BATCH,
        estimated_duration_s=model.performance.cold_load_s.expected,
    ):
        load_ms = await adapter.warmup(model, keep_alive=keep_alive)
        scheduler.mark_model_warm(model)

    logger.info(
        "Modelo Ollama precargado: %s (%s), load_ms=%s, keep_alive=%r",
        model.id,
        model.provider_model,
        load_ms,
        keep_alive,
    )
    return True


async def run_ollama_keep_warm_loop(
    *,
    registry: ModelRegistryConfig,
    adapter: OllamaAdapter,
    scheduler: ModelAwareScheduler,
    keep_alive: int | str | None,
    preload_on_startup: bool,
    interval_s: int,
    startup_retry_delays: tuple[float, ...] = (2.0, 4.0, 8.0, 15.0, 30.0),
) -> None:
    """Preload enabled Ollama models on startup and optionally keep them warm periodically."""
    if preload_on_startup:
        for target in select_ollama_preload_targets(registry):
            succeeded = False
            for attempt in range(len(startup_retry_delays) + 1):
                try:
                    await warmup_ollama_target(
                        target,
                        adapter=adapter,
                        scheduler=scheduler,
                        keep_alive=keep_alive,
                        force_if_loaded=True,
                    )
                    succeeded = True
                    break
                except ProviderError as exc:
                    if attempt >= len(startup_retry_delays):
                        logger.warning(
                            "No se pudo precargar %s (%s) tras %d intentos: %s",
                            target.id,
                            target.provider_model,
                            attempt + 1,
                            exc,
                        )
                        break
                    delay = startup_retry_delays[attempt]
                    logger.info(
                        "Ollama no disponible para precargar %s (%s); reintento en %.1fs: %s",
                        target.id,
                        target.provider_model,
                        delay,
                        exc,
                    )
                    await asyncio.sleep(delay)
                except Exception:
                    logger.exception(
                        "Error inesperado precargando modelo Ollama %s (%s).",
                        target.id,
                        target.provider_model,
                    )
                    break
            if not succeeded:
                continue

    if interval_s <= 0:
        return

    while True:
        await asyncio.sleep(interval_s)
        for target in select_ollama_preload_targets(registry):
            try:
                await warmup_ollama_target(
                    target,
                    adapter=adapter,
                    scheduler=scheduler,
                    keep_alive=keep_alive,
                    force_if_loaded=False,
                )
            except ProviderError as exc:
                logger.warning(
                    "Fallo en watchdog keep-warm para %s (%s): %s",
                    target.id,
                    target.provider_model,
                    exc,
                )
            except Exception:
                logger.exception(
                    "Error inesperado en watchdog keep-warm para %s (%s).",
                    target.id,
                    target.provider_model,
                )
