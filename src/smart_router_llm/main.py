"""FastAPI application factory, lifecycle management, and Uvicorn entrypoint."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI

from smart_router_llm import __version__
from smart_router_llm.api.routes import router as api_router
from smart_router_llm.config.catalog import DynamicCatalogManager
from smart_router_llm.config.loader import (
    compute_policy_version,
    load_model_registry,
    load_policies,
)
from smart_router_llm.dispatcher.executor import RequestDispatcher
from smart_router_llm.dispatcher.health import ModelHealthTracker
from smart_router_llm.dispatcher.queue import ModelAwareScheduler
from smart_router_llm.dispatcher.warmup import run_ollama_keep_warm_loop
from smart_router_llm.learning.calibrator import apply_calibrations_to_registry
from smart_router_llm.learning.classifier import LearnedRoutingArtifact
from smart_router_llm.ledger.budget import BudgetLedger
from smart_router_llm.ledger.quota import QuotaTracker
from smart_router_llm.policy.base import Scorer
from smart_router_llm.policy.engine import HeuristicScorer, PolicyEngine
from smart_router_llm.policy.learned_scorer import LearnedScorer
from smart_router_llm.policy.shadow import ShadowEvaluator
from smart_router_llm.providers.ollama import OllamaAdapter
from smart_router_llm.providers.registry import ProviderRegistry
from smart_router_llm.schemas.config import (
    ModelRegistryConfig,
    PoliciesConfig,
    RuntimeSettings,
)
from smart_router_llm.telemetry.store import TelemetryStore


def create_app(
    *,
    settings: RuntimeSettings | None = None,
    registry: ModelRegistryConfig | None = None,
    policies: PoliciesConfig | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Build and configure a FastAPI Smart Router LLM instance."""
    cfg = settings or RuntimeSettings()
    logging.basicConfig(
        level=getattr(logging, cfg.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    loaded_registry = (
        registry
        if registry is not None
        else load_model_registry(cfg.models_config, allow_missing=True)
    )
    loaded_policies = (
        policies if policies is not None else load_policies(cfg.policies_config, allow_missing=True)
    )
    policy_version = compute_policy_version(loaded_policies)
    store = TelemetryStore(cfg.db_path)
    owns_client = http_client is None
    client = http_client or httpx.AsyncClient()

    loaded_artifact: LearnedRoutingArtifact | None = None
    if loaded_policies.learning.scorer_type == "learned":
        art_path = Path(loaded_policies.learning.artifact_path)
        if art_path.exists():
            loaded_artifact = LearnedRoutingArtifact.load(art_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await store.initialize()
        health_tracker = ModelHealthTracker(loaded_policies.escalation)
        catalog = DynamicCatalogManager(
            store=store,
            registry=loaded_registry,
            http_client=client,
            health_tracker=health_tracker,
        )
        await catalog.initialize()
        if loaded_policies.learning.auto_load_calibrations:
            saved_cals = await store.get_calibrations()
            if saved_cals:
                apply_calibrations_to_registry(loaded_registry, saved_cals)

        active_scorer: Scorer
        if loaded_policies.learning.scorer_type == "learned":
            active_scorer = LearnedScorer(
                loaded_policies,
                loaded_artifact,
                blend_alpha=loaded_policies.learning.blend_alpha,
            )
        else:
            active_scorer = HeuristicScorer(loaded_policies)

        scheduler = ModelAwareScheduler(loaded_policies.queue)
        budget_ledger = BudgetLedger(store=store, policies=loaded_policies)
        quota_tracker = QuotaTracker(store=store)
        policy_engine = PolicyEngine(
            registry=loaded_registry,
            policies=loaded_policies,
            budget_ledger=budget_ledger,
            quota_tracker=quota_tracker,
            scheduler=scheduler,
            scorer=active_scorer,
            health_tracker=health_tracker,
        )
        shadow_evaluator = ShadowEvaluator(
            registry=loaded_registry,
            policies=loaded_policies,
            budget_ledger=budget_ledger,
            quota_tracker=quota_tracker,
            scheduler=scheduler,
            store=store,
        )
        providers = ProviderRegistry(client=client, ollama_keep_alive=cfg.ollama_keep_alive)
        dispatcher = RequestDispatcher(
            registry=loaded_registry,
            policies=loaded_policies,
            providers=providers,
            store=store,
            policy_version=policy_version,
            scheduler=scheduler,
            health_tracker=health_tracker,
            on_permanent_unavailable=catalog.mark_model_permanently_unavailable,
        )

        app.state.settings = cfg
        app.state.registry = loaded_registry
        app.state.catalog = catalog
        app.state.health_tracker = health_tracker
        app.state.policies = loaded_policies
        app.state.policy_version = policy_version
        app.state.store = store
        app.state.scheduler = scheduler
        app.state.budget_ledger = budget_ledger
        app.state.quota_tracker = quota_tracker
        app.state.policy_engine = policy_engine
        app.state.shadow_evaluator = shadow_evaluator
        app.state.providers = providers
        app.state.dispatcher = dispatcher

        warmup_task: asyncio.Task[None] | None = None
        if cfg.ollama_preload_on_startup or cfg.ollama_keep_warm_interval_s > 0:
            ollama_adapter = providers.get("ollama")
            if isinstance(ollama_adapter, OllamaAdapter):
                warmup_task = asyncio.create_task(
                    run_ollama_keep_warm_loop(
                        registry=loaded_registry,
                        adapter=ollama_adapter,
                        scheduler=scheduler,
                        keep_alive=cfg.ollama_keep_alive,
                        preload_on_startup=cfg.ollama_preload_on_startup,
                        interval_s=cfg.ollama_keep_warm_interval_s,
                    ),
                    name="ollama-keep-warm",
                )
        app.state.ollama_warmup_task = warmup_task

        try:
            yield
        finally:
            if warmup_task is not None:
                warmup_task.cancel()
                await asyncio.gather(warmup_task, return_exceptions=True)
            await store.close()
            if owns_client:
                await client.aclose()

    app = FastAPI(
        title="Smart Router LLM",
        version=__version__,
        lifespan=lifespan,
    )
    app.include_router(api_router)
    return app


def run() -> None:
    """CLI entrypoint running Uvicorn with a single lightweight async worker."""
    settings = RuntimeSettings()
    app = create_app(settings=settings)
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        workers=1,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    run()
