"""FastAPI application factory, lifecycle management, and Uvicorn entrypoint."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI

from smart_router_llm import __version__
from smart_router_llm.api.routes import router as api_router
from smart_router_llm.config.loader import (
    compute_policy_version,
    load_model_registry,
    load_policies,
)
from smart_router_llm.dispatcher.executor import RequestDispatcher
from smart_router_llm.dispatcher.queue import ModelAwareScheduler
from smart_router_llm.ledger.budget import BudgetLedger
from smart_router_llm.ledger.quota import QuotaTracker
from smart_router_llm.policy.engine import PolicyEngine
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

    loaded_registry = registry or load_model_registry(cfg.models_config)
    loaded_policies = policies or load_policies(cfg.policies_config)
    policy_version = compute_policy_version(loaded_policies)
    store = TelemetryStore(cfg.db_path)
    owns_client = http_client is None
    client = http_client or httpx.AsyncClient()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await store.initialize()
        scheduler = ModelAwareScheduler(loaded_policies.queue)
        budget_ledger = BudgetLedger(store=store, policies=loaded_policies)
        quota_tracker = QuotaTracker(store=store)
        policy_engine = PolicyEngine(
            registry=loaded_registry,
            policies=loaded_policies,
            budget_ledger=budget_ledger,
            quota_tracker=quota_tracker,
            scheduler=scheduler,
        )
        providers = ProviderRegistry(client=client)
        dispatcher = RequestDispatcher(
            registry=loaded_registry,
            policies=loaded_policies,
            providers=providers,
            store=store,
            policy_version=policy_version,
            scheduler=scheduler,
        )

        app.state.settings = cfg
        app.state.registry = loaded_registry
        app.state.policies = loaded_policies
        app.state.policy_version = policy_version
        app.state.store = store
        app.state.scheduler = scheduler
        app.state.budget_ledger = budget_ledger
        app.state.quota_tracker = quota_tracker
        app.state.policy_engine = policy_engine
        app.state.providers = providers
        app.state.dispatcher = dispatcher

        try:
            yield
        finally:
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
