"""Provider adapter registry mapping provider keys to ProviderAdapter instances."""

from __future__ import annotations

import httpx

from smart_router_llm.providers.base import ProviderAdapter, ProviderConfigError
from smart_router_llm.providers.ollama import OllamaAdapter
from smart_router_llm.providers.openai_compatible import OpenAICompatibleAdapter


class ProviderRegistry:
    """Extensible registry of provider adapters."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        ollama_keep_alive: int | str | None = None,
    ) -> None:
        openai_compat = OpenAICompatibleAdapter(client)
        self._adapters: dict[str, ProviderAdapter] = {
            "ollama": OllamaAdapter(client, keep_alive=ollama_keep_alive),
            "gemini": openai_compat,
            "openai": openai_compat,
            "openai_compatible": openai_compat,
        }

    def register(self, provider_name: str, adapter: ProviderAdapter) -> None:
        """Register or replace an adapter for `provider_name`."""
        self._adapters[provider_name] = adapter

    def get(self, provider_name: str) -> ProviderAdapter:
        """Retrieve the adapter configured for `provider_name`."""
        adapter = self._adapters.get(provider_name)
        if adapter is None:
            raise ProviderConfigError(
                f"Adaptador de proveedor '{provider_name}' no disponible todavía."
            )
        return adapter
