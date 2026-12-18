"""Dynamic SQLite-backed catalog for API Gateways (providers) and hot-reloaded models."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx

from smart_router_llm.config.pricing_sync import (
    DEFAULT_PRICING_CATALOG_URL,
    fetch_pricing_catalog,
    lookup_model_pricing,
)
from smart_router_llm.config.secrets import encrypt_secret, mask_secret_prefix
from smart_router_llm.dispatcher.health import ModelHealthTracker, classify_probe_error
from smart_router_llm.providers.base import ProviderError, resolve_auth_headers
from smart_router_llm.providers.registry import ProviderRegistry
from smart_router_llm.schemas.config import (
    AuthConfig,
    CapabilitiesConfig,
    CostConfig,
    LimitsConfig,
    ModelEntry,
    ModelRegistryConfig,
    PerformanceConfig,
    PrivacyConfig,
    QualityProfileConfig,
)
from smart_router_llm.schemas.openai import ChatCompletionRequest, ChatMessage
from smart_router_llm.schemas.routing import (
    CostType,
    EstimateRange,
    PrivacyLevel,
    VerificationStatus,
)
from smart_router_llm.telemetry.store import TelemetryStore

logger = logging.getLogger(__name__)

AdapterType = Literal["ollama", "gemini", "openai", "openai_compatible", "anthropic"]

_DEFAULT_ENDPOINTS: dict[str, str] = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
}

_DEFAULT_AUTH: dict[str, tuple[Literal["none", "bearer_env", "anthropic_key_env"], str | None]] = {
    "ollama": ("none", None),
    "gemini": ("bearer_env", "GEMINI_API_KEY"),
    "openai": ("bearer_env", "OPENAI_API_KEY"),
    "anthropic": ("anthropic_key_env", "ANTHROPIC_API_KEY"),
}

_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_NON_CHAT_GEMINI_MARKERS = (
    "-tts",
    "-image",
    "imagen-",
    "veo-",
    "lyria",
    "nano-banana",
    "embedding",
    "aqa",
)


def _gemini_native_models_url(endpoint: str) -> str:
    base = endpoint.rstrip("/")
    if base.endswith("/openai"):
        base = base[: -len("/openai")]
    return f"{base}/models"


def _gemini_native_headers(headers: dict[str, str]) -> dict[str, str]:
    auth = headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        return {"x-goog-api-key": auth[7:].strip()}
    return dict(headers)


def _is_gemini_chat_model(model_id: str, methods: list[str] | None = None) -> bool:
    if methods is not None and "generateContent" not in methods:
        return False
    lowered = model_id.lower()
    return not any(marker in lowered for marker in _NON_CHAT_GEMINI_MARKERS)


def _format_gemini_detail(
    *,
    is_chat_capable: bool,
    methods: list[str] | None,
    in_lim: int | None,
    out_lim: int | None,
    supports_thinking: bool | None,
) -> str:
    if not is_chat_capable:
        if methods:
            return f"No-chat: {', '.join(methods)}"
        return "No-chat (especializado)"
    parts: list[str] = []
    if in_lim:
        parts.append(f"{in_lim // 1000}k ctx")
    if out_lim:
        parts.append(f"{out_lim // 1000}k out")
    if supports_thinking:
        parts.append("thinking")
    return " · ".join(parts) or "Chat"


def _bounded_range(
    value: float,
    *,
    low_mult: float,
    high_mult: float,
    floor: float,
) -> EstimateRange:
    """Build a valid EstimateRange guaranteed to satisfy floor <= min <= expected <= max."""
    exp = round(max(floor, value), 3)
    lo = round(max(floor, min(exp, exp * low_mult)), 3)
    hi = round(max(exp, exp * high_mult), 3)
    return EstimateRange(min=lo, expected=exp, max=hi)


def slugify_id(raw: str) -> str:
    """Create a clean model/provider identifier (preserving ':' for gateway:model IDs)."""
    cleaned = _SLUG_RE.sub("-", raw.strip().lower()).strip("-")
    return cleaned[:100] or "item"


def compose_model_id(provider_id: str, provider_model: str) -> str:
    """Build a unique composite router ID from `(provider_id, provider_model)`."""
    left = slugify_id(provider_id)
    right = slugify_id(provider_model.replace(":", "-"))
    return f"{left}:{right}"[:128]


def list_safe_env_credentials() -> list[dict[str, Any]]:
    """List known and detected *_API_KEY env var names and whether they are set (never values)."""
    known = [
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OLLAMA_BASE_URL",
    ]
    detected = sorted(
        k
        for k in os.environ
        if (k.endswith("_API_KEY") or k.endswith("_TOKEN"))
        and not k.startswith("SMART_ROUTER_")
        and k not in known
    )
    all_names = known + detected
    return [
        {"env_var": name, "is_set": bool(os.environ.get(name, "").strip())} for name in all_names
    ]


class DynamicCatalogManager:
    """Manages SQLite-backed API gateways and hot-reloads ModelRegistryConfig in memory."""

    def __init__(
        self,
        *,
        store: TelemetryStore,
        registry: ModelRegistryConfig,
        http_client: httpx.AsyncClient,
        health_tracker: ModelHealthTracker | None = None,
    ) -> None:
        self._store = store
        self._registry = registry
        self._http = http_client
        self._health_tracker = health_tracker
        self._model_provider_map: dict[str, str] = {}
        self._provider_names: dict[str, str] = {}

    async def initialize(self) -> None:
        """Load DB catalog or seed from initial YAML registry if DB is empty."""
        db_providers = await self._store.list_providers()
        db_models = await self._store.list_registered_models()

        if db_providers or db_models:
            await self.reload_from_db()
            return

        if not self._registry.models:
            return

        # Seed initial YAML providers and models into SQLite on first run
        provider_keys: dict[tuple[str, str, str | None], str] = {}
        for model in self._registry.models:
            key = (
                model.provider,
                model.resolved_endpoint,
                model.resolved_auth.env_var,
            )
            pid = provider_keys.get(key)
            if pid is None:
                pid = (
                    "ollama-local"
                    if model.provider == "ollama"
                    else slugify_id(f"{model.provider}-default")
                )
                if pid in provider_keys.values():
                    pid = f"{pid}-{len(provider_keys) + 1}"
                provider_keys[key] = pid
                default_priv = (
                    ["public", "private", "restricted"]
                    if model.cost.type == CostType.FREE_LOCAL
                    else ["public"]
                )
                await self._store.upsert_provider(
                    provider_id=pid,
                    name=(
                        "Ollama Local"
                        if model.provider == "ollama"
                        else f"{model.provider.capitalize()} API"
                    ),
                    adapter_type=model.provider,
                    endpoint=model.resolved_endpoint,
                    auth_type=model.resolved_auth.type,
                    auth_env_var=model.resolved_auth.env_var,
                    auth_header_name=model.resolved_auth.header_name,
                    default_privacy_levels=default_priv,
                    is_enabled=True,
                )

            await self._store.upsert_registered_model(
                model_id=model.id,
                provider_id=pid,
                enabled=model.enabled,
                config_dict=model.model_dump(mode="json"),
            )
            self._model_provider_map[model.id] = pid

        await self.reload_from_db()
        logger.info(
            "Catálogo SQLite inicializado desde configuración base: %d gateway(s), %d modelo(s).",
            len(provider_keys),
            len(self._registry.models),
        )

    async def reload_from_db(self) -> None:
        """Reload ModelRegistryConfig.models in place from SQLite (zero-downtime hot reload)."""
        rows = await self._store.list_registered_models()
        providers_by_id = {
            p["provider_id"]: p for p in await self._store.list_providers(include_ciphertext=True)
        }
        loaded: list[ModelEntry] = []
        new_map: dict[str, str] = {}
        self._provider_names = {pid: str(p["name"]) for pid, p in providers_by_id.items()}

        for row in rows:
            cfg = dict(row["config"])
            pid = row.get("provider_id")
            if pid and pid in providers_by_id:
                prov = providers_by_id[pid]
                cfg["provider"] = prov["adapter_type"]
                cfg["endpoint"] = prov["endpoint"]
                cfg["auth"] = {
                    "type": prov["auth_type"],
                    "env_var": prov["auth_env_var"],
                    "header_name": prov["auth_header_name"],
                    "secret_enc": prov.get("auth_secret_enc"),
                }
                # If the whole provider gateway is disabled, disable its models cleanly
                cfg["enabled"] = bool(row["enabled"]) and bool(prov["is_enabled"])
                new_map[str(row["model_id"])] = str(pid)
            else:
                cfg["enabled"] = bool(row["enabled"])
            loaded.append(ModelEntry.model_validate(cfg))

        self._registry.models[:] = loaded
        self._model_provider_map = new_map

    def provider_id_for_model(self, model_id: str) -> str | None:
        """Return associated provider_id for a registered model."""
        return self._model_provider_map.get(model_id)

    def provider_name_for_model(self, model_id: str) -> str | None:
        """Return human-readable provider gateway name for a registered model."""
        pid = self._model_provider_map.get(model_id)
        return self._provider_names.get(pid) if pid else None

    async def list_providers(self, *, refresh_missing_counts: bool = True) -> list[dict[str, Any]]:
        """Return providers enriched with credential readiness and model counts."""
        providers = await self._store.list_providers()
        if refresh_missing_counts:
            missing = [
                p
                for p in providers
                if p["is_enabled"]
                and p.get("available_models_count") is None
                and p["adapter_type"] in {"ollama", "gemini", "openai", "openai_compatible"}
            ]
            if missing:

                async def _try_discover(pid: str) -> None:
                    try:
                        await asyncio.wait_for(self.discover_models(pid), timeout=6.0)
                    except Exception:
                        logger.debug("No se pudo precargar conteo de modelos para %s", pid)

                await asyncio.gather(*(_try_discover(str(p["provider_id"])) for p in missing))
                providers = await self._store.list_providers()

        models = await self._store.list_registered_models()
        disc_counts = await self._store.get_discovered_counts_by_provider()
        counts: dict[str, int] = {}
        for m in models:
            pid = m.get("provider_id")
            if pid:
                counts[str(pid)] = counts.get(str(pid), 0) + 1

        enriched: list[dict[str, Any]] = []
        for p in providers:
            env_var = p.get("auth_env_var")
            if p["auth_type"] == "none":
                cred_ok = True
            elif str(p["auth_type"]).endswith("_encrypted"):
                cred_ok = bool(p.get("has_encrypted_secret"))
            else:
                cred_ok = bool(env_var and os.environ.get(str(env_var), "").strip())
            dc = disc_counts.get(p["provider_id"], {})
            enriched.append(
                {
                    **p,
                    "credential_configured": cred_ok,
                    "registered_models_count": counts.get(p["provider_id"], 0),
                    "pending_review_count": dc.get("pending_review_count", 0),
                    "chat_available_count": dc.get("chat_available_count", 0),
                    "dismissed_count": dc.get("dismissed_count", 0),
                }
            )
        return enriched

    async def upsert_provider(
        self,
        *,
        provider_id: str | None,
        name: str,
        adapter_type: AdapterType,
        endpoint: str | None = None,
        auth_type: Literal[
            "none",
            "bearer_env",
            "anthropic_key_env",
            "header_env",
            "bearer_encrypted",
            "anthropic_key_encrypted",
            "header_encrypted",
        ]
        | None = None,
        auth_env_var: str | None = None,
        auth_header_name: str | None = None,
        api_key: str | None = None,
        default_privacy_levels: list[str] | None = None,
        is_enabled: bool = True,
    ) -> dict[str, Any]:
        """Create or update an API gateway in SQLite (encrypting api_key with Fernet if given)."""
        resolved_id = slugify_id(provider_id or name)
        resolved_endpoint = (endpoint or "").strip()
        if not resolved_endpoint:
            if adapter_type == "ollama":
                resolved_endpoint = os.environ.get("OLLAMA_BASE_URL", "http://ollama:11434")
            elif adapter_type in _DEFAULT_ENDPOINTS:
                resolved_endpoint = _DEFAULT_ENDPOINTS[adapter_type]
            else:
                raise ValueError(f"Se requiere `endpoint` para adapter_type='{adapter_type}'.")

        existing = await self._store.get_provider(resolved_id)
        secret_enc: str | None = None
        secret_prefix: str | None = None
        resolved_env_var: str | None = auth_env_var

        if api_key is not None and api_key.strip():
            secret_enc = encrypt_secret(api_key.strip())
            secret_prefix = mask_secret_prefix(api_key.strip())
            if auth_type in {"bearer_encrypted", "anthropic_key_encrypted", "header_encrypted"}:
                resolved_auth_type: str = auth_type
            elif adapter_type == "anthropic":
                resolved_auth_type = "anthropic_key_encrypted"
            elif auth_header_name:
                resolved_auth_type = "header_encrypted"
            else:
                resolved_auth_type = "bearer_encrypted"
            resolved_env_var = None
        else:
            default_auth_type, default_env = _DEFAULT_AUTH.get(adapter_type, ("none", None))
            resolved_auth_type = auth_type or (
                str(existing["auth_type"]) if existing else default_auth_type
            )
            if resolved_auth_type == "none":
                resolved_env_var = None
            elif resolved_auth_type.endswith("_encrypted"):
                if existing and existing.get("auth_secret_enc"):
                    secret_enc = str(existing["auth_secret_enc"])
                    secret_prefix = existing.get("auth_secret_prefix")
                    resolved_env_var = None
                else:
                    raise ValueError(
                        "Debes introducir la API key del proveedor para guardarla cifrada."
                    )
            else:
                resolved_env_var = (
                    auth_env_var
                    if auth_env_var is not None
                    else (existing.get("auth_env_var") if existing else default_env)
                )
                if not resolved_env_var:
                    raise ValueError(
                        f"Se requiere `api_key` o `auth_env_var` para '{resolved_auth_type}'."
                    )

        priv_levels = default_privacy_levels or (
            ["public", "private", "restricted"] if adapter_type == "ollama" else ["public"]
        )

        is_new = existing is None
        saved = await self._store.upsert_provider(
            provider_id=resolved_id,
            name=name.strip(),
            adapter_type=adapter_type,
            endpoint=resolved_endpoint,
            auth_type=resolved_auth_type,
            auth_env_var=resolved_env_var,
            auth_header_name=auth_header_name,
            auth_secret_enc=secret_enc,
            auth_secret_prefix=secret_prefix,
            default_privacy_levels=priv_levels,
            is_enabled=is_enabled,
        )
        await self.reload_from_db()
        if (
            is_new
            and is_enabled
            and adapter_type in {"ollama", "gemini", "openai", "openai_compatible"}
        ):
            try:
                await asyncio.wait_for(self.discover_models(resolved_id), timeout=6.0)
            except Exception:
                logger.debug("Descubrimiento inicial omitido para nuevo gateway %s", resolved_id)
        saved.pop("auth_secret_enc", None)
        return saved

    async def delete_provider(self, provider_id: str) -> bool:
        """Delete a provider gateway and hot-reload."""
        deleted = await self._store.delete_provider(provider_id)
        if deleted:
            await self.reload_from_db()
        return deleted

    def _registered_models_map(self, provider_id: str) -> dict[str, str]:
        return {
            m.provider_model: m.id
            for m in self._registry.models
            if self._model_provider_map.get(m.id) == provider_id
        }

    def _format_discovered_rows(
        self,
        provider_id: str,
        rows: list[dict[str, Any]],
        registered_by_provider_model: dict[str, str],
    ) -> list[dict[str, Any]]:
        formatted: list[dict[str, Any]] = []
        for row in rows:
            pm = str(row["provider_model"])
            raw_meta = row.get("raw_metadata") or {}
            formatted.append(
                {
                    "provider_model": pm,
                    "suggested_id": compose_model_id(provider_id, pm),
                    "display_name": row.get("display_name"),
                    "is_chat_capable": bool(row.get("is_chat_capable", True)),
                    "input_token_limit": row.get("input_token_limit"),
                    "output_token_limit": row.get("output_token_limit"),
                    "supports_thinking": row.get("supports_thinking"),
                    "detail_summary": row.get("detail_summary"),
                    "review_status": row.get("review_status", "new"),
                    "review_notes": row.get("review_notes"),
                    "first_seen_at": row.get("first_seen_at"),
                    "last_seen_at": row.get("last_seen_at"),
                    "still_listed": bool(row.get("still_listed", True)),
                    "already_registered": pm in registered_by_provider_model,
                    "registered_model_id": registered_by_provider_model.get(pm),
                    **{k: v for k, v in raw_meta.items() if v is not None},
                }
            )
        return formatted

    async def discover_models(
        self,
        provider_id: str,
        *,
        include_non_chat: bool = False,
    ) -> dict[str, Any]:
        """Query the live gateway, persist discovery history in SQLite, and return candidates."""
        prov = await self._store.get_provider(provider_id)
        if prov is None:
            raise KeyError(f"Proveedor '{provider_id}' no encontrado.")

        registered_by_provider_model = self._registered_models_map(provider_id)

        auth = AuthConfig(
            type=prov["auth_type"],
            env_var=prov["auth_env_var"],
            header_name=prov["auth_header_name"],
            secret_enc=prov.get("auth_secret_enc"),
        )
        headers = resolve_auth_headers(auth)
        endpoint = prov["endpoint"].rstrip("/")
        raw_items: list[dict[str, Any]] = []

        if prov["adapter_type"] == "ollama":
            resp = await self._http.get(
                f"{endpoint}/api/tags", headers=headers, timeout=httpx.Timeout(15.0)
            )
            resp.raise_for_status()
            for item in resp.json().get("models") or []:
                tag = str(item.get("name") or "")
                if not tag:
                    continue
                details = item.get("details") or {}
                size_bytes = int(item.get("size") or 0)
                size_mb = round(size_bytes / (1024 * 1024), 1)
                summary = " · ".join(
                    p
                    for p in [
                        f"{size_mb} MB" if size_mb else "",
                        str(details.get("parameter_size") or ""),
                        str(details.get("quantization_level") or ""),
                    ]
                    if p
                )
                raw_items.append(
                    {
                        "provider_model": tag,
                        "display_name": tag,
                        "is_chat_capable": True,
                        "detail_summary": summary or "Ollama local",
                        "raw_metadata": {
                            "size_mb": size_mb,
                            "family": details.get("family"),
                            "parameter_size": details.get("parameter_size"),
                            "quantization": details.get("quantization_level"),
                        },
                    }
                )
        elif prov["adapter_type"] == "gemini":
            native_items: list[dict[str, Any]] | None = None
            try:
                nat_resp = await self._http.get(
                    _gemini_native_models_url(endpoint),
                    params={"pageSize": 200},
                    headers=_gemini_native_headers(headers),
                    timeout=httpx.Timeout(15.0),
                )
                if nat_resp.status_code == 200:
                    payload = nat_resp.json()
                    if isinstance(payload, dict) and isinstance(payload.get("models"), list):
                        native_items = payload["models"]
            except Exception:
                native_items = None

            if native_items is not None:
                for item in native_items:
                    raw_name = str(item.get("name") or "")
                    clean_id = raw_name.removeprefix("models/")
                    if not clean_id:
                        continue
                    methods = [str(m) for m in (item.get("supportedGenerationMethods") or [])]
                    is_chat = _is_gemini_chat_model(clean_id, methods)
                    in_lim = item.get("inputTokenLimit")
                    out_lim = item.get("outputTokenLimit")
                    supports_thinking = bool(item["thinking"]) if "thinking" in item else None
                    raw_items.append(
                        {
                            "provider_model": clean_id,
                            "display_name": item.get("displayName"),
                            "is_chat_capable": is_chat,
                            "input_token_limit": int(in_lim) if in_lim else None,
                            "output_token_limit": int(out_lim) if out_lim else None,
                            "supports_thinking": supports_thinking,
                            "detail_summary": _format_gemini_detail(
                                is_chat_capable=is_chat,
                                methods=methods,
                                in_lim=int(in_lim) if in_lim else None,
                                out_lim=int(out_lim) if out_lim else None,
                                supports_thinking=supports_thinking,
                            ),
                            "raw_metadata": {"owned_by": "google"},
                        }
                    )
            else:
                resp = await self._http.get(
                    f"{endpoint}/models", headers=headers, timeout=httpx.Timeout(20.0)
                )
                resp.raise_for_status()
                for item in resp.json().get("data") or []:
                    clean_id = str(item.get("id") or "").removeprefix("models/")
                    if not clean_id:
                        continue
                    is_chat = _is_gemini_chat_model(clean_id)
                    raw_items.append(
                        {
                            "provider_model": clean_id,
                            "is_chat_capable": is_chat,
                            "detail_summary": "google" if is_chat else "No-chat (especializado)",
                            "raw_metadata": {"owned_by": item.get("owned_by")},
                        }
                    )
        elif prov["adapter_type"] in {"openai", "openai_compatible"}:
            resp = await self._http.get(
                f"{endpoint}/models", headers=headers, timeout=httpx.Timeout(20.0)
            )
            resp.raise_for_status()
            for item in resp.json().get("data") or []:
                clean_id = str(item.get("id") or "").removeprefix("models/")
                if not clean_id:
                    continue
                raw_items.append(
                    {
                        "provider_model": clean_id,
                        "is_chat_capable": True,
                        "detail_summary": str(item.get("owned_by") or "-"),
                        "raw_metadata": {"owned_by": item.get("owned_by")},
                    }
                )
        else:
            return {
                "provider_id": provider_id,
                "adapter_type": prov["adapter_type"],
                "supports_discovery": False,
                "models": [],
                "message": "Este adaptador requiere alta manual del nombre del modelo.",
            }

        counts = await self._store.sync_discovered_models(
            provider_id,
            raw_items,
            set(registered_by_provider_model.keys()),
        )
        await self._store.update_provider_discovery_count(provider_id, counts["chat_capable_count"])
        rows = await self._store.list_discovered_models(
            provider_id,
            include_non_chat=include_non_chat,
            only_listed=True,
        )
        formatted = self._format_discovered_rows(provider_id, rows, registered_by_provider_model)
        return {
            "provider_id": provider_id,
            "adapter_type": prov["adapter_type"],
            "supports_discovery": True,
            "count": len(formatted),
            "chat_capable_count": counts["chat_capable_count"],
            "non_chat_count": counts["non_chat_count"],
            "new_count": counts["new_count"],
            "dismissed_count": counts["dismissed_count"],
            "models": formatted,
        }

    async def list_discovered_history(
        self,
        provider_id: str,
        *,
        status: str | None = None,
        include_non_chat: bool = False,
        only_listed: bool = True,
    ) -> dict[str, Any]:
        """Return persisted discovered models from SQLite without external API calls."""
        prov = await self._store.get_provider(provider_id)
        if prov is None:
            raise KeyError(f"Proveedor '{provider_id}' no encontrado.")

        registered_by_provider_model = self._registered_models_map(provider_id)
        rows = await self._store.list_discovered_models(
            provider_id,
            status=status,
            include_non_chat=include_non_chat,
            only_listed=only_listed,
        )
        formatted = self._format_discovered_rows(provider_id, rows, registered_by_provider_model)
        counts = (await self._store.get_discovered_counts_by_provider()).get(provider_id, {})
        return {
            "provider_id": provider_id,
            "adapter_type": prov["adapter_type"],
            "supports_discovery": prov["adapter_type"]
            in {"ollama", "gemini", "openai", "openai_compatible"},
            "count": len(formatted),
            "new_count": counts.get("pending_review_count", 0),
            "chat_available_count": counts.get("chat_available_count", 0),
            "dismissed_count": counts.get("dismissed_count", 0),
            "models": formatted,
        }

    async def review_discovered_models(
        self,
        provider_id: str,
        items: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Batch-update review status/notes on discovered models for `provider_id`."""
        prov = await self._store.get_provider(provider_id)
        if prov is None:
            raise KeyError(f"Proveedor '{provider_id}' no encontrado.")

        updated = 0
        missing: list[str] = []
        for item in items:
            pm = str(item["provider_model"]).strip()
            ok = await self._store.set_discovered_model_review(
                provider_id,
                pm,
                review_status=item.get("review_status"),
                review_notes=item.get("review_notes"),
            )
            if ok:
                updated += 1
            else:
                missing.append(pm)
        return {"provider_id": provider_id, "updated": updated, "missing": missing}

    async def pull_ollama_model(self, provider_id: str, model_tag: str) -> dict[str, Any]:
        """Trigger Ollama /api/pull on an Ollama provider gateway."""
        prov = await self._store.get_provider(provider_id)
        if prov is None:
            raise KeyError(f"Proveedor '{provider_id}' no encontrado.")
        if prov["adapter_type"] != "ollama":
            raise ValueError("`ollama/pull` solo aplica a proveedores de tipo 'ollama'.")

        endpoint = prov["endpoint"].rstrip("/")
        resp = await self._http.post(
            f"{endpoint}/api/pull",
            json={"name": model_tag.strip(), "stream": False},
            timeout=httpx.Timeout(1200.0, connect=15.0),
        )
        resp.raise_for_status()
        data = resp.json()
        return {
            "provider_id": provider_id,
            "model_tag": model_tag.strip(),
            "status": str(data.get("status") or "success"),
        }

    async def register_model(
        self,
        *,
        provider_id: str,
        provider_model: str,
        model_id: str | None = None,
        enabled: bool = True,
        cost_type: CostType | None = None,
        currency: str = "USD",
        input_per_1m_tokens: float = 0.0,
        output_per_1m_tokens: float = 0.0,
        allowed_privacy_levels: list[PrivacyLevel] | None = None,
        max_context_tokens: int | None = None,
        quality_default: float | None = None,
        timeout_s: float | None = None,
    ) -> ModelEntry:
        """Create and hot-reload a new ModelEntry linked to a SQLite provider gateway."""
        prov = await self._store.get_provider(provider_id)
        if prov is None:
            raise KeyError(f"Proveedor '{provider_id}' no encontrado.")

        is_local = prov["adapter_type"] == "ollama"
        if model_id:
            if ":" in model_id:
                left, right = model_id.split(":", 1)
                resolved_id = compose_model_id(left, right)
            else:
                resolved_id = slugify_id(model_id)
        else:
            resolved_id = compose_model_id(provider_id, provider_model)
        resolved_cost_type = cost_type or (CostType.FREE_LOCAL if is_local else CostType.PER_TOKEN)
        resolved_priv = allowed_privacy_levels or [
            PrivacyLevel(p) for p in prov["default_privacy_levels"]
        ]

        cost_status = (
            VerificationStatus.VERIFIED
            if resolved_cost_type == CostType.FREE_LOCAL
            else (
                VerificationStatus.VERIFIED
                if (input_per_1m_tokens > 0 or output_per_1m_tokens > 0)
                else VerificationStatus.UNVERIFIED
            )
        )

        disc = await self._store.get_discovered_model(provider_id, provider_model.strip())
        resolved_max_ctx = (
            max_context_tokens
            or (int(disc["input_token_limit"]) if disc and disc.get("input_token_limit") else None)
            or (32768 if is_local else 128000)
        )
        resolved_max_out = (
            int(disc["output_token_limit"]) if disc and disc.get("output_token_limit") else None
        ) or (4096 if is_local else 8192)

        entry = ModelEntry(
            id=resolved_id,
            enabled=enabled,
            provider=prov["adapter_type"],
            provider_model=provider_model.strip(),
            model_name_status=VerificationStatus.VERIFIED,
            endpoint=prov["endpoint"],
            auth=AuthConfig(
                type=prov["auth_type"],
                env_var=prov["auth_env_var"],
                header_name=prov["auth_header_name"],
                secret_enc=prov.get("auth_secret_enc"),
            ),
            cost=CostConfig(
                type=resolved_cost_type,
                currency="EUR" if is_local else currency.upper(),
                input_per_1m_tokens=0.0 if is_local else input_per_1m_tokens,
                output_per_1m_tokens=0.0 if is_local else output_per_1m_tokens,
                verification_status=cost_status,
            ),
            privacy=PrivacyConfig(allowed_levels=resolved_priv),
            capabilities=CapabilitiesConfig(
                max_context_tokens=resolved_max_ctx,
                max_output_tokens=resolved_max_out,
                json_mode=True,
                strict_json_schema=True,
                tool_calling=True,
                streaming=True,
                vision=not is_local,
                strong_languages=["es", "en"],
                verification_status=VerificationStatus.UNVERIFIED,
            ),
            performance=(
                PerformanceConfig(
                    prefill_tokens_per_s=EstimateRange(min=5.0, expected=12.0, max=25.0),
                    decode_tokens_per_s=EstimateRange(min=2.0, expected=5.0, max=10.0),
                    base_latency_s=EstimateRange(min=0.2, expected=0.5, max=1.5),
                    cold_load_s=EstimateRange(min=3.0, expected=10.0, max=25.0),
                    verification_status=VerificationStatus.UNVERIFIED,
                )
                if is_local
                else PerformanceConfig(
                    prefill_tokens_per_s=EstimateRange(min=1500.0, expected=4000.0, max=10000.0),
                    decode_tokens_per_s=EstimateRange(min=50.0, expected=100.0, max=200.0),
                    base_latency_s=EstimateRange(min=0.3, expected=1.0, max=2.5),
                    cold_load_s=EstimateRange(min=0.0, expected=0.0, max=0.0),
                    verification_status=VerificationStatus.UNVERIFIED,
                )
            ),
            quality_profile=QualityProfileConfig(
                default=quality_default
                if quality_default is not None
                else (0.62 if is_local else 0.85),
                verification_status=VerificationStatus.MANUAL,
            ),
            limits=LimitsConfig(
                max_concurrency=1 if is_local else 5,
                timeout_s=timeout_s or (1800.0 if is_local else 60.0),
            ),
        )

        await self._store.upsert_registered_model(
            model_id=entry.id,
            provider_id=provider_id,
            enabled=entry.enabled,
            config_dict=entry.model_dump(mode="json"),
        )
        await self._store.set_discovered_model_review(
            provider_id,
            entry.provider_model,
            review_status="approved",
        )
        await self.reload_from_db()
        return entry

    async def update_model(
        self,
        model_id: str,
        *,
        enabled: bool | None = None,
        cost_type: CostType | None = None,
        input_per_1m_tokens: float | None = None,
        output_per_1m_tokens: float | None = None,
        currency: str | None = None,
        mark_cost_verified: bool | None = None,
        pricing_source: str | None = None,
        pricing_updated_at: str | None = None,
        max_context_tokens: int | None = None,
        max_output_tokens: int | None = None,
        json_mode: bool | None = None,
        strict_json_schema: bool | None = None,
        tool_calling: bool | None = None,
        vision: bool | None = None,
        mark_capabilities_verified: bool | None = None,
        prefill_expected_tps: float | None = None,
        decode_expected_tps: float | None = None,
        base_latency_expected_s: float | None = None,
        mark_performance_verified: bool | None = None,
        quality_default: float | None = None,
        timeout_s: float | None = None,
        requests_per_minute: int | None = None,
        allowed_privacy_levels: list[PrivacyLevel] | None = None,
    ) -> ModelEntry:
        """Update mutable fields of a registered model and hot-reload."""
        existing = self._registry.get_model(model_id)
        if existing is None:
            raise KeyError(f"Modelo '{model_id}' no encontrado.")

        updated = existing.model_copy(deep=True)
        now_iso = datetime.now(UTC).isoformat()

        if enabled is not None:
            updated.enabled = enabled
            if enabled:
                updated.health.status = "unknown"
                updated.health.last_error = None
                updated.health.last_http_status = None
                if self._health_tracker is not None:
                    self._health_tracker.clear(model_id)

        if cost_type is not None:
            updated.cost.type = cost_type
            if cost_type == CostType.FREE_LOCAL:
                updated.cost.input_per_1m_tokens = 0.0
                updated.cost.output_per_1m_tokens = 0.0
                updated.cost.verification_status = VerificationStatus.VERIFIED
                updated.cost.pricing_source = pricing_source or "local-free"
                updated.cost.pricing_updated_at = pricing_updated_at or now_iso

        cost_edited = False
        if input_per_1m_tokens is not None:
            updated.cost.input_per_1m_tokens = input_per_1m_tokens
            cost_edited = True
        if output_per_1m_tokens is not None:
            updated.cost.output_per_1m_tokens = output_per_1m_tokens
            cost_edited = True
        if currency is not None:
            updated.cost.currency = currency.upper()

        if mark_cost_verified is True:
            updated.cost.verification_status = VerificationStatus.VERIFIED
            updated.cost.pricing_source = pricing_source or updated.cost.pricing_source or "manual"
            updated.cost.pricing_updated_at = pricing_updated_at or now_iso
        elif mark_cost_verified is False:
            updated.cost.verification_status = VerificationStatus.UNVERIFIED
        elif cost_edited:
            updated.cost.verification_status = VerificationStatus.VERIFIED
            updated.cost.pricing_source = pricing_source or "manual"
            updated.cost.pricing_updated_at = pricing_updated_at or now_iso

        if max_context_tokens is not None:
            updated.capabilities.max_context_tokens = max_context_tokens
        if max_output_tokens is not None:
            updated.capabilities.max_output_tokens = max_output_tokens
        if json_mode is not None:
            updated.capabilities.json_mode = json_mode
        if strict_json_schema is not None:
            updated.capabilities.strict_json_schema = strict_json_schema
        if tool_calling is not None:
            updated.capabilities.tool_calling = tool_calling
        if vision is not None:
            updated.capabilities.vision = vision
        if mark_capabilities_verified is True:
            updated.capabilities.verification_status = VerificationStatus.VERIFIED
        elif mark_capabilities_verified is False:
            updated.capabilities.verification_status = VerificationStatus.UNVERIFIED

        if prefill_expected_tps is not None:
            updated.performance.prefill_tokens_per_s = _bounded_range(
                prefill_expected_tps, low_mult=0.7, high_mult=1.3, floor=0.5
            )
        if decode_expected_tps is not None:
            updated.performance.decode_tokens_per_s = _bounded_range(
                decode_expected_tps, low_mult=0.7, high_mult=1.3, floor=0.5
            )
        if base_latency_expected_s is not None:
            updated.performance.base_latency_s = _bounded_range(
                base_latency_expected_s, low_mult=0.6, high_mult=1.8, floor=0.05
            )
        if mark_performance_verified is True:
            updated.performance.verification_status = VerificationStatus.VERIFIED
        elif mark_performance_verified is False:
            updated.performance.verification_status = VerificationStatus.UNVERIFIED

        if quality_default is not None:
            updated.quality_profile.default = quality_default
        if timeout_s is not None:
            updated.limits.timeout_s = timeout_s
        if requests_per_minute is not None:
            # 0 clears the local requests/min limit
            updated.limits.requests_per_minute = requests_per_minute or None
        if allowed_privacy_levels is not None:
            updated.privacy.allowed_levels = allowed_privacy_levels

        await self._store.upsert_registered_model(
            model_id=updated.id,
            provider_id=self._model_provider_map.get(model_id),
            enabled=updated.enabled,
            config_dict=updated.model_dump(mode="json"),
        )
        await self.reload_from_db()
        return updated

    async def delete_model(self, model_id: str) -> bool:
        """Remove a model from SQLite and hot-reload."""
        existing = self._registry.get_model(model_id)
        pid = self._model_provider_map.get(model_id)
        deleted = await self._store.delete_registered_model(model_id)
        if deleted:
            if existing is not None and pid is not None:
                disc = await self._store.get_discovered_model(pid, existing.provider_model)
                if disc is not None:
                    note = None if disc.get("review_notes") else "Eliminado del registro"
                    await self._store.set_discovered_model_review(
                        pid,
                        existing.provider_model,
                        review_status="dismissed",
                        review_notes=note,
                    )
            if self._health_tracker is not None:
                self._health_tracker.clear(model_id)
            await self.reload_from_db()
        return deleted

    async def mark_model_permanently_unavailable(self, model_id: str, reason: str) -> None:
        """Auto-disable a model in SQLite after a permanent upstream error (e.g. HTTP 404)."""
        existing = self._registry.get_model(model_id)
        if existing is None:
            return
        now_iso = datetime.now(UTC).isoformat()
        updated = existing.model_copy(deep=True)
        updated.enabled = False
        updated.health.status = "unavailable"
        updated.health.last_checked_at = now_iso
        updated.health.last_error = reason[:300]
        updated.health.last_http_status = 404
        pid = self._model_provider_map.get(model_id)
        await self._store.upsert_registered_model(
            model_id=updated.id,
            provider_id=pid,
            enabled=False,
            config_dict=updated.model_dump(mode="json"),
        )
        if pid is not None:
            await self._store.set_discovered_model_review(
                pid,
                existing.provider_model,
                review_status="dismissed",
                review_notes=f"Auto-deshabilitado (404): {reason[:160]}",
            )
        await self.reload_from_db()

    async def sync_pricing(
        self,
        *,
        model_ids: list[str] | None = None,
        apply: bool = False,
        catalog_url: str = DEFAULT_PRICING_CATALOG_URL,
        cache_path: Path | None = None,
    ) -> dict[str, Any]:
        """Lookup (and optionally apply) reference tariffs and specs from public catalog."""
        catalog = await fetch_pricing_catalog(
            self._http,
            catalog_url=catalog_url,
            cache_path=cache_path,
        )

        target_set = set(model_ids) if model_ids is not None else None
        results: list[dict[str, Any]] = []
        unmatched: list[str] = []
        updated_any = False

        for model in list(self._registry.models):
            if target_set is not None and model.id not in target_set:
                continue
            if target_set is None and model.cost.type == CostType.FREE_LOCAL:
                continue

            match = lookup_model_pricing(
                catalog,
                provider=model.provider,
                provider_model=model.provider_model,
            )
            if match is None:
                unmatched.append(model.id)
                continue

            applied_model = False
            if apply and model.cost.type != CostType.FREE_LOCAL:
                updated = model.model_copy(deep=True)
                updated.cost.currency = match.currency
                updated.cost.input_per_1m_tokens = match.input_per_1m_tokens
                updated.cost.output_per_1m_tokens = match.output_per_1m_tokens
                updated.cost.verification_status = VerificationStatus.VERIFIED
                updated.cost.pricing_source = f"{match.source}:{match.matched_key}"
                updated.cost.pricing_updated_at = match.synced_at
                if match.max_context_tokens is not None:
                    updated.capabilities.max_context_tokens = match.max_context_tokens
                    updated.capabilities.verification_status = VerificationStatus.VERIFIED
                if match.max_output_tokens is not None:
                    updated.capabilities.max_output_tokens = match.max_output_tokens
                if match.tool_calling is not None:
                    updated.capabilities.tool_calling = match.tool_calling
                if match.vision is not None:
                    updated.capabilities.vision = match.vision
                if match.strict_json_schema is not None:
                    updated.capabilities.strict_json_schema = match.strict_json_schema

                await self._store.upsert_registered_model(
                    model_id=updated.id,
                    provider_id=self._model_provider_map.get(model.id),
                    enabled=updated.enabled,
                    config_dict=updated.model_dump(mode="json"),
                )
                applied_model = True
                updated_any = True

            results.append(
                {
                    "model_id": model.id,
                    "provider_model": model.provider_model,
                    "applied": applied_model,
                    **match.to_dict(),
                }
            )

        if updated_any:
            await self.reload_from_db()

        return {
            "source": catalog.source,
            "synced_at": catalog.synced_at,
            "used_cache": catalog.used_cache,
            "warning": catalog.warning,
            "applied": apply and updated_any,
            "matched_count": len(results),
            "unmatched_models": unmatched,
            "results": results,
        }

    async def probe_model(
        self,
        model_id: str,
        providers_registry: ProviderRegistry,
    ) -> dict[str, Any]:
        """Run a live connectivity & speed probe (uncached prompt + SSE timing on cloud)."""
        model = self._registry.get_model(model_id)
        if model is None:
            raise KeyError(f"Modelo '{model_id}' no encontrado.")

        adapter = providers_registry.get(model.provider)
        nonce = uuid.uuid4().hex[:8]
        probe_prompt = (
            f"[probe:{nonce}] Eres el verificador técnico de Smart Router LLM. "
            "Analiza esta solicitud de comprobación de conectividad, latencia inicial y "
            "velocidad sostenida de generación en español, evitando respuestas en caché. "
            "Responde únicamente con un objeto JSON válido que contenga exactamente las "
            'claves "status" ("ok"), "probe_id" ("' + nonce + '") y "summary" '
            "(una frase técnica breve de unas 20 a 30 palabras describiendo que el enlace "
            "responde correctamente y está listo para recibir tráfico del router)."
        )
        probe_req = ChatCompletionRequest(
            model=model.id,
            messages=[ChatMessage(role="user", content=probe_prompt)],
            max_tokens=96 if model.provider == "ollama" else 256,
            temperature=0.0,
        )
        now_iso = datetime.now(UTC).isoformat()
        try:
            if model.provider == "ollama":
                res = await adapter.complete(model, probe_req)
            else:
                res = await adapter.complete_with_stream_timing(
                    model,
                    probe_req,
                    timeout_override_s=min(model.limits.timeout_s, 25.0),
                    reasoning_effort="low",
                )
        except ProviderError as exc:
            health_status, auto_disable = classify_probe_error(exc)
            updated = model.model_copy(deep=True)
            updated.health.status = health_status
            updated.health.last_checked_at = now_iso
            updated.health.last_error = str(exc)[:300]
            updated.health.last_http_status = exc.http_status
            if auto_disable:
                updated.enabled = False
                if self._health_tracker is not None:
                    self._health_tracker.record_failure(model_id, exc)
            pid = self._model_provider_map.get(model_id)
            await self._store.upsert_registered_model(
                model_id=updated.id,
                provider_id=pid,
                enabled=updated.enabled,
                config_dict=updated.model_dump(mode="json"),
            )
            if auto_disable and pid is not None:
                await self._store.set_discovered_model_review(
                    pid,
                    model.provider_model,
                    review_status="dismissed",
                    review_notes=f"Probe {health_status}: {str(exc)[:160]}",
                )
            await self.reload_from_db()
            return {
                "model_id": model_id,
                "ok": False,
                "error": str(exc),
                "http_status": exc.http_status,
                "health_status": health_status,
                "auto_disabled": auto_disable,
            }

        measured_prefill: float | None = None
        measured_decode: float | None = None
        measured_cold_s: float | None = None
        measured_base_s: float | None = None

        updated = model.model_copy(deep=True)
        perf_updated = False
        if res.input_tokens >= 5 and res.prefill_ms and res.prefill_ms > 0:
            measured_prefill = round(res.input_tokens / (res.prefill_ms / 1000.0), 2)
            updated.performance.prefill_tokens_per_s = _bounded_range(
                measured_prefill, low_mult=0.7, high_mult=1.3, floor=0.5
            )
            perf_updated = True
        if res.output_tokens >= 3 and res.decode_ms and res.decode_ms > 0:
            measured_decode = round(res.output_tokens / (res.decode_ms / 1000.0), 2)
            updated.performance.decode_tokens_per_s = _bounded_range(
                measured_decode, low_mult=0.7, high_mult=1.3, floor=0.5
            )
            perf_updated = True
        if res.load_ms is not None and res.load_ms >= 500:
            measured_cold_s = round(res.load_ms / 1000.0, 2)
            updated.performance.cold_load_s = _bounded_range(
                measured_cold_s, low_mult=0.75, high_mult=1.35, floor=0.1
            )
            perf_updated = True
        if res.ttft_ms is not None and res.ttft_ms > 0:
            measured_base_s = round(max(0.05, res.ttft_ms / 1000.0), 3)
            updated.performance.base_latency_s = _bounded_range(
                measured_base_s, low_mult=0.6, high_mult=1.8, floor=0.05
            )
            perf_updated = True
        elif res.total_ms > 0 and not perf_updated:
            # Fallback when neither prefill/decode nor streaming TTFT were reported
            measured_base_s = round(max(0.05, res.total_ms / 1000.0), 3)
            updated.performance.base_latency_s = _bounded_range(
                measured_base_s, low_mult=0.6, high_mult=1.8, floor=0.05
            )
            perf_updated = True

        if perf_updated:
            updated.performance.verification_status = VerificationStatus.MEASURED
        updated.health.status = "healthy"
        updated.health.last_checked_at = now_iso
        updated.health.last_error = None
        updated.health.last_http_status = 200
        if self._health_tracker is not None:
            self._health_tracker.record_success(model_id)

        await self._store.upsert_registered_model(
            model_id=updated.id,
            provider_id=self._model_provider_map.get(model_id),
            enabled=updated.enabled,
            config_dict=updated.model_dump(mode="json"),
        )
        await self.reload_from_db()

        return {
            "model_id": model_id,
            "ok": True,
            "health_status": "healthy",
            "reply_preview": (res.content or "").strip()[:120],
            "total_ms": res.total_ms,
            "ttft_ms": res.ttft_ms,
            "input_tokens": res.input_tokens,
            "output_tokens": res.output_tokens,
            "measured_prefill_tps": measured_prefill,
            "measured_decode_tps": measured_decode,
            "measured_cold_load_s": measured_cold_s,
            "measured_base_latency_s": measured_base_s,
            "performance_calibrated": perf_updated,
        }
