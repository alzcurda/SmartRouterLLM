"""On-demand reference pricing and capability lookup from public community catalog.

Fetches LiteLLM's public `model_prices_and_context_window.json` only when explicitly
requested by the user, caches the snapshot locally so it can be reused offline, and
never fabricates or guesses unverified prices.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

DEFAULT_PRICING_CATALOG_URL = (
    "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"
)
DEFAULT_PRICING_SOURCE_LABEL = "litellm-public-catalog"


@dataclass(slots=True)
class PricingMatch:
    """Reference pricing and capability suggestion matched from an external catalog."""

    matched_key: str
    source: str
    synced_at: str
    currency: str
    input_per_1m_tokens: float
    output_per_1m_tokens: float
    max_context_tokens: int | None = None
    max_output_tokens: int | None = None
    tool_calling: bool | None = None
    vision: bool | None = None
    strict_json_schema: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize match for HTTP API responses."""
        return {
            "matched_key": self.matched_key,
            "source": self.source,
            "synced_at": self.synced_at,
            "currency": self.currency,
            "input_per_1m_tokens": self.input_per_1m_tokens,
            "output_per_1m_tokens": self.output_per_1m_tokens,
            "max_context_tokens": self.max_context_tokens,
            "max_output_tokens": self.max_output_tokens,
            "tool_calling": self.tool_calling,
            "vision": self.vision,
            "strict_json_schema": self.strict_json_schema,
        }


@dataclass(slots=True)
class LoadedPricingCatalog:
    """Catalog snapshot with provenance metadata (live fetch or local cache)."""

    entries: dict[str, dict[str, Any]]
    source: str
    synced_at: str
    used_cache: bool
    warning: str | None = None


class PricingCatalogUnavailableError(RuntimeError):
    """Raised when online pricing fetch fails and no cached snapshot is available."""


def _safe_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _safe_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    if isinstance(value, float) and value > 0:
        return int(value)
    return None


def _safe_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    return None


def _read_cache(cache_path: Path) -> LoadedPricingCatalog | None:
    if not cache_path.exists():
        return None
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        entries = raw.get("entries")
        if not isinstance(entries, dict):
            return None
        return LoadedPricingCatalog(
            entries={k: v for k, v in entries.items() if isinstance(v, dict)},
            source=str(raw.get("source") or DEFAULT_PRICING_SOURCE_LABEL),
            synced_at=str(raw.get("synced_at") or ""),
            used_cache=True,
        )
    except Exception as exc:
        logger.warning("No se pudo leer la caché local de tarifas (%s): %s", cache_path, exc)
        return None


def _write_cache(cache_path: Path, catalog: LoadedPricingCatalog) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source": catalog.source,
            "synced_at": catalog.synced_at,
            "entries": catalog.entries,
        }
        cache_path.write_text(json.dumps(payload), encoding="utf-8")
    except Exception as exc:
        logger.warning("No se pudo guardar la caché local de tarifas (%s): %s", cache_path, exc)


async def fetch_pricing_catalog(
    http_client: httpx.AsyncClient,
    *,
    catalog_url: str = DEFAULT_PRICING_CATALOG_URL,
    cache_path: Path | None = None,
    timeout_s: float = 12.0,
) -> LoadedPricingCatalog:
    """Fetch reference pricing JSON online, falling back to local cache if offline."""
    try:
        resp = await http_client.get(catalog_url, timeout=httpx.Timeout(timeout_s, connect=6.0))
        resp.raise_for_status()
        raw_data = resp.json()
        if not isinstance(raw_data, dict):
            raise ValueError("El catálogo remoto no devolvió un objeto JSON válido.")
        entries = {
            str(k): v for k, v in raw_data.items() if isinstance(v, dict) and k != "sample_spec"
        }
        catalog = LoadedPricingCatalog(
            entries=entries,
            source=DEFAULT_PRICING_SOURCE_LABEL,
            synced_at=datetime.now(UTC).isoformat(),
            used_cache=False,
        )
        if cache_path is not None:
            _write_cache(cache_path, catalog)
        return catalog
    except Exception as exc:
        if cache_path is not None:
            cached = _read_cache(cache_path)
            if cached is not None:
                cached.warning = (
                    f"Sin acceso online ({exc}); usando caché local sincronizada el "
                    f"{cached.synced_at[:19].replace('T', ' ')} UTC."
                )
                return cached
        raise PricingCatalogUnavailableError(
            "No se pudo consultar el catálogo online de tarifas (sin conexión o timeout) "
            "y no hay caché local disponible. Puedes introducir la tarifa manualmente en Editar."
        ) from exc


def lookup_model_pricing(
    catalog: LoadedPricingCatalog,
    *,
    provider: str,
    provider_model: str,
) -> PricingMatch | None:
    """Find best matching reference pricing & spec entry for `(provider, provider_model)`."""
    clean_model = provider_model.strip().removeprefix("models/")
    if not clean_model:
        return None

    prov = provider.strip().lower()
    candidates: list[str] = [clean_model]
    if prov in {"gemini", "openai", "anthropic"}:
        candidates.append(f"{prov}/{clean_model}")
    if prov == "gemini":
        candidates.append(f"vertex_ai/{clean_model}")
    if "/" in clean_model:
        candidates.append(clean_model.split("/", 1)[1])

    matched_key: str | None = None
    spec: dict[str, Any] | None = None
    for cand in candidates:
        if cand in catalog.entries:
            matched_key = cand
            spec = catalog.entries[cand]
            break

    if spec is None:
        lower_index = {k.lower(): k for k in catalog.entries}
        for cand in candidates:
            hit = lower_index.get(cand.lower())
            if hit is not None:
                matched_key = hit
                spec = catalog.entries[hit]
                break

    if spec is None or matched_key is None:
        return None

    in_per_tok = _safe_float(spec.get("input_cost_per_token"))
    out_per_tok = _safe_float(spec.get("output_cost_per_token"))
    if in_per_tok is None or out_per_tok is None:
        return None

    max_ctx = _safe_int(spec.get("max_input_tokens")) or _safe_int(spec.get("max_tokens"))
    max_out = _safe_int(spec.get("max_output_tokens"))
    return PricingMatch(
        matched_key=matched_key,
        source=catalog.source,
        synced_at=catalog.synced_at,
        currency="USD",
        input_per_1m_tokens=round(in_per_tok * 1_000_000.0, 6),
        output_per_1m_tokens=round(out_per_tok * 1_000_000.0, 6),
        max_context_tokens=max_ctx,
        max_output_tokens=max_out,
        tool_calling=_safe_bool(spec.get("supports_function_calling")),
        vision=_safe_bool(spec.get("supports_vision")),
        strict_json_schema=_safe_bool(spec.get("supports_response_schema")),
    )
