"""YAML configuration loader with environment variable expansion and validation."""

from __future__ import annotations

import hashlib
import logging
import os
import re
from pathlib import Path
from typing import Any

import yaml

from smart_router_llm.schemas.config import ModelRegistryConfig, PoliciesConfig

logger = logging.getLogger(__name__)

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def expand_env_vars(value: Any, env: dict[str, str] | None = None) -> Any:
    """Recursively expand `${VAR}` and `${VAR:-default}` placeholders in loaded YAML data."""
    source = env if env is not None else os.environ
    if isinstance(value, str):

        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default_val = match.group(2)
            resolved = source.get(var_name)
            if resolved is not None and resolved != "":
                return resolved
            if default_val is not None:
                return default_val
            return ""

        return _ENV_PATTERN.sub(_replace, value)
    if isinstance(value, list):
        return [expand_env_vars(item, env) for item in value]
    if isinstance(value, dict):
        return {k: expand_env_vars(v, env) for k, v in value.items()}
    return value


def _load_yaml_dict(path: str | Path, env: dict[str, str] | None = None) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration file {file_path} must contain a YAML mapping")
    expanded = expand_env_vars(raw, env=env)
    assert isinstance(expanded, dict)
    return expanded


def load_model_registry(
    path: str | Path,
    env: dict[str, str] | None = None,
    *,
    allow_missing: bool = False,
) -> ModelRegistryConfig:
    """Load and validate models.yaml, logging warnings for unverified active models."""
    file_path = Path(path)
    if allow_missing and not file_path.exists():
        logger.info(
            "No existe %s; arrancando con catálogo vacío (gestionable desde /ui y SQLite).",
            file_path,
        )
        return ModelRegistryConfig(models=[])
    data = _load_yaml_dict(path, env=env)
    registry = ModelRegistryConfig.model_validate(data)
    unverified_active = [m.id for m in registry.models if m.enabled and m.has_unverified_data]
    if unverified_active:
        logger.warning(
            "Modelos activos con datos `unverified` (precios, velocidades o nombres): %s",
            ", ".join(unverified_active),
        )
    return registry


def load_policies(
    path: str | Path,
    env: dict[str, str] | None = None,
    *,
    allow_missing: bool = False,
) -> PoliciesConfig:
    """Load and validate policies.yaml (or return defaults when allow_missing=True)."""
    file_path = Path(path)
    if allow_missing and not file_path.exists():
        logger.info("No existe %s; usando políticas por defecto.", file_path)
        return PoliciesConfig()
    data = _load_yaml_dict(path, env=env)
    return PoliciesConfig.model_validate(data)


def compute_policy_version(policies: PoliciesConfig) -> str:
    """Compute a short deterministic hash of active policies for telemetry/shadow tracking."""
    canonical = policies.model_dump_json(by_alias=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
