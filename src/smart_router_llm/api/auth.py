"""Bearer API key authentication mapped to configured client applications."""

from __future__ import annotations

import hmac
import os
from dataclasses import dataclass

from fastapi import Header, HTTPException, Request, status

from smart_router_llm.schemas.config import AppClientConfig, PoliciesConfig


@dataclass(slots=True)
class AuthenticatedApp:
    """Resolved client application identity from Smart Router LLM API key."""

    name: str
    include_response_metadata: bool


def resolve_app_from_token(
    token: str,
    policies: PoliciesConfig,
    env: dict[str, str] | None = None,
) -> AuthenticatedApp | None:
    """Match a bearer token against configured app keys or the shared single-key env vars."""
    source = env if env is not None else os.environ
    apps: list[AppClientConfig] = list(policies.apps)
    if not apps:
        apps = [
            AppClientConfig(
                name="default",
                api_key_env="SMART_ROUTER_API_KEY",
                include_response_metadata=policies.telemetry.include_response_metadata_by_default,
            ),
            AppClientConfig(
                name="default",
                api_key_env="SMART_ROUTER_DEFAULT_API_KEY",
                include_response_metadata=policies.telemetry.include_response_metadata_by_default,
            ),
        ]

    for app_cfg in apps:
        expected = source.get(app_cfg.api_key_env, "").strip()
        if expected and hmac.compare_digest(token, expected):
            return AuthenticatedApp(
                name=app_cfg.name,
                include_response_metadata=app_cfg.include_response_metadata,
            )

    # Also allow the shared single key SMART_ROUTER_API_KEY if set in the environment
    shared = source.get("SMART_ROUTER_API_KEY", "").strip()
    if shared and hmac.compare_digest(token, shared):
        return AuthenticatedApp(
            name="default",
            include_response_metadata=policies.telemetry.include_response_metadata_by_default,
        )
    return None


async def require_authenticated_app(
    request: Request,
    authorization: str | None = Header(default=None),
) -> AuthenticatedApp:
    """FastAPI dependency enforcing Bearer API key authentication on /v1/* endpoints."""
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Falta cabecera 'Authorization: Bearer <API_KEY>'.",
        )
    token = authorization[len("Bearer ") :].strip()
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token de autorización vacío.",
        )

    policies: PoliciesConfig = request.app.state.policies
    matched = resolve_app_from_token(token, policies)
    if matched is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key inválida o no configurada.",
        )
    return matched
