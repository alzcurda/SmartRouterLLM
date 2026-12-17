"""Bearer API key authentication supporting single master key + SQLite multi-app keys."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from dataclasses import dataclass

from fastapi import Depends, Header, HTTPException, Request, status

from smart_router_llm.schemas.config import AppClientConfig, PoliciesConfig
from smart_router_llm.telemetry.store import TelemetryStore


@dataclass(slots=True)
class AuthenticatedApp:
    """Resolved client application identity and role from Smart Router LLM API key."""

    name: str
    include_response_metadata: bool
    role: str = "client"


def hash_api_key(raw_token: str) -> str:
    """Compute SHA-256 hex digest of an API key for constant-time DB lookup."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_api_key() -> tuple[str, str, str]:
    """Generate a new random token and return (plaintext, prefix, sha256_hash)."""
    token = "sr_" + secrets.token_urlsafe(32)
    return token, token[:11] + "...", hash_api_key(token)


def resolve_app_from_token(
    token: str,
    policies: PoliciesConfig,
    env: dict[str, str] | None = None,
) -> AuthenticatedApp | None:
    """Match a bearer token against configured env keys using constant-time comparison."""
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
                role="admin",
            )

    shared = source.get("SMART_ROUTER_API_KEY", "").strip()
    if shared and hmac.compare_digest(token, shared):
        return AuthenticatedApp(
            name="default",
            include_response_metadata=policies.telemetry.include_response_metadata_by_default,
            role="admin",
        )
    return None


async def require_authenticated_app(
    request: Request,
    authorization: str | None = Header(default=None),
) -> AuthenticatedApp:
    """FastAPI dependency enforcing Bearer API key authentication (env master + SQLite DB)."""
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
    if matched is not None:
        return matched

    store: TelemetryStore = request.app.state.store
    db_key = await store.lookup_active_api_key(hash_api_key(token))
    if db_key is not None:
        return AuthenticatedApp(
            name=str(db_key["app_name"]),
            include_response_metadata=bool(db_key["include_response_metadata"]),
            role=str(db_key["role"]),
        )

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="API key inválida o revocada.",
    )


async def require_admin_app(
    auth_app: AuthenticatedApp = Depends(require_authenticated_app),
) -> AuthenticatedApp:
    """FastAPI dependency requiring an admin API key (master env key or admin DB key)."""
    if auth_app.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Esta operación requiere una clave con rol 'admin'.",
        )
    return auth_app
