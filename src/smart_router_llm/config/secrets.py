"""Authenticated encryption (Fernet) for provider API keys stored in SQLite."""

from __future__ import annotations

import base64
import hashlib
import os

from cryptography.fernet import Fernet, InvalidToken


class SecretEncryptionError(RuntimeError):
    """Raised when master key is missing or ciphertext cannot be decrypted."""


def _resolve_master_secret(env: dict[str, str] | None = None) -> str:
    source = env if env is not None else os.environ
    for var in (
        "SMART_ROUTER_SECRET_KEY",
        "SMART_ROUTER_API_KEY",
        "SMART_ROUTER_DEFAULT_API_KEY",
    ):
        val = source.get(var, "").strip()
        if val:
            return val
    raise SecretEncryptionError(
        "Falta SMART_ROUTER_API_KEY (o SMART_ROUTER_SECRET_KEY) para cifrar/descifrar credenciales."
    )


def _derive_fernet(env: dict[str, str] | None = None) -> Fernet:
    master = _resolve_master_secret(env)
    digest = hashlib.sha256(f"smart-router-llm:fernet-v1:{master}".encode()).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def encrypt_secret(plaintext: str, env: dict[str, str] | None = None) -> str:
    """Encrypt a plaintext provider API key for storage in SQLite."""
    cleaned = plaintext.strip()
    if not cleaned:
        raise SecretEncryptionError("La API key no puede estar vacía.")
    return _derive_fernet(env).encrypt(cleaned.encode("utf-8")).decode("ascii")


def decrypt_secret(ciphertext: str, env: dict[str, str] | None = None) -> str:
    """Decrypt a stored provider API key ciphertext using the master key."""
    try:
        return _derive_fernet(env).decrypt(ciphertext.encode("ascii")).decode("utf-8")
    except InvalidToken as exc:
        raise SecretEncryptionError(
            "No se pudo descifrar la credencial del gateway (¿cambió SMART_ROUTER_API_KEY?)."
        ) from exc


def mask_secret_prefix(plaintext: str) -> str:
    """Return a short non-sensitive prefix for UI identification (never exposes full key)."""
    cleaned = plaintext.strip()
    if len(cleaned) <= 6:
        return "***"
    return f"{cleaned[:5]}...{cleaned[-2:]}"
