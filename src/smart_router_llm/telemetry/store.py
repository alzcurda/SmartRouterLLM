"""Async SQLite telemetry store with WAL mode and privacy-aware content retention."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite

from smart_router_llm.schemas.routing import ContentRetention, PrivacyLevel

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS routing_decisions (
    decision_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    app TEXT NOT NULL,
    tag TEXT,
    requested_model TEXT NOT NULL,
    mode TEXT NOT NULL,
    privacy_level TEXT NOT NULL,
    priority TEXT NOT NULL,
    task_type TEXT,
    policy_version TEXT NOT NULL,
    signals_json TEXT NOT NULL,
    candidates_json TEXT NOT NULL,
    rejected_json TEXT NOT NULL,
    selected_model TEXT,
    selection_reason TEXT NOT NULL,
    status TEXT NOT NULL,
    escalation_count INTEGER NOT NULL DEFAULT 0,
    total_input_tokens INTEGER,
    total_output_tokens INTEGER,
    total_cost_eur REAL NOT NULL DEFAULT 0.0,
    total_latency_ms INTEGER,
    content_retention TEXT NOT NULL,
    prompt_sha256 TEXT,
    prompt_payload_json TEXT,
    response_payload_json TEXT
);

CREATE TABLE IF NOT EXISTS execution_attempts (
    attempt_id TEXT PRIMARY KEY,
    decision_id TEXT NOT NULL,
    attempt_index INTEGER NOT NULL,
    model_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    http_status INTEGER,
    error_detail TEXT,
    validation_passed INTEGER,
    validation_errors_json TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    load_ms INTEGER,
    prefill_ms INTEGER,
    decode_ms INTEGER,
    total_ms INTEGER,
    cost_eur REAL NOT NULL DEFAULT 0.0,
    FOREIGN KEY (decision_id) REFERENCES routing_decisions(decision_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS feedback_labels (
    label_id TEXT PRIMARY KEY,
    decision_id TEXT NOT NULL,
    attempt_id TEXT,
    source TEXT NOT NULL,
    verdict TEXT NOT NULL,
    score REAL,
    notes TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (decision_id) REFERENCES routing_decisions(decision_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS pending_confirmations (
    decision_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    app TEXT NOT NULL,
    include_response_metadata INTEGER NOT NULL DEFAULT 1,
    request_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    FOREIGN KEY (decision_id) REFERENCES routing_decisions(decision_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS shadow_evaluations (
    shadow_id TEXT PRIMARY KEY,
    decision_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    candidate_policy TEXT NOT NULL,
    prod_model TEXT,
    shadow_model TEXT,
    agreed INTEGER NOT NULL,
    prod_est_cost_eur REAL NOT NULL DEFAULT 0.0,
    shadow_est_cost_eur REAL NOT NULL DEFAULT 0.0,
    prod_est_latency_s REAL NOT NULL DEFAULT 0.0,
    shadow_est_latency_s REAL NOT NULL DEFAULT 0.0,
    shadow_reason TEXT NOT NULL,
    FOREIGN KEY (decision_id) REFERENCES routing_decisions(decision_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS model_calibrations (
    model_id TEXT PRIMARY KEY,
    updated_at TEXT NOT NULL,
    sample_count INTEGER NOT NULL,
    calibration_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS api_keys (
    key_id TEXT PRIMARY KEY,
    app_name TEXT NOT NULL,
    key_prefix TEXT NOT NULL,
    key_hash TEXT NOT NULL UNIQUE,
    role TEXT NOT NULL DEFAULT 'client',
    is_active INTEGER NOT NULL DEFAULT 1,
    include_response_metadata INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    revoked_at TEXT,
    last_used_at TEXT
);

CREATE TABLE IF NOT EXISTS providers (
    provider_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    adapter_type TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    auth_type TEXT NOT NULL DEFAULT 'none',
    auth_env_var TEXT,
    auth_header_name TEXT,
    auth_secret_enc TEXT,
    auth_secret_prefix TEXT,
    default_privacy_levels_json TEXT NOT NULL,
    is_enabled INTEGER NOT NULL DEFAULT 1,
    available_models_count INTEGER,
    last_discovered_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS registered_models (
    model_id TEXT PRIMARY KEY,
    provider_id TEXT,
    enabled INTEGER NOT NULL DEFAULT 1,
    config_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (provider_id) REFERENCES providers(provider_id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS discovered_models (
    provider_id TEXT NOT NULL,
    provider_model TEXT NOT NULL,
    display_name TEXT,
    is_chat_capable INTEGER NOT NULL DEFAULT 1,
    input_token_limit INTEGER,
    output_token_limit INTEGER,
    supports_thinking INTEGER,
    detail_summary TEXT,
    raw_metadata_json TEXT,
    review_status TEXT NOT NULL DEFAULT 'new',
    review_notes TEXT,
    first_seen_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    still_listed INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (provider_id, provider_model),
    FOREIGN KEY (provider_id) REFERENCES providers(provider_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_decisions_created_at ON routing_decisions(created_at);
CREATE INDEX IF NOT EXISTS idx_decisions_app_created ON routing_decisions(app, created_at);
CREATE INDEX IF NOT EXISTS idx_decisions_model_created
    ON routing_decisions(selected_model, created_at);
CREATE INDEX IF NOT EXISTS idx_attempts_decision_id ON execution_attempts(decision_id);
CREATE INDEX IF NOT EXISTS idx_attempts_model_started ON execution_attempts(model_id, started_at);
CREATE INDEX IF NOT EXISTS idx_feedback_decision_id ON feedback_labels(decision_id);
CREATE INDEX IF NOT EXISTS idx_shadow_policy_created
    ON shadow_evaluations(candidate_policy, created_at);
CREATE INDEX IF NOT EXISTS idx_api_keys_hash ON api_keys(key_hash);
CREATE INDEX IF NOT EXISTS idx_registered_models_provider ON registered_models(provider_id);
CREATE INDEX IF NOT EXISTS idx_discovered_models_provider_status
    ON discovered_models(provider_id, review_status);
"""


def new_id() -> str:
    """Generate a unique identifier for decisions and attempts."""
    return str(uuid.uuid4())


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def hash_payload(payload: Any) -> str:
    """Compute a deterministic SHA-256 hex digest of a JSON-serializable payload."""
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


@dataclass(slots=True)
class DecisionRecord:
    """Structured record for a single routing decision."""

    decision_id: str
    app: str
    tag: str | None
    requested_model: str
    mode: str
    privacy_level: PrivacyLevel
    priority: str
    task_type: str | None
    policy_version: str
    signals: dict[str, Any]
    candidates: list[dict[str, Any]]
    rejected: list[dict[str, Any]]
    selected_model: str | None
    selection_reason: str
    status: str
    escalation_count: int
    total_input_tokens: int | None
    total_output_tokens: int | None
    total_cost_eur: float
    total_latency_ms: int | None
    content_retention: ContentRetention
    prompt_messages: list[dict[str, Any]] | None = None
    response_payload: dict[str, Any] | None = None
    created_at: str | None = None


@dataclass(slots=True)
class AttemptRecord:
    """Structured record for a single provider execution attempt."""

    attempt_id: str
    decision_id: str
    attempt_index: int
    model_id: str
    provider: str
    started_at: str
    finished_at: str
    status: str
    http_status: int | None = None
    error_detail: str | None = None
    validation_passed: bool | None = None
    validation_errors: list[str] | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    load_ms: int | None = None
    prefill_ms: int | None = None
    decode_ms: int | None = None
    total_ms: int | None = None
    cost_eur: float = 0.0


class TelemetryStore:
    """Async SQLite repository for routing decisions, attempts, and spend queries."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._conn: aiosqlite.Connection | None = None

    async def initialize(self) -> None:
        """Open SQLite connection, enable WAL, and create schema."""
        if str(self._db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self._db_path))
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode=WAL;")
        await self._conn.execute("PRAGMA busy_timeout=5000;")
        await self._conn.execute("PRAGMA foreign_keys=ON;")
        await self._conn.executescript(_SCHEMA_SQL)
        # Safe idempotent column migrations for existing databases
        cursor = await self._conn.execute("PRAGMA table_info(providers)")
        existing_cols = {str(r["name"]) for r in await cursor.fetchall()}
        if "available_models_count" not in existing_cols:
            await self._conn.execute(
                "ALTER TABLE providers ADD COLUMN available_models_count INTEGER"
            )
        if "last_discovered_at" not in existing_cols:
            await self._conn.execute("ALTER TABLE providers ADD COLUMN last_discovered_at TEXT")
        if "auth_secret_enc" not in existing_cols:
            await self._conn.execute("ALTER TABLE providers ADD COLUMN auth_secret_enc TEXT")
        if "auth_secret_prefix" not in existing_cols:
            await self._conn.execute("ALTER TABLE providers ADD COLUMN auth_secret_prefix TEXT")
        await self._conn.commit()

    async def close(self) -> None:
        """Close the SQLite connection."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("TelemetryStore has not been initialized")
        return self._conn

    async def save_decision(self, record: DecisionRecord) -> None:
        """Persist a routing decision applying the configured content retention policy."""
        conn = self._require_conn()
        prompt_sha256: str | None = None
        prompt_json: str | None = None
        response_json: str | None = None

        if record.content_retention == ContentRetention.HASH_ONLY:
            if record.prompt_messages is not None:
                prompt_sha256 = hash_payload(record.prompt_messages)
        elif record.content_retention == ContentRetention.FULL:
            if record.prompt_messages is not None:
                prompt_sha256 = hash_payload(record.prompt_messages)
                prompt_json = json.dumps(record.prompt_messages, ensure_ascii=False)
            if record.response_payload is not None:
                response_json = json.dumps(record.response_payload, ensure_ascii=False)
        # METADATA_ONLY leaves hash, prompt, and response as None.

        await conn.execute(
            """
            INSERT INTO routing_decisions (
                decision_id, created_at, app, tag, requested_model, mode,
                privacy_level, priority, task_type, policy_version,
                signals_json, candidates_json, rejected_json,
                selected_model, selection_reason, status, escalation_count,
                total_input_tokens, total_output_tokens, total_cost_eur,
                total_latency_ms, content_retention, prompt_sha256,
                prompt_payload_json, response_payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(decision_id) DO UPDATE SET
                selected_model = excluded.selected_model,
                selection_reason = excluded.selection_reason,
                status = excluded.status,
                escalation_count = excluded.escalation_count,
                total_input_tokens = excluded.total_input_tokens,
                total_output_tokens = excluded.total_output_tokens,
                total_cost_eur = excluded.total_cost_eur,
                total_latency_ms = excluded.total_latency_ms,
                response_payload_json = excluded.response_payload_json
            """,
            (
                record.decision_id,
                record.created_at or utc_now_iso(),
                record.app,
                record.tag,
                record.requested_model,
                record.mode,
                str(record.privacy_level),
                record.priority,
                record.task_type,
                record.policy_version,
                json.dumps(record.signals, ensure_ascii=False),
                json.dumps(record.candidates, ensure_ascii=False),
                json.dumps(record.rejected, ensure_ascii=False),
                record.selected_model,
                record.selection_reason,
                record.status,
                record.escalation_count,
                record.total_input_tokens,
                record.total_output_tokens,
                record.total_cost_eur,
                record.total_latency_ms,
                str(record.content_retention),
                prompt_sha256,
                prompt_json,
                response_json,
            ),
        )
        await conn.commit()

    async def save_attempt(self, attempt: AttemptRecord) -> None:
        """Persist a single provider attempt."""
        conn = self._require_conn()
        validation_int: int | None = None
        if attempt.validation_passed is not None:
            validation_int = 1 if attempt.validation_passed else 0
        validation_errors_json = (
            json.dumps(attempt.validation_errors, ensure_ascii=False)
            if attempt.validation_errors is not None
            else None
        )
        await conn.execute(
            """
            INSERT INTO execution_attempts (
                attempt_id, decision_id, attempt_index, model_id, provider,
                started_at, finished_at, status, http_status, error_detail,
                validation_passed, validation_errors_json,
                input_tokens, output_tokens, load_ms, prefill_ms, decode_ms,
                total_ms, cost_eur
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                attempt.attempt_id,
                attempt.decision_id,
                attempt.attempt_index,
                attempt.model_id,
                attempt.provider,
                attempt.started_at,
                attempt.finished_at,
                attempt.status,
                attempt.http_status,
                attempt.error_detail,
                validation_int,
                validation_errors_json,
                attempt.input_tokens,
                attempt.output_tokens,
                attempt.load_ms,
                attempt.prefill_ms,
                attempt.decode_ms,
                attempt.total_ms,
                attempt.cost_eur,
            ),
        )
        await conn.commit()

    async def get_spend_eur(self, since_iso: str, app: str | None = None) -> float:
        """Return total recorded spend in EUR since `since_iso`, optionally scoped to `app`."""
        conn = self._require_conn()
        if app is not None:
            cursor = await conn.execute(
                """
                SELECT COALESCE(SUM(total_cost_eur), 0.0) AS spend
                FROM routing_decisions
                WHERE created_at >= ? AND app = ?
                """,
                (since_iso, app),
            )
        else:
            cursor = await conn.execute(
                """
                SELECT COALESCE(SUM(total_cost_eur), 0.0) AS spend
                FROM routing_decisions
                WHERE created_at >= ?
                """,
                (since_iso,),
            )
        row = await cursor.fetchone()
        return float(row["spend"]) if row is not None else 0.0

    async def get_decision(self, decision_id: str) -> dict[str, Any] | None:
        """Fetch a single routing decision row as a dict."""
        conn = self._require_conn()
        cursor = await conn.execute(
            "SELECT * FROM routing_decisions WHERE decision_id = ?",
            (decision_id,),
        )
        row = await cursor.fetchone()
        return dict(row) if row is not None else None

    async def get_attempts(self, decision_id: str) -> list[dict[str, Any]]:
        """Fetch all execution attempts for a decision ordered by attempt_index."""
        conn = self._require_conn()
        cursor = await conn.execute(
            """
            SELECT * FROM execution_attempts
            WHERE decision_id = ?
            ORDER BY attempt_index ASC
            """,
            (decision_id,),
        )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]

    async def health_check(self) -> bool:
        """Return True if SQLite responds to a lightweight query."""
        conn = self._require_conn()
        cursor = await conn.execute("SELECT 1")
        row = await cursor.fetchone()
        return row is not None

    async def save_pending_confirmation(
        self,
        *,
        decision_id: str,
        expires_at: str,
        app: str,
        include_response_metadata: bool,
        request_payload: dict[str, Any],
        metadata_payload: dict[str, Any],
    ) -> None:
        """Store a request awaiting explicit user/batch confirmation."""
        conn = self._require_conn()
        await conn.execute(
            """
            INSERT INTO pending_confirmations (
                decision_id, created_at, expires_at, app,
                include_response_metadata, request_json, metadata_json, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending')
            """,
            (
                decision_id,
                utc_now_iso(),
                expires_at,
                app,
                1 if include_response_metadata else 0,
                json.dumps(request_payload, ensure_ascii=False),
                json.dumps(metadata_payload, ensure_ascii=False),
            ),
        )
        await conn.commit()

    async def get_pending_confirmation(self, decision_id: str) -> dict[str, Any] | None:
        """Fetch a pending confirmation row."""
        conn = self._require_conn()
        cursor = await conn.execute(
            "SELECT * FROM pending_confirmations WHERE decision_id = ?",
            (decision_id,),
        )
        row = await cursor.fetchone()
        return dict(row) if row is not None else None

    async def update_pending_confirmation_status(self, decision_id: str, status: str) -> None:
        """Update confirmation status (approved, cancelled, expired)."""
        conn = self._require_conn()
        await conn.execute(
            "UPDATE pending_confirmations SET status = ? WHERE decision_id = ?",
            (status, decision_id),
        )
        await conn.commit()

    async def update_decision_status(
        self, decision_id: str, status: str, reason: str | None = None
    ) -> None:
        """Update decision status and optionally its selection_reason."""
        conn = self._require_conn()
        if reason is not None:
            await conn.execute(
                """
                UPDATE routing_decisions
                SET status = ?, selection_reason = ?
                WHERE decision_id = ?
                """,
                (status, reason, decision_id),
            )
        else:
            await conn.execute(
                "UPDATE routing_decisions SET status = ? WHERE decision_id = ?",
                (status, decision_id),
            )
        await conn.commit()

    async def get_model_usage_since(self, model_id: str, since_iso: str) -> tuple[int, int]:
        """Return (attempt_count, total_tokens) for a model since `since_iso`."""
        conn = self._require_conn()
        cursor = await conn.execute(
            """
            SELECT
                COUNT(*) AS req_count,
                COALESCE(SUM(COALESCE(input_tokens, 0) + COALESCE(output_tokens, 0)), 0) AS toks
            FROM execution_attempts
            WHERE model_id = ? AND started_at >= ? AND status IN ('succeeded', 'validation_failed')
            """,
            (model_id, since_iso),
        )
        row = await cursor.fetchone()
        if row is None:
            return (0, 0)
        return (int(row["req_count"]), int(row["toks"]))

    async def get_usage_summary(
        self,
        *,
        since_iso: str | None = None,
        until_iso: str | None = None,
        app: str | None = None,
    ) -> dict[str, Any]:
        """Aggregate spend, tokens, requests, and escalations globally, by app, and by model."""
        conn = self._require_conn()
        clauses: list[str] = ["status IN ('succeeded', 'failed')"]
        params: list[Any] = []
        if since_iso is not None:
            clauses.append("created_at >= ?")
            params.append(since_iso)
        if until_iso is not None:
            clauses.append("created_at <= ?")
            params.append(until_iso)
        if app is not None:
            clauses.append("app = ?")
            params.append(app)
        where_sql = " WHERE " + " AND ".join(clauses)

        cur_tot = await conn.execute(
            f"""
            SELECT
                COUNT(*) AS total_requests,
                SUM(CASE WHEN status = 'succeeded' THEN 1 ELSE 0 END) AS succeeded,
                SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed,
                COALESCE(SUM(escalation_count), 0) AS total_escalations,
                COALESCE(SUM(COALESCE(total_input_tokens, 0)), 0) AS input_tokens,
                COALESCE(SUM(COALESCE(total_output_tokens, 0)), 0) AS output_tokens,
                COALESCE(SUM(total_cost_eur), 0.0) AS total_cost_eur,
                COALESCE(AVG(total_latency_ms), 0.0) AS avg_latency_ms
            FROM routing_decisions
            {where_sql}
            """,
            params,
        )
        tot_row = await cur_tot.fetchone()
        totals = {
            "total_requests": int(tot_row["total_requests"]) if tot_row else 0,
            "succeeded": int(tot_row["succeeded"] or 0) if tot_row else 0,
            "failed": int(tot_row["failed"] or 0) if tot_row else 0,
            "total_escalations": int(tot_row["total_escalations"]) if tot_row else 0,
            "input_tokens": int(tot_row["input_tokens"]) if tot_row else 0,
            "output_tokens": int(tot_row["output_tokens"]) if tot_row else 0,
            "total_cost_eur": round(float(tot_row["total_cost_eur"]), 6) if tot_row else 0.0,
            "avg_latency_ms": round(float(tot_row["avg_latency_ms"]), 1) if tot_row else 0.0,
        }

        cur_app = await conn.execute(
            f"""
            SELECT
                app,
                COUNT(*) AS requests,
                COALESCE(SUM(COALESCE(total_input_tokens, 0)), 0) AS input_tokens,
                COALESCE(SUM(COALESCE(total_output_tokens, 0)), 0) AS output_tokens,
                COALESCE(SUM(total_cost_eur), 0.0) AS cost_eur
            FROM routing_decisions
            {where_sql}
            GROUP BY app
            ORDER BY cost_eur DESC, requests DESC
            """,
            params,
        )
        by_app = [
            {
                "app": str(r["app"]),
                "requests": int(r["requests"]),
                "input_tokens": int(r["input_tokens"]),
                "output_tokens": int(r["output_tokens"]),
                "cost_eur": round(float(r["cost_eur"]), 6),
            }
            for r in await cur_app.fetchall()
        ]

        cur_model = await conn.execute(
            f"""
            SELECT
                COALESCE(selected_model, 'none') AS model_id,
                COUNT(*) AS requests,
                COALESCE(SUM(COALESCE(total_input_tokens, 0)), 0) AS input_tokens,
                COALESCE(SUM(COALESCE(total_output_tokens, 0)), 0) AS output_tokens,
                COALESCE(SUM(total_cost_eur), 0.0) AS cost_eur,
                COALESCE(AVG(total_latency_ms), 0.0) AS avg_latency_ms
            FROM routing_decisions
            {where_sql}
            GROUP BY selected_model
            ORDER BY cost_eur DESC, requests DESC
            """,
            params,
        )
        by_model = [
            {
                "model_id": str(r["model_id"]),
                "requests": int(r["requests"]),
                "input_tokens": int(r["input_tokens"]),
                "output_tokens": int(r["output_tokens"]),
                "cost_eur": round(float(r["cost_eur"]), 6),
                "avg_latency_ms": round(float(r["avg_latency_ms"]), 1),
            }
            for r in await cur_model.fetchall()
        ]

        return {"totals": totals, "by_app": by_app, "by_model": by_model}

    async def save_feedback(
        self,
        *,
        decision_id: str,
        source: str,
        verdict: str,
        score: float | None = None,
        attempt_id: str | None = None,
        notes: str | None = None,
    ) -> str:
        """Store a manual, validator, or golden_eval feedback label."""
        conn = self._require_conn()
        label_id = new_id()
        await conn.execute(
            """
            INSERT INTO feedback_labels (
                label_id, decision_id, attempt_id, source, verdict, score, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                label_id,
                decision_id,
                attempt_id,
                source,
                verdict,
                score,
                notes,
                utc_now_iso(),
            ),
        )
        await conn.commit()
        return label_id

    async def get_feedback(self, decision_id: str) -> list[dict[str, Any]]:
        """Return all feedback labels for a decision."""
        conn = self._require_conn()
        cursor = await conn.execute(
            "SELECT * FROM feedback_labels WHERE decision_id = ? ORDER BY created_at ASC",
            (decision_id,),
        )
        return [dict(r) for r in await cursor.fetchall()]

    async def list_decisions(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        status: str | None = None,
        app: str | None = None,
        model_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """List recent routing decisions with optional filters."""
        conn = self._require_conn()
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if app is not None:
            clauses.append("app = ?")
            params.append(app)
        if model_id is not None:
            clauses.append("selected_model = ?")
            params.append(model_id)
        where_sql = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        params.extend([limit, offset])
        cursor = await conn.execute(
            f"""
            SELECT
                decision_id, created_at, app, tag, requested_model, mode,
                privacy_level, priority, task_type, selected_model, status,
                escalation_count, total_input_tokens, total_output_tokens,
                total_cost_eur, total_latency_ms
            FROM routing_decisions
            {where_sql}
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
            """,
            params,
        )
        return [dict(r) for r in await cursor.fetchall()]

    async def export_training_rows(
        self,
        *,
        since_iso: str | None = None,
        limit: int = 10000,
    ) -> list[dict[str, Any]]:
        """Export joined decision, attempts, and feedback records for offline analysis/training."""
        conn = self._require_conn()
        params: list[Any] = []
        where_sql = " WHERE d.status IN ('succeeded', 'failed')"
        if since_iso is not None:
            where_sql += " AND d.created_at >= ?"
            params.append(since_iso)
        params.append(limit)
        cursor = await conn.execute(
            f"""
            SELECT
                d.decision_id, d.created_at, d.app, d.tag, d.requested_model,
                d.privacy_level, d.priority, d.task_type, d.policy_version,
                d.signals_json, d.selected_model, d.status, d.escalation_count,
                d.total_input_tokens, d.total_output_tokens, d.total_cost_eur,
                d.total_latency_ms, d.content_retention, d.prompt_sha256
            FROM routing_decisions d
            {where_sql}
            ORDER BY d.created_at ASC
            LIMIT ?
            """,
            params,
        )
        decisions = [dict(r) for r in await cursor.fetchall()]
        rows: list[dict[str, Any]] = []
        for dec in decisions:
            did = str(dec["decision_id"])
            attempts = await self.get_attempts(did)
            feedback = await self.get_feedback(did)
            rows.append(
                {
                    "decision_id": did,
                    "created_at": dec["created_at"],
                    "app": dec["app"],
                    "tag": dec["tag"],
                    "requested_model": dec["requested_model"],
                    "privacy_level": dec["privacy_level"],
                    "priority": dec["priority"],
                    "task_type": dec["task_type"],
                    "policy_version": dec["policy_version"],
                    "signals": json.loads(dec["signals_json"]),
                    "selected_model": dec["selected_model"],
                    "status": dec["status"],
                    "escalation_count": dec["escalation_count"],
                    "total_input_tokens": dec["total_input_tokens"],
                    "total_output_tokens": dec["total_output_tokens"],
                    "total_cost_eur": dec["total_cost_eur"],
                    "total_latency_ms": dec["total_latency_ms"],
                    "content_retention": dec["content_retention"],
                    "prompt_sha256": dec["prompt_sha256"],
                    "attempts": attempts,
                    "feedback": feedback,
                }
            )
        return rows

    async def save_shadow_evaluation(
        self,
        *,
        decision_id: str,
        candidate_policy: str,
        prod_model: str | None,
        shadow_model: str | None,
        prod_est_cost_eur: float,
        shadow_est_cost_eur: float,
        prod_est_latency_s: float,
        shadow_est_latency_s: float,
        shadow_reason: str,
    ) -> str:
        """Persist a shadow-mode policy comparison without affecting live traffic."""
        conn = self._require_conn()
        shadow_id = new_id()
        agreed = 1 if prod_model == shadow_model else 0
        await conn.execute(
            """
            INSERT INTO shadow_evaluations (
                shadow_id, decision_id, created_at, candidate_policy,
                prod_model, shadow_model, agreed,
                prod_est_cost_eur, shadow_est_cost_eur,
                prod_est_latency_s, shadow_est_latency_s, shadow_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                shadow_id,
                decision_id,
                utc_now_iso(),
                candidate_policy,
                prod_model,
                shadow_model,
                agreed,
                prod_est_cost_eur,
                shadow_est_cost_eur,
                prod_est_latency_s,
                shadow_est_latency_s,
                shadow_reason,
            ),
        )
        await conn.commit()
        return shadow_id

    async def get_shadow_summary(self, *, candidate_policy: str | None = None) -> dict[str, Any]:
        """Summarize agreement rate, cost delta, and latency delta for shadow evaluations."""
        conn = self._require_conn()
        params: list[Any] = []
        where_sql = ""
        if candidate_policy is not None:
            where_sql = " WHERE candidate_policy = ?"
            params.append(candidate_policy)

        cur = await conn.execute(
            f"""
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(agreed), 0) AS agreed_count,
                COALESCE(SUM(prod_est_cost_eur), 0.0) AS prod_cost,
                COALESCE(SUM(shadow_est_cost_eur), 0.0) AS shadow_cost,
                COALESCE(AVG(prod_est_latency_s), 0.0) AS avg_prod_lat,
                COALESCE(AVG(shadow_est_latency_s), 0.0) AS avg_shadow_lat
            FROM shadow_evaluations
            {where_sql}
            """,
            params,
        )
        row = await cur.fetchone()
        total = int(row["total"]) if row else 0
        agreed_count = int(row["agreed_count"]) if row else 0
        prod_cost = float(row["prod_cost"]) if row else 0.0
        shadow_cost = float(row["shadow_cost"]) if row else 0.0

        cur_pairs = await conn.execute(
            f"""
            SELECT prod_model, shadow_model, COUNT(*) AS cnt
            FROM shadow_evaluations
            {where_sql}
            GROUP BY prod_model, shadow_model
            ORDER BY cnt DESC
            LIMIT 20
            """,
            params,
        )
        transitions = [
            {
                "prod_model": r["prod_model"],
                "shadow_model": r["shadow_model"],
                "count": int(r["cnt"]),
            }
            for r in await cur_pairs.fetchall()
        ]
        return {
            "candidate_policy": candidate_policy or "all",
            "total_evaluated": total,
            "agreed": agreed_count,
            "disagreed": total - agreed_count,
            "agreement_rate": round(agreed_count / total, 4) if total > 0 else 0.0,
            "prod_est_cost_eur": round(prod_cost, 6),
            "shadow_est_cost_eur": round(shadow_cost, 6),
            "est_cost_delta_eur": round(shadow_cost - prod_cost, 6),
            "avg_prod_est_latency_s": round(float(row["avg_prod_lat"]) if row else 0.0, 2),
            "avg_shadow_est_latency_s": round(float(row["avg_shadow_lat"]) if row else 0.0, 2),
            "transitions": transitions,
        }

    async def save_calibration(
        self, model_id: str, sample_count: int, calibration: dict[str, Any]
    ) -> None:
        """Persist empirical calibration metrics for a model."""
        conn = self._require_conn()
        await conn.execute(
            """
            INSERT INTO model_calibrations (model_id, updated_at, sample_count, calibration_json)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(model_id) DO UPDATE SET
                updated_at = excluded.updated_at,
                sample_count = excluded.sample_count,
                calibration_json = excluded.calibration_json
            """,
            (
                model_id,
                utc_now_iso(),
                sample_count,
                json.dumps(calibration, ensure_ascii=False),
            ),
        )
        await conn.commit()

    async def get_calibrations(self) -> dict[str, dict[str, Any]]:
        """Load all saved model calibrations keyed by model_id."""
        conn = self._require_conn()
        cursor = await conn.execute("SELECT * FROM model_calibrations")
        result: dict[str, dict[str, Any]] = {}
        for row in await cursor.fetchall():
            result[str(row["model_id"])] = {
                "updated_at": row["updated_at"],
                "sample_count": int(row["sample_count"]),
                **json.loads(row["calibration_json"]),
            }
        return result

    async def create_api_key(
        self,
        *,
        app_name: str,
        key_prefix: str,
        key_hash: str,
        role: str = "client",
        include_response_metadata: bool = True,
    ) -> dict[str, Any]:
        """Insert a hashed API key into SQLite (plaintext token is never stored)."""
        conn = self._require_conn()
        key_id = new_id()
        created_at = utc_now_iso()
        await conn.execute(
            """
            INSERT INTO api_keys (
                key_id, app_name, key_prefix, key_hash, role,
                is_active, include_response_metadata, created_at
            ) VALUES (?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (
                key_id,
                app_name,
                key_prefix,
                key_hash,
                role,
                1 if include_response_metadata else 0,
                created_at,
            ),
        )
        await conn.commit()
        return {
            "key_id": key_id,
            "app_name": app_name,
            "key_prefix": key_prefix,
            "role": role,
            "is_active": True,
            "include_response_metadata": include_response_metadata,
            "created_at": created_at,
            "revoked_at": None,
            "last_used_at": None,
        }

    async def lookup_active_api_key(self, key_hash: str) -> dict[str, Any] | None:
        """Look up an active API key by its SHA-256 hash and refresh last_used_at."""
        conn = self._require_conn()
        cursor = await conn.execute(
            """
            SELECT key_id, app_name, role, include_response_metadata
            FROM api_keys
            WHERE key_hash = ? AND is_active = 1
            """,
            (key_hash,),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        await conn.execute(
            "UPDATE api_keys SET last_used_at = ? WHERE key_id = ?",
            (utc_now_iso(), row["key_id"]),
        )
        await conn.commit()
        return dict(row)

    async def list_api_keys(self) -> list[dict[str, Any]]:
        """List all DB-managed API keys without exposing hashes or plaintext."""
        conn = self._require_conn()
        cursor = await conn.execute(
            """
            SELECT
                key_id, app_name, key_prefix, role, is_active,
                include_response_metadata, created_at, revoked_at, last_used_at
            FROM api_keys
            ORDER BY created_at DESC
            """
        )
        return [
            {
                "key_id": str(r["key_id"]),
                "app_name": str(r["app_name"]),
                "key_prefix": str(r["key_prefix"]),
                "role": str(r["role"]),
                "is_active": bool(r["is_active"]),
                "include_response_metadata": bool(r["include_response_metadata"]),
                "created_at": r["created_at"],
                "revoked_at": r["revoked_at"],
                "last_used_at": r["last_used_at"],
            }
            for r in await cursor.fetchall()
        ]

    async def revoke_api_key(self, key_id: str) -> bool:
        """Revoke an API key by id; returns True if a row was updated."""
        conn = self._require_conn()
        cursor = await conn.execute(
            """
            UPDATE api_keys
            SET is_active = 0, revoked_at = ?
            WHERE key_id = ? AND is_active = 1
            """,
            (utc_now_iso(), key_id),
        )
        await conn.commit()
        return cursor.rowcount > 0

    async def upsert_provider(
        self,
        *,
        provider_id: str,
        name: str,
        adapter_type: str,
        endpoint: str,
        auth_type: str,
        auth_env_var: str | None,
        auth_header_name: str | None,
        default_privacy_levels: list[str],
        is_enabled: bool = True,
        auth_secret_enc: str | None = None,
        auth_secret_prefix: str | None = None,
    ) -> dict[str, Any]:
        """Insert or update an API gateway / provider definition in SQLite."""
        conn = self._require_conn()
        now = utc_now_iso()
        privacy_json = json.dumps(default_privacy_levels, ensure_ascii=False)
        await conn.execute(
            """
            INSERT INTO providers (
                provider_id, name, adapter_type, endpoint, auth_type,
                auth_env_var, auth_header_name, auth_secret_enc, auth_secret_prefix,
                default_privacy_levels_json, is_enabled, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(provider_id) DO UPDATE SET
                name = excluded.name,
                adapter_type = excluded.adapter_type,
                endpoint = excluded.endpoint,
                auth_type = excluded.auth_type,
                auth_env_var = excluded.auth_env_var,
                auth_header_name = excluded.auth_header_name,
                auth_secret_enc = excluded.auth_secret_enc,
                auth_secret_prefix = excluded.auth_secret_prefix,
                default_privacy_levels_json = excluded.default_privacy_levels_json,
                is_enabled = excluded.is_enabled,
                updated_at = excluded.updated_at
            """,
            (
                provider_id,
                name,
                adapter_type,
                endpoint,
                auth_type,
                auth_env_var,
                auth_header_name,
                auth_secret_enc,
                auth_secret_prefix,
                privacy_json,
                1 if is_enabled else 0,
                now,
                now,
            ),
        )
        await conn.commit()
        saved = await self.get_provider(provider_id)
        assert saved is not None
        return saved

    async def get_provider(self, provider_id: str) -> dict[str, Any] | None:
        """Fetch a single provider gateway by id (includes ciphertext for internal backend use)."""
        conn = self._require_conn()
        cursor = await conn.execute(
            "SELECT * FROM providers WHERE provider_id = ?",
            (provider_id,),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return {
            "provider_id": str(row["provider_id"]),
            "name": str(row["name"]),
            "adapter_type": str(row["adapter_type"]),
            "endpoint": str(row["endpoint"]),
            "auth_type": str(row["auth_type"]),
            "auth_env_var": row["auth_env_var"],
            "auth_header_name": row["auth_header_name"],
            "auth_secret_enc": row["auth_secret_enc"],
            "auth_secret_prefix": row["auth_secret_prefix"],
            "has_encrypted_secret": bool(row["auth_secret_enc"]),
            "default_privacy_levels": json.loads(row["default_privacy_levels_json"]),
            "is_enabled": bool(row["is_enabled"]),
            "available_models_count": (
                int(row["available_models_count"])
                if row["available_models_count"] is not None
                else None
            ),
            "last_discovered_at": row["last_discovered_at"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    async def list_providers(self, *, include_ciphertext: bool = False) -> list[dict[str, Any]]:
        """List configured provider gateways (omits ciphertext unless explicitly requested)."""
        conn = self._require_conn()
        cursor = await conn.execute("SELECT * FROM providers ORDER BY created_at ASC")
        items: list[dict[str, Any]] = []
        for r in await cursor.fetchall():
            entry: dict[str, Any] = {
                "provider_id": str(r["provider_id"]),
                "name": str(r["name"]),
                "adapter_type": str(r["adapter_type"]),
                "endpoint": str(r["endpoint"]),
                "auth_type": str(r["auth_type"]),
                "auth_env_var": r["auth_env_var"],
                "auth_header_name": r["auth_header_name"],
                "auth_secret_prefix": r["auth_secret_prefix"],
                "has_encrypted_secret": bool(r["auth_secret_enc"]),
                "default_privacy_levels": json.loads(r["default_privacy_levels_json"]),
                "is_enabled": bool(r["is_enabled"]),
                "available_models_count": (
                    int(r["available_models_count"])
                    if r["available_models_count"] is not None
                    else None
                ),
                "last_discovered_at": r["last_discovered_at"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            if include_ciphertext:
                entry["auth_secret_enc"] = r["auth_secret_enc"]
            items.append(entry)
        return items

    async def update_provider_discovery_count(self, provider_id: str, count: int) -> None:
        """Persist last discovered available model count for a provider gateway."""
        conn = self._require_conn()
        await conn.execute(
            """
            UPDATE providers
            SET available_models_count = ?, last_discovered_at = ?
            WHERE provider_id = ?
            """,
            (count, utc_now_iso(), provider_id),
        )
        await conn.commit()

    async def delete_provider(self, provider_id: str) -> bool:
        """Delete a provider gateway by id."""
        conn = self._require_conn()
        cursor = await conn.execute(
            "DELETE FROM providers WHERE provider_id = ?",
            (provider_id,),
        )
        await conn.commit()
        return cursor.rowcount > 0

    async def upsert_registered_model(
        self,
        *,
        model_id: str,
        provider_id: str | None,
        enabled: bool,
        config_dict: dict[str, Any],
    ) -> None:
        """Persist a ModelEntry JSON definition in SQLite."""
        conn = self._require_conn()
        now = utc_now_iso()
        await conn.execute(
            """
            INSERT INTO registered_models (
                model_id, provider_id, enabled, config_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(model_id) DO UPDATE SET
                provider_id = excluded.provider_id,
                enabled = excluded.enabled,
                config_json = excluded.config_json,
                updated_at = excluded.updated_at
            """,
            (
                model_id,
                provider_id,
                1 if enabled else 0,
                json.dumps(config_dict, ensure_ascii=False),
                now,
                now,
            ),
        )
        await conn.commit()

    async def list_registered_models(self) -> list[dict[str, Any]]:
        """Load all dynamically registered models from SQLite."""
        conn = self._require_conn()
        cursor = await conn.execute(
            "SELECT model_id, provider_id, enabled, config_json, created_at, updated_at "
            "FROM registered_models ORDER BY created_at ASC"
        )
        return [
            {
                "model_id": str(r["model_id"]),
                "provider_id": r["provider_id"],
                "enabled": bool(r["enabled"]),
                "config": json.loads(r["config_json"]),
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
            }
            for r in await cursor.fetchall()
        ]

    async def delete_registered_model(self, model_id: str) -> bool:
        """Delete a model from SQLite."""
        conn = self._require_conn()
        cursor = await conn.execute(
            "DELETE FROM registered_models WHERE model_id = ?",
            (model_id,),
        )
        await conn.commit()
        return cursor.rowcount > 0

    async def sync_discovered_models(
        self,
        provider_id: str,
        items: list[dict[str, Any]],
        registered_provider_models: set[str],
    ) -> dict[str, int]:
        """Upsert live discovered models into `discovered_models`, preserving review decisions."""
        conn = self._require_conn()
        now = utc_now_iso()

        existing_cur = await conn.execute(
            "SELECT provider_model, review_status, review_notes FROM discovered_models "
            "WHERE provider_id = ?",
            (provider_id,),
        )
        existing_rows = {
            str(r["provider_model"]): {
                "review_status": str(r["review_status"]),
                "review_notes": r["review_notes"],
            }
            for r in await existing_cur.fetchall()
        }

        await conn.execute(
            "UPDATE discovered_models SET still_listed = 0 WHERE provider_id = ?",
            (provider_id,),
        )

        seen_now: set[str] = set()
        for item in items:
            pm = str(item["provider_model"])
            seen_now.add(pm)
            is_chat = 1 if item.get("is_chat_capable", True) else 0
            supports_thinking = (
                None
                if item.get("supports_thinking") is None
                else (1 if item["supports_thinking"] else 0)
            )
            raw_meta = json.dumps(item.get("raw_metadata") or {}, ensure_ascii=False)
            prev = existing_rows.get(pm)

            if prev is not None:
                next_status = (
                    "approved" if pm in registered_provider_models else prev["review_status"]
                )
                await conn.execute(
                    """
                    UPDATE discovered_models
                    SET display_name = ?,
                        is_chat_capable = ?,
                        input_token_limit = ?,
                        output_token_limit = ?,
                        supports_thinking = ?,
                        detail_summary = ?,
                        raw_metadata_json = ?,
                        review_status = ?,
                        last_seen_at = ?,
                        still_listed = 1
                    WHERE provider_id = ? AND provider_model = ?
                    """,
                    (
                        item.get("display_name"),
                        is_chat,
                        item.get("input_token_limit"),
                        item.get("output_token_limit"),
                        supports_thinking,
                        item.get("detail_summary"),
                        raw_meta,
                        next_status,
                        now,
                        provider_id,
                        pm,
                    ),
                )
            else:
                init_status = "approved" if pm in registered_provider_models else "new"
                await conn.execute(
                    """
                    INSERT INTO discovered_models (
                        provider_id, provider_model, display_name, is_chat_capable,
                        input_token_limit, output_token_limit, supports_thinking,
                        detail_summary, raw_metadata_json, review_status, review_notes,
                        first_seen_at, last_seen_at, still_listed
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        provider_id,
                        pm,
                        item.get("display_name"),
                        is_chat,
                        item.get("input_token_limit"),
                        item.get("output_token_limit"),
                        supports_thinking,
                        item.get("detail_summary"),
                        raw_meta,
                        init_status,
                        None,
                        now,
                        now,
                    ),
                )

        await conn.commit()

        summary_cur = await conn.execute(
            """
            SELECT
                SUM(CASE WHEN still_listed = 1 THEN 1 ELSE 0 END) AS total_listed,
                SUM(CASE WHEN still_listed = 1 AND is_chat_capable = 1 THEN 1 ELSE 0 END)
                    AS chat_capable_count,
                SUM(CASE WHEN still_listed = 1 AND is_chat_capable = 0 THEN 1 ELSE 0 END)
                    AS non_chat_count,
                SUM(CASE WHEN still_listed = 1 AND is_chat_capable = 1 AND review_status = 'new'
                    THEN 1 ELSE 0 END) AS new_count,
                SUM(CASE WHEN still_listed = 1 AND review_status = 'approved' THEN 1 ELSE 0 END)
                    AS approved_count,
                SUM(CASE WHEN still_listed = 1 AND review_status = 'dismissed' THEN 1 ELSE 0 END)
                    AS dismissed_count,
                SUM(CASE WHEN still_listed = 0 THEN 1 ELSE 0 END) AS removed_count
            FROM discovered_models
            WHERE provider_id = ?
            """,
            (provider_id,),
        )
        srow = await summary_cur.fetchone()
        assert srow is not None
        return {
            "total_listed": int(srow["total_listed"] or 0),
            "chat_capable_count": int(srow["chat_capable_count"] or 0),
            "non_chat_count": int(srow["non_chat_count"] or 0),
            "new_count": int(srow["new_count"] or 0),
            "approved_count": int(srow["approved_count"] or 0),
            "dismissed_count": int(srow["dismissed_count"] or 0),
            "removed_count": int(srow["removed_count"] or 0),
        }

    def _row_to_discovered_dict(self, r: aiosqlite.Row) -> dict[str, Any]:
        raw_meta: dict[str, Any] = {}
        if r["raw_metadata_json"]:
            try:
                raw_meta = json.loads(r["raw_metadata_json"])
            except json.JSONDecodeError:
                raw_meta = {}
        return {
            "provider_id": str(r["provider_id"]),
            "provider_model": str(r["provider_model"]),
            "display_name": r["display_name"],
            "is_chat_capable": bool(r["is_chat_capable"]),
            "input_token_limit": (
                int(r["input_token_limit"]) if r["input_token_limit"] is not None else None
            ),
            "output_token_limit": (
                int(r["output_token_limit"]) if r["output_token_limit"] is not None else None
            ),
            "supports_thinking": (
                None if r["supports_thinking"] is None else bool(r["supports_thinking"])
            ),
            "detail_summary": r["detail_summary"],
            "raw_metadata": raw_meta,
            "review_status": str(r["review_status"]),
            "review_notes": r["review_notes"],
            "first_seen_at": str(r["first_seen_at"]),
            "last_seen_at": str(r["last_seen_at"]),
            "still_listed": bool(r["still_listed"]),
        }

    async def list_discovered_models(
        self,
        provider_id: str,
        *,
        status: str | None = None,
        include_non_chat: bool = False,
        only_listed: bool = True,
    ) -> list[dict[str, Any]]:
        """Query persisted discovered models for a gateway without calling external APIs."""
        conn = self._require_conn()
        clauses = ["provider_id = ?"]
        params: list[Any] = [provider_id]
        if only_listed:
            clauses.append("still_listed = 1")
        if not include_non_chat:
            clauses.append("is_chat_capable = 1")
        if status and status != "all":
            clauses.append("review_status = ?")
            params.append(status)

        where_sql = " AND ".join(clauses)
        cursor = await conn.execute(
            f"""
            SELECT * FROM discovered_models
            WHERE {where_sql}
            ORDER BY
                CASE review_status WHEN 'new' THEN 0 WHEN 'approved' THEN 1 ELSE 2 END,
                provider_model ASC
            """,
            tuple(params),
        )
        return [self._row_to_discovered_dict(r) for r in await cursor.fetchall()]

    async def get_discovered_model(
        self, provider_id: str, provider_model: str
    ) -> dict[str, Any] | None:
        """Fetch a single discovered model row by `(provider_id, provider_model)`."""
        conn = self._require_conn()
        cursor = await conn.execute(
            "SELECT * FROM discovered_models WHERE provider_id = ? AND provider_model = ?",
            (provider_id, provider_model),
        )
        row = await cursor.fetchone()
        return self._row_to_discovered_dict(row) if row is not None else None

    async def set_discovered_model_review(
        self,
        provider_id: str,
        provider_model: str,
        *,
        review_status: str | None = None,
        review_notes: str | None = None,
    ) -> bool:
        """Update review status/notes on a discovered model row; returns True if found."""
        conn = self._require_conn()
        cursor = await conn.execute(
            """
            UPDATE discovered_models
            SET review_status = COALESCE(?, review_status),
                review_notes = COALESCE(?, review_notes)
            WHERE provider_id = ? AND provider_model = ?
            """,
            (review_status, review_notes, provider_id, provider_model),
        )
        await conn.commit()
        return cursor.rowcount > 0

    async def get_discovered_counts_by_provider(self) -> dict[str, dict[str, int]]:
        """Return per-provider counts of new pending, chat-available, and dismissed models."""
        conn = self._require_conn()
        cursor = await conn.execute(
            """
            SELECT
                provider_id,
                SUM(CASE WHEN still_listed = 1 AND is_chat_capable = 1 AND review_status = 'new'
                    THEN 1 ELSE 0 END) AS pending_review_count,
                SUM(CASE WHEN still_listed = 1 AND is_chat_capable = 1
                    THEN 1 ELSE 0 END) AS chat_available_count,
                SUM(CASE WHEN still_listed = 1 AND review_status = 'dismissed'
                    THEN 1 ELSE 0 END) AS dismissed_count
            FROM discovered_models
            GROUP BY provider_id
            """
        )
        out: dict[str, dict[str, int]] = {}
        for r in await cursor.fetchall():
            out[str(r["provider_id"])] = {
                "pending_review_count": int(r["pending_review_count"] or 0),
                "chat_available_count": int(r["chat_available_count"] or 0),
                "dismissed_count": int(r["dismissed_count"] or 0),
            }
        return out
