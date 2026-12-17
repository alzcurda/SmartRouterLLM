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

CREATE INDEX IF NOT EXISTS idx_decisions_created_at ON routing_decisions(created_at);
CREATE INDEX IF NOT EXISTS idx_decisions_app_created ON routing_decisions(app, created_at);
CREATE INDEX IF NOT EXISTS idx_decisions_model_created
    ON routing_decisions(selected_model, created_at);
CREATE INDEX IF NOT EXISTS idx_attempts_decision_id ON execution_attempts(decision_id);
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
