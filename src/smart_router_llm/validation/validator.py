"""Response validation: non-empty, valid JSON, JSON Schema, and literal evidence checks."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import jsonschema

from smart_router_llm.analyzer.request_analyzer import extract_message_text
from smart_router_llm.providers.base import ProviderResult
from smart_router_llm.schemas.openai import ChatCompletionRequest
from smart_router_llm.schemas.routing import RoutingMetadata

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(slots=True)
class ValidationOutcome:
    """Result of validating a model response."""

    passed: bool
    error_codes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _normalize_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip().lower()


def _extract_json_path_values(data: Any, path: str) -> list[str]:
    """Evaluate simple JSONPath expressions like `$.evidence` or `$.items[*].evidence`."""
    cleaned = path.strip()
    if cleaned.startswith("$."):
        cleaned = cleaned[2:]
    elif cleaned.startswith("$"):
        cleaned = cleaned[1:]
    segments = [seg for seg in cleaned.split(".") if seg]

    current: list[Any] = [data]
    for seg in segments:
        next_items: list[Any] = []
        expand_list = seg.endswith("[*]")
        key = seg[:-3] if expand_list else seg
        for item in current:
            if isinstance(item, dict) and key in item:
                val = item[key]
                if expand_list and isinstance(val, list):
                    next_items.extend(val)
                else:
                    next_items.append(val)
        current = next_items
    return [str(v) for v in current if isinstance(v, str) and v.strip()]


def _extract_effective_json_schema(
    request: ChatCompletionRequest,
    metadata: RoutingMetadata,
) -> dict[str, Any] | None:
    if metadata.validation and metadata.validation.json_schema is not None:
        return metadata.validation.json_schema
    if request.response_format and request.response_format.type == "json_schema":
        raw = request.response_format.json_schema
        if isinstance(raw, dict):
            inner = raw.get("schema")
            return inner if isinstance(inner, dict) else raw
    return None


def _collect_leaf_values(data: Any) -> list[Any]:
    """Flatten leaf values in a JSON object/array for empty/unknown ratio inspection."""
    if isinstance(data, dict):
        leaves: list[Any] = []
        for value in data.values():
            leaves.extend(_collect_leaf_values(value))
        return leaves
    if isinstance(data, list):
        leaves = []
        for item in data:
            leaves.extend(_collect_leaf_values(item))
        return leaves
    return [data]


class ResponseValidator:
    """Validates provider responses against OpenAI format constraints and client rules."""

    def validate(
        self,
        result: ProviderResult,
        request: ChatCompletionRequest,
        metadata: RoutingMetadata,
    ) -> ValidationOutcome:
        """Run all applicable checks on `result`."""
        rules = metadata.validation
        require_non_empty = rules.require_non_empty if rules is not None else True
        min_chars = rules.min_chars if rules is not None else 0

        content = (result.content or "").strip()
        has_tools = bool(result.tool_calls)

        if require_non_empty and not content and not has_tools:
            return ValidationOutcome(
                passed=False,
                error_codes=["empty_response"],
                errors=["La respuesta del modelo está vacía y no incluye tool_calls."],
            )

        if min_chars > 0 and not has_tools and len(content) < min_chars:
            return ValidationOutcome(
                passed=False,
                error_codes=["client_validator_failed"],
                errors=[f"La respuesta tiene {len(content)} caracteres (mínimo {min_chars})."],
            )

        schema = _extract_effective_json_schema(request, metadata)
        require_json = (
            schema is not None
            or (
                request.response_format is not None
                and request.response_format.type in {"json_object", "json_schema"}
            )
            or (rules is not None and rules.require_valid_json)
            or (rules is not None and rules.verify_literal_evidence is not None)
            or (rules is not None and rules.max_unknown_ratio is not None)
        )

        if not require_json or has_tools:
            return ValidationOutcome(passed=True)

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            return ValidationOutcome(
                passed=False,
                error_codes=["invalid_json"],
                errors=[f"JSON inválido en la respuesta: {exc.msg} (pos {exc.pos})."],
            )

        errors: list[str] = []
        error_codes: list[str] = []

        if schema is not None:
            validator = jsonschema.Draft202012Validator(schema)
            schema_errors = [err.message for err in validator.iter_errors(parsed)]
            if schema_errors:
                error_codes.append("schema_violation")
                errors.extend(f"JSON Schema: {msg}" for msg in schema_errors[:5])

        if rules is not None and rules.verify_literal_evidence is not None:
            ev_rule = rules.verify_literal_evidence
            citations = _extract_json_path_values(parsed, ev_rule.field_path)
            if not citations:
                error_codes.append("client_validator_failed")
                errors.append(
                    f"No se encontraron citas de evidencia en la ruta '{ev_rule.field_path}'."
                )
            else:
                source_text, _ = extract_message_text(request.messages)
                norm_source = _normalize_text(source_text)
                matched = sum(1 for c in citations if _normalize_text(c) in norm_source)
                ratio = matched / len(citations)
                if ratio < ev_rule.min_match_ratio:
                    error_codes.append("client_validator_failed")
                    errors.append(
                        f"Verificación de evidencia literal insuficiente: "
                        f"{matched}/{len(citations)} citas verificadas "
                        f"(ratio {ratio:.2f} < {ev_rule.min_match_ratio:.2f})."
                    )

        if rules is not None and rules.max_unknown_ratio is not None:
            leaves = _collect_leaf_values(parsed)
            if leaves:
                markers = {_normalize_text(m) for m in rules.unknown_markers}
                unknown_count = sum(
                    1
                    for val in leaves
                    if val is None or (isinstance(val, str) and _normalize_text(val) in markers)
                )
                ratio = unknown_count / len(leaves)
                if ratio > rules.max_unknown_ratio:
                    error_codes.append("client_validator_failed")
                    errors.append(
                        f"Exceso de campos vacíos o 'no consta': "
                        f"{unknown_count}/{len(leaves)} "
                        f"(ratio {ratio:.2f} > {rules.max_unknown_ratio:.2f})."
                    )

        return ValidationOutcome(
            passed=not errors,
            error_codes=error_codes,
            errors=errors,
        )
