"""Deterministic request analyzer computing complexity, capabilities, and token ranges."""

from __future__ import annotations

import json
import re

from smart_router_llm.schemas.config import HeuristicsConfig
from smart_router_llm.schemas.openai import ChatCompletionRequest, ChatMessage
from smart_router_llm.schemas.routing import (
    EstimateRange,
    RequestSignals,
    RoutingMetadata,
    TaskType,
)

_CODE_FENCE_RE = re.compile(
    r"```|\bdef\s+\w+\(|\bclass\s+\w+|\bSELECT\s+.+\s+FROM\b", re.IGNORECASE
)
_TABLE_RE = re.compile(r"(?:\|[^|\n]+\|){2,}|\t.+\t")
_SPANISH_MARKERS = re.compile(
    r"\b(el|la|los|las|que|para|con|por|una|como|pero|según|extrae|resume|analiza|código)\b",
    re.IGNORECASE,
)
_ENGLISH_MARKERS = re.compile(
    r"\b(the|and|for|with|that|this|from|extract|summarize|analyze|code|please)\b",
    re.IGNORECASE,
)

_TASK_KEYWORDS: list[tuple[TaskType, re.Pattern[str]]] = [
    (
        TaskType.EXTRACTION,
        re.compile(
            r"\b(extrae|extracción|extract|parse|parsea|json|campos|entidades|factura|contrato)\b",
            re.IGNORECASE,
        ),
    ),
    (
        TaskType.CLASSIFICATION,
        re.compile(
            r"\b(clasifica|clasificación|classify|categoría|category|sentiment|etiqueta|label)\b",
            re.IGNORECASE,
        ),
    ),
    (
        TaskType.SUMMARIZATION,
        re.compile(
            r"\b(resume|resumen|resumir|summarize|summary|tl;dr|puntos clave)\b",
            re.IGNORECASE,
        ),
    ),
    (
        TaskType.CODE,
        re.compile(
            r"\b(código|program|python|typescript|sql|refactor|debug|bug|función|function|script)\b",
            re.IGNORECASE,
        ),
    ),
    (
        TaskType.REASONING,
        re.compile(
            r"\b(razona|demuestra|arquitectura|compara|trade-?off|evalúa|diagnóstico|prove|analyze)\b",
            re.IGNORECASE,
        ),
    ),
    (
        TaskType.WRITING,
        re.compile(
            r"\b(redacta|escribe|correo|email|artículo|draft|write|rewrit|tono)\b",
            re.IGNORECASE,
        ),
    ),
]


def extract_message_text(messages: list[ChatMessage]) -> tuple[str, bool]:
    """Flatten message text content and detect whether multimodal vision parts are present."""
    parts: list[str] = []
    has_vision = False
    for msg in messages:
        if isinstance(msg.content, str):
            parts.append(msg.content)
        elif isinstance(msg.content, list):
            for block in msg.content:
                block_type = str(block.get("type", ""))
                if block_type in {"image_url", "input_image", "image"}:
                    has_vision = True
                elif block_type == "text" and isinstance(block.get("text"), str):
                    parts.append(block["text"])
        if msg.tool_calls:
            parts.append(json.dumps(msg.tool_calls, ensure_ascii=False))
    return "\n".join(parts), has_vision


def estimate_token_range_from_chars(char_count: int, message_count: int) -> EstimateRange:
    """Estimate input tokens as an explicit uncertainty range (approx. 3.2..4.6 chars/token)."""
    overhead = message_count * 6
    if char_count <= 0:
        base = float(max(1, overhead))
        return EstimateRange(min=base, expected=base, max=base + 4.0)
    low = max(1.0, (char_count / 4.6) + overhead)
    expected = max(low, (char_count / 3.8) + overhead)
    high = max(expected, (char_count / 3.1) + overhead)
    return EstimateRange(min=round(low, 1), expected=round(expected, 1), max=round(high, 1))


def detect_language(text: str) -> str:
    """Lightweight heuristic language detector (es / en / unknown)."""
    es_hits = len(_SPANISH_MARKERS.findall(text))
    en_hits = len(_ENGLISH_MARKERS.findall(text))
    if es_hits == 0 and en_hits == 0:
        return "unknown"
    if es_hits >= en_hits:
        return "es"
    return "en"


class RequestAnalyzer:
    """Extracts deterministic routing signals from an incoming OpenAI chat request."""

    def __init__(self, heuristics: HeuristicsConfig) -> None:
        self._heuristics = heuristics

    def analyze(
        self,
        request: ChatCompletionRequest,
        metadata: RoutingMetadata,
    ) -> RequestSignals:
        """Compute tokens, task type, capability requirements, and complexity score."""
        text, has_vision = extract_message_text(request.messages)
        tool_text = json.dumps(request.tools, ensure_ascii=False) if request.tools else ""
        schema_text = ""
        if request.response_format and request.response_format.json_schema:
            schema_text = json.dumps(request.response_format.json_schema, ensure_ascii=False)

        total_chars = len(text) + len(tool_text) + len(schema_text)
        input_tokens = estimate_token_range_from_chars(total_chars, len(request.messages))

        requires_json_mode = False
        requires_strict_schema = False
        if request.response_format is not None:
            if request.response_format.type == "json_object":
                requires_json_mode = True
            elif request.response_format.type == "json_schema":
                requires_json_mode = True
                requires_strict_schema = True
        if metadata.validation is not None:
            if metadata.validation.require_valid_json:
                requires_json_mode = True
            if metadata.validation.json_schema is not None:
                requires_json_mode = True
                requires_strict_schema = True

        requires_tools = bool(request.tools)
        has_code = bool(_CODE_FENCE_RE.search(text))
        has_tables = bool(_TABLE_RE.search(text))
        language = detect_language(text)

        inferred_task = self._infer_task_type(
            text=text,
            explicit=metadata.task_type,
            requires_json=requires_json_mode,
            has_code=has_code,
        )

        output_tokens = self._estimate_output_tokens(
            request=request,
            metadata=metadata,
            task_type=inferred_task,
        )

        complexity = self._compute_complexity(
            input_tokens_expected=input_tokens.expected,
            task_type=inferred_task,
            requires_strict_schema=requires_strict_schema,
            requires_tools=requires_tools,
            has_code=has_code,
            has_tables=has_tables,
        )

        return RequestSignals(
            input_chars=total_chars,
            input_tokens_estimate=input_tokens,
            output_tokens_estimate=output_tokens,
            message_count=len(request.messages),
            inferred_task_type=inferred_task,
            requires_json_mode=requires_json_mode,
            requires_strict_json_schema=requires_strict_schema,
            requires_tool_calling=requires_tools,
            requires_streaming=request.stream,
            requires_vision=has_vision,
            has_code_blocks=has_code,
            has_tables=has_tables,
            detected_language=language,
            complexity_score=complexity,
        )

    def _infer_task_type(
        self,
        text: str,
        explicit: TaskType | None,
        requires_json: bool,
        has_code: bool,
    ) -> TaskType:
        if explicit is not None:
            return explicit
        if has_code:
            return TaskType.CODE
        for task, pattern in _TASK_KEYWORDS:
            if pattern.search(text):
                return task
        if requires_json:
            return TaskType.EXTRACTION
        return TaskType.GENERAL

    def _estimate_output_tokens(
        self,
        request: ChatCompletionRequest,
        metadata: RoutingMetadata,
        task_type: TaskType,
    ) -> EstimateRange:
        if metadata.expected_output_tokens is not None:
            exp = float(metadata.expected_output_tokens)
            return EstimateRange(
                min=round(max(1.0, exp * 0.6), 1),
                expected=round(exp, 1),
                max=round(exp * 1.5, 1),
            )

        default_exp = float(self._heuristics.default_expected_output_tokens.get(task_type, 512))
        cap = request.effective_max_tokens
        if cap is not None:
            cap_f = float(cap)
            exp = min(default_exp, cap_f * 0.75)
            return EstimateRange(
                min=round(max(1.0, exp * 0.4), 1),
                expected=round(max(1.0, exp), 1),
                max=round(cap_f, 1),
            )
        return EstimateRange(
            min=round(max(1.0, default_exp * 0.4), 1),
            expected=round(default_exp, 1),
            max=round(default_exp * 1.8, 1),
        )

    def _compute_complexity(
        self,
        input_tokens_expected: float,
        task_type: TaskType,
        requires_strict_schema: bool,
        requires_tools: bool,
        has_code: bool,
        has_tables: bool,
    ) -> float:
        score = 0.25
        long_threshold = float(self._heuristics.long_input_tokens_threshold)
        score += min(0.30, (input_tokens_expected / long_threshold) * 0.25)

        task_bonus = {
            TaskType.CLASSIFICATION: 0.0,
            TaskType.SUMMARIZATION: 0.10,
            TaskType.WRITING: 0.12,
            TaskType.EXTRACTION: 0.18,
            TaskType.CODE: 0.22,
            TaskType.REASONING: 0.28,
            TaskType.GENERAL: 0.08,
        }.get(task_type, 0.08)
        score += task_bonus

        if requires_strict_schema:
            score += 0.10
        if requires_tools:
            score += 0.10
        if has_code:
            score += 0.07
        if has_tables:
            score += 0.05

        return round(min(1.0, max(0.0, score)), 3)
