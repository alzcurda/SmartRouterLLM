"""OpenAI-compatible API request and response schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from smart_router_llm.schemas.routing import RoutingMetadata


class ChatMessage(BaseModel):
    """OpenAI chat completion message."""

    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


class ResponseFormat(BaseModel):
    """OpenAI response_format specification (text, json_object, json_schema)."""

    model_config = ConfigDict(extra="allow")

    type: Literal["text", "json_object", "json_schema"] = "text"
    json_schema: dict[str, Any] | None = None


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible POST /v1/chat/completions payload plus optional smart_router block."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(min_length=1)
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False
    stop: str | list[str] | None = None
    response_format: ResponseFormat | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    seed: int | None = None
    smart_router: RoutingMetadata | None = None

    @property
    def effective_max_tokens(self) -> int | None:
        """Return explicit output token cap if supplied."""
        return self.max_completion_tokens or self.max_tokens


class UsageStats(BaseModel):
    """Token usage summary."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChoiceMessage(BaseModel):
    """Assistant message inside a completion choice."""

    role: Literal["assistant"] = "assistant"
    content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class CompletionChoice(BaseModel):
    """Single choice in ChatCompletionResponse."""

    index: int = 0
    message: ChoiceMessage
    finish_reason: str | None = "stop"


class SmartRouterResponseMetadata(BaseModel):
    """Explainability metadata attached to Smart Router LLM responses."""

    decision_id: str
    selected_model: str
    provider: str
    reason: str
    escalations: int = 0
    cost_eur: float = 0.0
    latency_ms: int = 0
    validation_passed: bool | None = None


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible chat completion response with optional smart_router metadata."""

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[CompletionChoice]
    usage: UsageStats
    smart_router: SmartRouterResponseMetadata | None = None


class ModelListItem(BaseModel):
    """Single model entry returned by GET /v1/models."""

    id: str
    object: Literal["model"] = "model"
    created: int = 0
    owned_by: str


class ModelListResponse(BaseModel):
    """OpenAI-compatible GET /v1/models response."""

    object: Literal["list"] = "list"
    data: list[ModelListItem]
