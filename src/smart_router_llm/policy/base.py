"""Pluggable Scorer interface for candidate ranking (extensible in Phase 3)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from smart_router_llm.estimator.cost_latency import ModelEstimate
from smart_router_llm.schemas.config import ModelEntry
from smart_router_llm.schemas.routing import Priority, RequestSignals, TaskType


@dataclass(slots=True)
class EligibleCandidate:
    """A model that passed all hard rules together with its precomputed estimate."""

    model: ModelEntry
    estimate: ModelEstimate


@dataclass(slots=True)
class ScoredCandidate:
    """Candidate scored by a Scorer implementation."""

    candidate: EligibleCandidate
    expected_quality: float
    score: float
    reason: str


class Scorer(ABC):
    """Abstract scoring strategy for ranking eligible candidate models."""

    @abstractmethod
    def score(
        self,
        candidates: list[EligibleCandidate],
        signals: RequestSignals,
        priority: Priority,
        task_type: TaskType,
    ) -> list[ScoredCandidate]:
        """Rank eligible candidates in descending order of score."""
