"""Zero-dependency lightweight logistic regression router/complexity classifier."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from smart_router_llm.schemas.routing import RequestSignals, TaskType

_TASK_TYPES: tuple[TaskType, ...] = (
    TaskType.CLASSIFICATION,
    TaskType.EXTRACTION,
    TaskType.SUMMARIZATION,
    TaskType.REASONING,
    TaskType.CODE,
    TaskType.WRITING,
    TaskType.GENERAL,
)

FEATURE_NAMES: tuple[str, ...] = (
    "bias",
    "log_input_tokens",
    "log_output_tokens",
    "heuristic_complexity",
    "requires_json_mode",
    "requires_strict_json_schema",
    "requires_tool_calling",
    "has_code_blocks",
    "has_tables",
    "log_message_count",
    *(f"task_{t.value}" for t in _TASK_TYPES),
)

_VERDICT_POSITIVE: dict[str, float] = {
    "good": 1.0,
    "acceptable": 0.75,
    "bad": 0.0,
}


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0
    if z <= -35.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def extract_features_from_dict(
    signals: dict[str, Any], task_type: str | None = None
) -> list[float]:
    """Convert serialized RequestSignals into a deterministic, auditable feature vector."""
    in_est = signals.get("input_tokens_estimate") or {}
    out_est = signals.get("output_tokens_estimate") or {}
    in_tok = float(in_est.get("expected", 0.0)) if isinstance(in_est, dict) else 0.0
    out_tok = float(out_est.get("expected", 0.0)) if isinstance(out_est, dict) else 0.0
    resolved_task = task_type or str(signals.get("inferred_task_type") or "general")

    vec: list[float] = [
        1.0,
        math.log1p(max(0.0, in_tok)) / 10.0,
        math.log1p(max(0.0, out_tok)) / 8.0,
        float(signals.get("complexity_score", 0.3)),
        1.0 if signals.get("requires_json_mode") else 0.0,
        1.0 if signals.get("requires_strict_json_schema") else 0.0,
        1.0 if signals.get("requires_tool_calling") else 0.0,
        1.0 if signals.get("has_code_blocks") else 0.0,
        1.0 if signals.get("has_tables") else 0.0,
        math.log1p(max(1.0, float(signals.get("message_count", 1)))) / 4.0,
    ]
    for t in _TASK_TYPES:
        vec.append(1.0 if resolved_task == t.value else 0.0)
    return vec


def extract_features(signals: RequestSignals, task_type: TaskType) -> list[float]:
    """Convert a RequestSignals model into the classifier feature vector."""
    return extract_features_from_dict(signals.model_dump(mode="json"), task_type=task_type.value)


def _fit_logistic_regression(
    xs: list[list[float]],
    ys: list[float],
    *,
    epochs: int = 160,
    lr: float = 0.25,
    l2: float = 0.05,
) -> tuple[list[float], float, float]:
    """Train L2-regularized binary logistic regression with pure Python gradient descent."""
    dim = len(FEATURE_NAMES)
    weights = [0.0] * dim
    n = len(xs)
    if n == 0:
        return weights, 0.0, 0.0

    for _ in range(epochs):
        grads = [0.0] * dim
        for x, y in zip(xs, ys, strict=True):
            pred = _sigmoid(sum(w * xi for w, xi in zip(weights, x, strict=True)))
            err = pred - y
            for j in range(dim):
                grads[j] += err * x[j]
        for j in range(dim):
            reg = 0.0 if j == 0 else l2 * weights[j]  # Do not regularize bias
            weights[j] -= lr * ((grads[j] / n) + reg)

    correct = 0
    loss = 0.0
    for x, y in zip(xs, ys, strict=True):
        p = min(
            1.0 - 1e-9, max(1e-9, _sigmoid(sum(w * xi for w, xi in zip(weights, x, strict=True))))
        )
        if (p >= 0.5) == (y >= 0.5):
            correct += 1
        loss += -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))
    return ([round(w, 6) for w in weights], round(correct / n, 4), round(loss / n, 4))


@dataclass(slots=True)
class ModelClassifierEntry:
    """Trained per-model success predictor weights and training stats."""

    weights: list[float]
    sample_count: int
    train_accuracy: float
    train_log_loss: float


@dataclass(slots=True)
class LearnedRoutingArtifact:
    """Auditable JSON artifact containing per-model success classifiers."""

    version: int
    feature_names: list[str]
    models: dict[str, ModelClassifierEntry]
    total_samples: int

    def predict_success_prob(
        self, model_id: str, signals: RequestSignals, task_type: TaskType
    ) -> float | None:
        """Predict probability of a good outcome for `(model_id, signals)` or None if untrained."""
        entry = self.models.get(model_id)
        if entry is None or len(entry.weights) != len(FEATURE_NAMES):
            return None
        feats = extract_features(signals, task_type)
        z = sum(w * x for w, x in zip(entry.weights, feats, strict=True))
        return round(_sigmoid(z), 4)

    def to_dict(self) -> dict[str, Any]:
        """Serialize artifact to JSON-compatible dict."""
        return {
            "version": self.version,
            "feature_names": self.feature_names,
            "total_samples": self.total_samples,
            "models": {
                mid: {
                    "weights": entry.weights,
                    "sample_count": entry.sample_count,
                    "train_accuracy": entry.train_accuracy,
                    "train_log_loss": entry.train_log_loss,
                }
                for mid, entry in self.models.items()
            },
        }

    def save(self, path: str | Path) -> None:
        """Write JSON artifact to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> LearnedRoutingArtifact:
        """Load trained JSON artifact from disk."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        models: dict[str, ModelClassifierEntry] = {}
        for mid, mdata in (raw.get("models") or {}).items():
            models[mid] = ModelClassifierEntry(
                weights=[float(w) for w in mdata["weights"]],
                sample_count=int(mdata["sample_count"]),
                train_accuracy=float(mdata.get("train_accuracy", 0.0)),
                train_log_loss=float(mdata.get("train_log_loss", 0.0)),
            )
        return cls(
            version=int(raw.get("version", 1)),
            feature_names=list(raw.get("feature_names") or FEATURE_NAMES),
            models=models,
            total_samples=int(raw.get("total_samples", 0)),
        )


def train_routing_artifact(
    training_rows: list[dict[str, Any]],
    *,
    min_samples_per_model: int = 3,
) -> LearnedRoutingArtifact:
    """Train per-model logistic classifiers from exported SQLite decision/attempt/feedback rows."""
    per_model_xy: dict[str, tuple[list[list[float]], list[float]]] = {}
    total_samples = 0

    for row in training_rows:
        signals = row.get("signals") or {}
        task_type = row.get("task_type")
        feats = extract_features_from_dict(signals, task_type=task_type)

        feedbacks = row.get("feedback") or []
        fb_scores: list[float] = []
        for fb in feedbacks:
            if fb.get("score") is not None:
                fb_scores.append(float(fb["score"]))
            elif fb.get("verdict") in _VERDICT_POSITIVE:
                fb_scores.append(_VERDICT_POSITIVE[str(fb["verdict"])])
        avg_fb = sum(fb_scores) / len(fb_scores) if fb_scores else None

        for att in row.get("attempts") or []:
            mid = str(att["model_id"])
            status = str(att.get("status") or "")
            label: float | None = None
            if status == "succeeded":
                label = avg_fb if (avg_fb is not None and mid == row.get("selected_model")) else 1.0
            elif status in {"validation_failed", "provider_error", "timeout"}:
                label = 0.0

            if label is None:
                continue
            xs, ys = per_model_xy.setdefault(mid, ([], []))
            xs.append(feats)
            ys.append(label)
            total_samples += 1

    trained_models: dict[str, ModelClassifierEntry] = {}
    for mid, (xs, ys) in per_model_xy.items():
        if len(xs) < min_samples_per_model:
            continue
        weights, acc, loss = _fit_logistic_regression(xs, ys)
        trained_models[mid] = ModelClassifierEntry(
            weights=weights,
            sample_count=len(xs),
            train_accuracy=acc,
            train_log_loss=loss,
        )

    return LearnedRoutingArtifact(
        version=1,
        feature_names=list(FEATURE_NAMES),
        models=trained_models,
        total_samples=total_samples,
    )
