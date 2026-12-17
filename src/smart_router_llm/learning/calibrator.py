"""Empirical performance and Bayesian quality calibrator from SQLite telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from smart_router_llm.schemas.config import ModelRegistryConfig
from smart_router_llm.schemas.routing import EstimateRange, TaskType, VerificationStatus
from smart_router_llm.telemetry.store import TelemetryStore

_VERDICT_SCORE: dict[str, float] = {
    "good": 1.0,
    "acceptable": 0.7,
    "bad": 0.0,
}


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * p
    lo = int(idx)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _range_from_samples(
    samples: list[float], *, min_floor: float = 0.01
) -> dict[str, float] | None:
    if not samples:
        return None
    ordered = sorted(samples)
    if len(ordered) == 1:
        v = max(min_floor, ordered[0])
        return {
            "min": round(max(min_floor, v * 0.75), 3),
            "expected": round(v, 3),
            "max": round(v * 1.25, 3),
        }
    p10 = max(min_floor, _percentile(ordered, 0.10))
    p50 = max(p10, _percentile(ordered, 0.50))
    p90 = max(p50, _percentile(ordered, 0.90))
    return {"min": round(p10, 3), "expected": round(p50, 3), "max": round(p90, 3)}


@dataclass(slots=True)
class CalibrationReport:
    """Summary of calibrated models from real SQLite observations."""

    models_calibrated: int
    calibrations: dict[str, dict[str, Any]]


class EmpiricalCalibrator:
    """Calibrates prefill/decode/cold-load speeds and per-task quality from real usage."""

    def __init__(self, store: TelemetryStore, *, prior_weight: float = 3.0) -> None:
        self._store = store
        self._prior_weight = prior_weight

    async def calibrate(
        self,
        registry: ModelRegistryConfig,
        *,
        min_samples: int = 1,
        apply_live: bool = False,
        persist: bool = True,
    ) -> CalibrationReport:
        """Compute empirical metrics from telemetry, optionally persisting and applying live."""
        rows = await self._store.export_training_rows(limit=20000)

        prefill_tps: dict[str, list[float]] = {}
        decode_tps: dict[str, list[float]] = {}
        cold_loads: dict[str, list[float]] = {}
        # Quality observations: (model_id, task_type) -> list of (score, weight)
        quality_obs: dict[str, dict[str, list[tuple[float, float]]]] = {}
        attempt_counts: dict[str, int] = {}

        for row in rows:
            task = str(row.get("task_type") or "general")
            feedbacks = row.get("feedback") or []
            explicit_scores: list[float] = []
            for fb in feedbacks:
                if fb.get("score") is not None:
                    explicit_scores.append(float(fb["score"]))
                elif fb.get("verdict") in _VERDICT_SCORE:
                    explicit_scores.append(_VERDICT_SCORE[str(fb["verdict"])])
            avg_explicit = sum(explicit_scores) / len(explicit_scores) if explicit_scores else None

            for att in row.get("attempts") or []:
                mid = str(att["model_id"])
                attempt_counts[mid] = attempt_counts.get(mid, 0) + 1

                in_tok = att.get("input_tokens") or 0
                out_tok = att.get("output_tokens") or 0
                prefill_ms = att.get("prefill_ms")
                decode_ms = att.get("decode_ms")
                load_ms = att.get("load_ms")

                if in_tok >= 5 and prefill_ms and prefill_ms > 0:
                    prefill_tps.setdefault(mid, []).append(in_tok / (prefill_ms / 1000.0))
                if out_tok >= 3 and decode_ms and decode_ms > 0:
                    decode_tps.setdefault(mid, []).append(out_tok / (decode_ms / 1000.0))
                if load_ms is not None and load_ms >= 500:
                    cold_loads.setdefault(mid, []).append(load_ms / 1000.0)

                # Quality signal
                status = str(att.get("status") or "")
                obs_list = quality_obs.setdefault(mid, {}).setdefault(task, [])
                if status == "succeeded":
                    if avg_explicit is not None and mid == row.get("selected_model"):
                        obs_list.append((avg_explicit, 2.0))
                    else:
                        obs_list.append((0.85, 0.5))
                elif status == "validation_failed":
                    obs_list.append((0.10, 1.5))
                elif status in {"provider_error", "timeout"}:
                    obs_list.append((0.25, 0.5))

        calibrations: dict[str, dict[str, Any]] = {}
        for model in registry.models:
            count = attempt_counts.get(model.id, 0)
            if count < min_samples:
                continue

            perf_cal: dict[str, Any] = {}
            pf_range = _range_from_samples(prefill_tps.get(model.id, []))
            dc_range = _range_from_samples(decode_tps.get(model.id, []))
            cl_range = _range_from_samples(cold_loads.get(model.id, []), min_floor=0.1)
            if pf_range:
                perf_cal["prefill_tokens_per_s"] = pf_range
            if dc_range:
                perf_cal["decode_tokens_per_s"] = dc_range
            if cl_range:
                perf_cal["cold_load_s"] = cl_range

            # Bayesian smoothing per task_type toward existing YAML prior
            by_task_cal: dict[str, float] = {}
            all_weighted_sum = 0.0
            all_weight_total = 0.0
            for task_str, obs in quality_obs.get(model.id, {}).items():
                try:
                    task_enum = TaskType(task_str)
                except ValueError:
                    task_enum = TaskType.GENERAL
                prior = model.quality_profile.score_for(task_enum)
                w_sum = sum(s * w for s, w in obs)
                w_tot = sum(w for _, w in obs)
                posterior = (self._prior_weight * prior + w_sum) / (self._prior_weight + w_tot)
                by_task_cal[task_enum.value] = round(min(1.0, max(0.0, posterior)), 4)
                all_weighted_sum += w_sum
                all_weight_total += w_tot

            default_prior = model.quality_profile.default
            default_cal = (
                (self._prior_weight * default_prior + all_weighted_sum)
                / (self._prior_weight + all_weight_total)
                if all_weight_total > 0
                else default_prior
            )

            cal_entry: dict[str, Any] = {
                "sample_count": count,
                "performance": perf_cal,
                "quality_profile": {
                    "default": round(min(1.0, max(0.0, default_cal)), 4),
                    "by_task": by_task_cal,
                },
            }
            calibrations[model.id] = cal_entry
            if persist:
                await self._store.save_calibration(model.id, count, cal_entry)

        if apply_live and calibrations:
            apply_calibrations_to_registry(registry, calibrations)

        return CalibrationReport(
            models_calibrated=len(calibrations),
            calibrations=calibrations,
        )


def apply_calibrations_to_registry(
    registry: ModelRegistryConfig,
    calibrations: dict[str, dict[str, Any]],
) -> int:
    """Apply calibrated performance and quality values to an in-memory ModelRegistryConfig."""
    applied = 0
    for model in registry.models:
        cal = calibrations.get(model.id)
        if not cal:
            continue
        perf = cal.get("performance") or {}
        perf_changed = False
        if "prefill_tokens_per_s" in perf:
            model.performance.prefill_tokens_per_s = EstimateRange.model_validate(
                perf["prefill_tokens_per_s"]
            )
            perf_changed = True
        if "decode_tokens_per_s" in perf:
            model.performance.decode_tokens_per_s = EstimateRange.model_validate(
                perf["decode_tokens_per_s"]
            )
            perf_changed = True
        if "cold_load_s" in perf:
            model.performance.cold_load_s = EstimateRange.model_validate(perf["cold_load_s"])
            perf_changed = True
        if perf_changed:
            model.performance.verification_status = VerificationStatus.MEASURED

        qual = cal.get("quality_profile") or {}
        if "default" in qual:
            model.quality_profile.default = float(qual["default"])
            model.quality_profile.verification_status = VerificationStatus.CALIBRATED
        for task_name, val in (qual.get("by_task") or {}).items():
            try:
                model.quality_profile.by_task[TaskType(task_name)] = float(val)
            except ValueError:
                continue
        applied += 1
    return applied
