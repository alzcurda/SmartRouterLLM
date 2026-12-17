"""Prefill/decode latency and monetary cost range estimator."""

from __future__ import annotations

from dataclasses import dataclass

from smart_router_llm.ledger.budget import calculate_cost_eur
from smart_router_llm.schemas.config import CurrencyConfig, ModelEntry
from smart_router_llm.schemas.routing import EstimateRange, LatencyBreakdown, RequestSignals


@dataclass(slots=True)
class ModelEstimate:
    """Estimated cost and latency ranges for a single model on a request."""

    cost_eur: EstimateRange
    latency_s: EstimateRange
    latency_breakdown_s: LatencyBreakdown
    contains_unverified_assumptions: bool


class CostLatencyEstimator:
    """Models prefill, decode, base, and cold-load latency separately with uncertainty ranges."""

    def __init__(self, currency: CurrencyConfig) -> None:
        self._currency = currency

    def estimate(
        self,
        model: ModelEntry,
        signals: RequestSignals,
        assume_warm: bool = False,
        queue_wait_s: EstimateRange | None = None,
    ) -> ModelEstimate:
        """Compute cost and latency [min, expected, max] ranges for `model`."""
        in_tok = signals.input_tokens_estimate
        out_tok = signals.output_tokens_estimate
        perf = model.performance

        # Faster throughput + fewer tokens -> min latency; slower throughput + more tokens -> max
        prefill_min = in_tok.min / max(perf.prefill_tokens_per_s.max, 1e-6)
        prefill_exp = in_tok.expected / max(perf.prefill_tokens_per_s.expected, 1e-6)
        prefill_max = in_tok.max / max(perf.prefill_tokens_per_s.min, 1e-6)
        prefill_range = EstimateRange(
            min=round(prefill_min, 3),
            expected=round(max(prefill_min, prefill_exp), 3),
            max=round(max(prefill_exp, prefill_max), 3),
        )

        decode_min = out_tok.min / max(perf.decode_tokens_per_s.max, 1e-6)
        decode_exp = out_tok.expected / max(perf.decode_tokens_per_s.expected, 1e-6)
        decode_max = out_tok.max / max(perf.decode_tokens_per_s.min, 1e-6)
        decode_range = EstimateRange(
            min=round(decode_min, 3),
            expected=round(max(decode_min, decode_exp), 3),
            max=round(max(decode_exp, decode_max), 3),
        )

        if assume_warm:
            cold_range = EstimateRange(min=0.0, expected=0.0, max=0.0)
        else:
            # Best case: already warm (0.0); expected: configured cold-load; worst: max cold-load
            cold_range = EstimateRange(
                min=0.0,
                expected=round(perf.cold_load_s.expected, 3),
                max=round(perf.cold_load_s.max, 3),
            )

        base_range = perf.base_latency_s
        wait_range = queue_wait_s or EstimateRange(min=0.0, expected=0.0, max=0.0)
        total_min = (
            base_range.min + cold_range.min + prefill_range.min + decode_range.min + wait_range.min
        )
        total_exp = (
            base_range.expected
            + cold_range.expected
            + prefill_range.expected
            + decode_range.expected
            + wait_range.expected
        )
        total_max = (
            base_range.max + cold_range.max + prefill_range.max + decode_range.max + wait_range.max
        )
        total_latency = EstimateRange(
            min=round(total_min, 3),
            expected=round(max(total_min, total_exp), 3),
            max=round(max(total_exp, total_max), 3),
        )

        cost_min = calculate_cost_eur(model, int(in_tok.min), int(out_tok.min), self._currency)
        cost_exp = calculate_cost_eur(
            model, int(in_tok.expected), int(out_tok.expected), self._currency
        )
        cost_max = calculate_cost_eur(model, int(in_tok.max), int(out_tok.max), self._currency)
        cost_range = EstimateRange(
            min=round(cost_min, 6),
            expected=round(max(cost_min, cost_exp), 6),
            max=round(max(cost_exp, cost_max), 6),
        )

        return ModelEstimate(
            cost_eur=cost_range,
            latency_s=total_latency,
            latency_breakdown_s=LatencyBreakdown(
                cold_load=cold_range,
                prefill=prefill_range,
                decode=decode_range,
                base=base_range,
                queue_wait=wait_range,
            ),
            contains_unverified_assumptions=model.has_unverified_data,
        )
