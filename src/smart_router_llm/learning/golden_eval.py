"""Offline golden-set evaluation CLI with mandatory pre-run budget estimate and confirmation."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import jsonschema


@dataclass(slots=True)
class GoldenCase:
    """Single evaluation case loaded from a JSONL golden set."""

    case_id: str
    request: dict[str, Any]
    expected: dict[str, Any]


@dataclass(slots=True)
class GoldenCaseResult:
    """Outcome of executing one golden case against Smart Router LLM."""

    case_id: str
    passed: bool
    decision_id: str | None
    selected_model: str | None
    cost_eur: float
    latency_ms: int
    escalations: int
    notes: str


def load_golden_set(path: str | Path) -> list[GoldenCase]:
    """Read a JSONL golden set file."""
    cases: list[GoldenCase] = []
    for idx, raw_line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        item = json.loads(line)
        case_id = str(item.get("id") or f"case-{idx}")
        req = dict(item["request"])
        expected = dict(item.get("expected") or {})
        cases.append(GoldenCase(case_id=case_id, request=req, expected=expected))
    if not cases:
        raise ValueError(f"El golden set '{path}' no contiene casos válidos.")
    return cases


def evaluate_case_output(content: str, expected: dict[str, Any]) -> tuple[bool, str]:
    """Evaluate response text against declarative expected assertions."""
    if not expected:
        ok = bool(content.strip())
        return ok, "Respuesta no vacía." if ok else "Respuesta vacía."

    errors: list[str] = []
    if "exact" in expected and content.strip() != str(expected["exact"]).strip():
        errors.append(
            f"Se esperaba exact='{expected['exact']}', obtenido='{content.strip()[:80]}'."
        )

    for needle in expected.get("must_contain") or []:
        if str(needle).lower() not in content.lower():
            errors.append(f"Falta subcadena esperada: '{needle}'.")

    for forbidden in expected.get("must_not_contain") or []:
        if str(forbidden).lower() in content.lower():
            errors.append(f"Aparece subcadena prohibida: '{forbidden}'.")

    if "json_schema" in expected:
        try:
            parsed = json.loads(content)
            validator = jsonschema.Draft202012Validator(expected["json_schema"])
            schema_errs = [e.message for e in validator.iter_errors(parsed)]
            if schema_errs:
                errors.extend(f"Schema: {m}" for m in schema_errs[:3])
        except json.JSONDecodeError as exc:
            errors.append(f"JSON inválido: {exc.msg}")

    if errors:
        return False, "; ".join(errors)
    return True, "Todas las aserciones del golden set superadas."


def estimate_golden_batch(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    cases: list[GoldenCase],
    *,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Call POST /v1/router/estimate/batch to preview cost and latency before execution."""
    reqs: list[dict[str, Any]] = []
    for case in cases:
        req = dict(case.request)
        if model_override is not None:
            req["model"] = model_override
        reqs.append(req)
    resp = client.post(
        f"{base_url.rstrip('/')}/v1/router/estimate/batch",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"requests": reqs},
        timeout=60.0,
    )
    resp.raise_for_status()
    data: dict[str, Any] = resp.json()
    return data


def run_golden_evaluation(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    cases: list[GoldenCase],
    *,
    model_override: str | None = None,
    auto_confirm: bool = False,
    confirm_fn: Callable[[dict[str, Any]], bool] | None = None,
    record_feedback: bool = True,
) -> dict[str, Any]:
    """Estimate batch budget, require confirmation, execute golden set, and label results."""
    estimate = estimate_golden_batch(
        client, base_url, api_key, cases, model_override=model_override
    )

    if not auto_confirm:
        approved = (
            confirm_fn(estimate) if confirm_fn is not None else _prompt_confirmation(estimate)
        )
        if not approved:
            return {
                "status": "cancelled_by_user",
                "estimate": estimate,
                "results": [],
            }

    headers = {"Authorization": f"Bearer {api_key}"}
    results: list[GoldenCaseResult] = []
    passed_count = 0
    total_cost = 0.0
    total_latency_ms = 0

    for case in cases:
        req_payload = dict(case.request)
        if model_override is not None:
            req_payload["model"] = model_override
        sr = dict(req_payload.get("smart_router") or {})
        sr["mode"] = "auto"
        sr.setdefault("traffic_class", "batch")
        sr.setdefault("tag", "golden_eval")
        req_payload["smart_router"] = sr

        resp = client.post(
            f"{base_url.rstrip('/')}/v1/chat/completions",
            headers=headers,
            json=req_payload,
            timeout=600.0,
        )
        decision_id = resp.headers.get("X-SmartRouter-Decision-Id")
        if resp.status_code != 200:
            results.append(
                GoldenCaseResult(
                    case_id=case.case_id,
                    passed=False,
                    decision_id=decision_id,
                    selected_model=resp.headers.get("X-SmartRouter-Model"),
                    cost_eur=0.0,
                    latency_ms=0,
                    escalations=0,
                    notes=f"HTTP {resp.status_code}: {resp.text[:200]}",
                )
            )
            continue

        body = resp.json()
        content = str(body["choices"][0]["message"].get("content") or "")
        sr_meta = body.get("smart_router") or {}
        selected_model = str(sr_meta.get("selected_model") or body.get("model") or "")
        cost_eur = float(sr_meta.get("cost_eur") or 0.0)
        latency_ms = int(sr_meta.get("latency_ms") or 0)
        escalations = int(sr_meta.get("escalations") or 0)

        ok, notes = evaluate_case_output(content, case.expected)
        if ok:
            passed_count += 1
        total_cost += cost_eur
        total_latency_ms += latency_ms

        if record_feedback and decision_id:
            client.post(
                f"{base_url.rstrip('/')}/v1/router/decisions/{decision_id}/feedback",
                headers=headers,
                json={
                    "verdict": "good" if ok else "bad",
                    "source": "golden_eval",
                    "score": 1.0 if ok else 0.0,
                    "notes": f"[{case.case_id}] {notes}",
                },
                timeout=30.0,
            )

        results.append(
            GoldenCaseResult(
                case_id=case.case_id,
                passed=ok,
                decision_id=decision_id,
                selected_model=selected_model,
                cost_eur=cost_eur,
                latency_ms=latency_ms,
                escalations=escalations,
                notes=notes,
            )
        )

    total = len(cases)
    return {
        "status": "completed",
        "estimate": estimate,
        "total_cases": total,
        "passed_cases": passed_count,
        "pass_rate": round(passed_count / total, 4) if total else 0.0,
        "actual_cost_eur": round(total_cost, 6),
        "actual_total_latency_ms": total_latency_ms,
        "results": [
            {
                "case_id": r.case_id,
                "passed": r.passed,
                "decision_id": r.decision_id,
                "selected_model": r.selected_model,
                "cost_eur": r.cost_eur,
                "latency_ms": r.latency_ms,
                "escalations": r.escalations,
                "notes": r.notes,
            }
            for r in results
        ],
    }


def _prompt_confirmation(estimate: dict[str, Any]) -> bool:
    print("\n=== Presupuesto estimado del lote (antes de ejecutar) ===")
    print(estimate.get("summary_es", ""))
    if estimate.get("contains_unverified_assumptions"):
        print("AVISO: El registro contiene precios o velocidades marcados como `unverified`.")
    for m in estimate.get("by_model") or []:
        c = m["estimated_cost_eur"]
        lat = m["estimated_latency_s"]
        print(
            f"  - {m['model_id']:22s} | recomendadas={m['recommended_count']:3d} | "
            f"coste≈{c['min']:.4f}–{c['max']:.4f} EUR | tiempo≈{lat['min']:.1f}–{lat['max']:.1f} s"
        )
    answer = input("\n¿Confirmas ejecutar este lote? [s/N]: ").strip().lower()
    return answer in {"s", "si", "sí", "y", "yes"}


def _resolve_api_key(explicit: str | None) -> str:
    key = (
        explicit
        or os.environ.get("SMART_ROUTER_API_KEY")
        or os.environ.get("SMART_ROUTER_DEFAULT_API_KEY")
        or ""
    ).strip()
    if not key:
        raise SystemExit(
            "Error: indica --api-key o define SMART_ROUTER_API_KEY en el entorno/.env."
        )
    return key


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint (`smart-router-eval`)."""
    parser = argparse.ArgumentParser(
        prog="smart-router-eval",
        description="Evaluación de golden sets, calibración y entrenamiento para Smart Router LLM.",
    )
    parser.add_argument(
        "--url",
        default=os.environ.get("SMART_ROUTER_URL", "http://127.0.0.1:8088"),
        help="URL base de Smart Router LLM (por defecto http://127.0.0.1:8088).",
    )
    parser.add_argument("--api-key", default=None, help="API key de Smart Router LLM.")

    sub = parser.add_subparsers(dest="command", required=True)

    p_est = sub.add_parser("estimate", help="Estimar coste y tiempo de un golden set sin ejecutar.")
    p_est.add_argument("golden_file", help="Ruta al fichero JSONL de casos.")
    p_est.add_argument("--model", default=None, help="Forzar modelo o alias para todo el lote.")

    p_run = sub.add_parser(
        "run", help="Estimar presupuesto, pedir confirmación y ejecutar un golden set."
    )
    p_run.add_argument("golden_file", help="Ruta al fichero JSONL de casos.")
    p_run.add_argument("--model", default=None, help="Forzar modelo o alias para todo el lote.")
    p_run.add_argument(
        "--yes", action="store_true", help="Omitir confirmación interactiva (solo automatización)."
    )
    p_run.add_argument("--no-feedback", action="store_true", help="No guardar etiquetas feedback.")

    p_cal = sub.add_parser("calibrate", help="Calibrar velocidades y calidades desde SQLite.")
    p_cal.add_argument("--min-samples", type=int, default=1)
    p_cal.add_argument("--no-apply", action="store_true")

    p_train = sub.add_parser("train", help="Entrenar el clasificador ligero LearnedScorer.")
    p_train.add_argument("--min-samples", type=int, default=3)

    p_exp = sub.add_parser("export", help="Exportar dataset JSONL desde telemetría SQLite.")
    p_exp.add_argument("--output", "-o", default="training_export.jsonl")
    p_exp.add_argument("--limit", type=int, default=5000)

    args = parser.parse_args(argv)
    api_key = _resolve_api_key(args.api_key)

    with httpx.Client() as client:
        if args.command == "estimate":
            cases = load_golden_set(args.golden_file)
            est = estimate_golden_batch(client, args.url, api_key, cases, model_override=args.model)
            print(json.dumps(est, indent=2, ensure_ascii=False))
            return 0

        if args.command == "run":
            cases = load_golden_set(args.golden_file)
            report = run_golden_evaluation(
                client,
                args.url,
                api_key,
                cases,
                model_override=args.model,
                auto_confirm=args.yes,
                record_feedback=not args.no_feedback,
            )
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0 if report["status"] in {"completed", "cancelled_by_user"} else 1

        headers = {"Authorization": f"Bearer {api_key}"}
        if args.command == "calibrate":
            r = client.post(
                f"{args.url.rstrip('/')}/v1/router/calibrate",
                headers=headers,
                json={"min_samples": args.min_samples, "apply_live": not args.no_apply},
                timeout=60.0,
            )
            r.raise_for_status()
            print(json.dumps(r.json(), indent=2, ensure_ascii=False))
            return 0

        if args.command == "train":
            r = client.post(
                f"{args.url.rstrip('/')}/v1/router/train",
                headers=headers,
                json={"min_samples_per_model": args.min_samples, "save_artifact": True},
                timeout=60.0,
            )
            r.raise_for_status()
            print(json.dumps(r.json(), indent=2, ensure_ascii=False))
            return 0

        if args.command == "export":
            r = client.get(
                f"{args.url.rstrip('/')}/v1/router/export",
                headers=headers,
                params={"format": "jsonl", "limit": args.limit},
                timeout=60.0,
            )
            r.raise_for_status()
            Path(args.output).write_text(r.text, encoding="utf-8")
            print(f"Dataset exportado a {args.output} ({len(r.text.splitlines())} filas).")
            return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
