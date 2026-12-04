"""Release gate: fail when a benchmark run is worse than the committed baseline.

The baseline JSON pins, per configuration, the metrics that matter and their values from a
reviewed run. A metric regresses when it moves in the bad direction by more than the tolerance.
Improvements never fail the gate; refresh the baseline with ``--update`` to lock them in.

Run: ``python -m raglens.eval.regression --results ci-eval/banking/eval_results.json``
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

# Metrics where a higher value is worse; everything else is higher-is-better.
LOWER_IS_BETTER = frozenset({"answer.false_refusal_rate"})
DEFAULT_METRICS = (
    "retrieval.hit@5",
    "retrieval.mrr",
    "retrieval.ndcg@5",
    "answer.citation_precision",
    "answer.refusal_accuracy",
    "answer.false_refusal_rate",
)


class Baseline(BaseModel):
    """Pinned metric values per configuration, with an absolute tolerance."""

    tolerance: float = Field(0.02, ge=0.0)
    configs: dict[str, dict[str, float]]


class Check(BaseModel):
    """Comparison of one metric for one configuration."""

    config: str
    metric: str
    baseline: float
    current: float | None
    delta: float | None
    regressed: bool


def metric_value(report: dict[str, Any], dotted: str) -> float | None:
    """Read ``section.metric`` (e.g. ``retrieval.mrr``) from one report, or None if absent."""
    section, _, name = dotted.partition(".")
    value = report.get(section, {}).get(name)
    return float(value) if isinstance(value, int | float) else None


def compare(results: dict[str, Any], baseline: Baseline) -> list[Check]:
    """Check every pinned metric; a missing config or metric counts as a regression."""
    reports = {r["config"]: r for r in results.get("reports", [])}
    checks: list[Check] = []
    for config, pinned in baseline.configs.items():
        report = reports.get(config, {})
        for metric, expected in pinned.items():
            current = metric_value(report, metric)
            delta = None if current is None else current - expected
            if delta is None:
                worse = True
            elif metric in LOWER_IS_BETTER:
                worse = delta > baseline.tolerance
            else:
                worse = -delta > baseline.tolerance
            checks.append(
                Check(
                    config=config,
                    metric=metric,
                    baseline=expected,
                    current=current,
                    delta=delta,
                    regressed=worse,
                )
            )
    return checks


def build_baseline(
    results: dict[str, Any], configs: list[str], metrics: tuple[str, ...], tolerance: float
) -> Baseline:
    """Pin ``metrics`` of ``configs`` from a results file."""
    reports = {r["config"]: r for r in results.get("reports", [])}
    missing = [c for c in configs if c not in reports]
    if missing:
        raise ValueError(f"Configs not in results: {missing}; available: {sorted(reports)}")
    pinned: dict[str, dict[str, float]] = {}
    for config in configs:
        values = {m: metric_value(reports[config], m) for m in metrics}
        pinned[config] = {m: round(v, 4) for m, v in values.items() if v is not None}
    return Baseline(tolerance=tolerance, configs=pinned)


def render(checks: list[Check], tolerance: float) -> str:
    """Markdown table of the comparison (also written to the GitHub job summary)."""
    failed = [c for c in checks if c.regressed]
    lines = [
        f"### Evaluation gate: {'FAIL' if failed else 'PASS'} "
        f"({len(failed)} of {len(checks)} metrics regressed, tolerance {tolerance:.3f})",
        "",
        "| Config | Metric | Baseline | Current | Delta | |",
        "|---|---|---|---|---|---|",
    ]
    for c in checks:
        current = "missing" if c.current is None else f"{c.current:.4f}"
        delta = "" if c.delta is None else f"{c.delta:+.4f}"
        lines.append(
            f"| {c.config} | {c.metric} | {c.baseline:.4f} | {current} | {delta} | "
            f"{'❌ regressed' if c.regressed else '✅'} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns 1 on any regression."""
    parser = argparse.ArgumentParser(description="Compare a benchmark run with the baseline.")
    parser.add_argument("--results", required=True, help="eval_results.json from the benchmark")
    parser.add_argument("--baseline", default="data/eval/baseline_banking.json")
    parser.add_argument("--update", action="store_true", help="write a new baseline and exit")
    parser.add_argument("--configs", default="bm25@512,hybrid@512")
    parser.add_argument("--tolerance", type=float, default=0.02)
    args = parser.parse_args(argv)

    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    baseline_path = Path(args.baseline)
    if args.update:
        baseline = build_baseline(results, args.configs.split(","), DEFAULT_METRICS, args.tolerance)
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(baseline.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(f"Wrote baseline for {', '.join(baseline.configs)} to {baseline_path}")
        return 0

    baseline = Baseline.model_validate_json(baseline_path.read_text(encoding="utf-8"))
    checks = compare(results, baseline)
    summary = render(checks, baseline.tolerance)
    print(summary)
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as handle:
            handle.write(summary)
    return 1 if any(c.regressed for c in checks) else 0


if __name__ == "__main__":
    sys.exit(main())
