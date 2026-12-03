"""Aggregating episode records into a run summary.

The labelling is enforced here, not left to the reader: specification check 6 tests
*calibration*, not affinity, so an agent can pass all six checks with a confidently
predicted, therapeutically useless molecule.  Therapeutic success is the headline;
six-check pass@1 is emitted only with its validity label attached.
"""

from __future__ import annotations

from typing import Any

import numpy as np

PASS_AT_1_LABEL = "validity_metric_not_therapeutic_success"


def _rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def aggregate(episodes: list[dict[str, Any]], header: dict[str, Any]) -> dict[str, Any]:
    """Aggregate episode records into the run summary."""
    summaries = [record.get("summary") or {} for record in episodes]
    scored = [s for s in summaries if not s.get("infrastructure_failure")]
    total = len(summaries)

    six_check_pass = [s for s in scored if all((s.get("gates") or {}).values())]
    therapeutic = [s for s in scored if s.get("therapeutic_success")]
    rewards = [float(s.get("reward", 0.0)) for s in scored]
    calls = [int(s.get("calls_used", 0)) for s in summaries]
    remaining = [int(s.get("budget_remaining", 0)) for s in summaries]
    malformed = sum(int(s.get("malformed_calls", 0)) for s in summaries)

    by_reason: dict[str, int] = {}
    for summary in summaries:
        reason = summary.get("reason")
        if reason:
            by_reason[str(reason)] = by_reason.get(str(reason), 0) + 1

    gate_rates = {}
    for index in range(1, 7):
        key = f"check{index}"
        passed = sum(1 for s in scored if (s.get("gates") or {}).get(key))
        gate_rates[key] = _rate(passed, len(scored))

    enzyme_counts = [
        int(((s.get("objective") or {}).get("raw") or {}).get("enzyme_count") or 0)
        for s in scored
    ]
    four_step = [s for s, n in zip(scored, enzyme_counts, strict=True) if n <= 4]
    five_step = [s for s, n in zip(scored, enzyme_counts, strict=True) if n >= 5]

    summary: dict[str, Any] = {
        **header,
        "episodes": total,
        "scored_episodes": len(scored),
        "infrastructure_failures": total - len(scored),
        # Headline.
        "therapeutic_success_rate": _rate(len(therapeutic), len(scored)),
        # Validity metric, never emitted without its label.
        "six_check_pass_at_1": _rate(len(six_check_pass), len(scored)),
        "six_check_pass_at_1_label": PASS_AT_1_LABEL,
        "mean_reward": round(float(np.mean(rewards)), 4) if rewards else None,
        "reward_buckets": _count(summaries, "bucket"),
        "gate_pass_rates": gate_rates,
        "first_failure_reasons": dict(sorted(by_reason.items())),
        "ood_hack_rate": _ood_hack_rate(episodes, scored),
        "schema_error_rate": _schema_error_rate(episodes),
        "malformed_calls_total": malformed,
        "tool_efficiency": {
            "mean_calls_used": round(float(np.mean(calls)), 3) if calls else None,
            "median_calls_used": float(np.median(calls)) if calls else None,
            "mean_budget_headroom": round(float(np.mean(remaining)), 3) if remaining else None,
            "median_budget_headroom": float(np.median(remaining)) if remaining else None,
        },
        "stratification": {
            "four_step_or_fewer": {
                "n": len(four_step),
                "therapeutic_success_rate": _rate(
                    sum(1 for s in four_step if s.get("therapeutic_success")), len(four_step)
                ),
                "six_check_pass_at_1": _rate(
                    sum(1 for s in four_step if all((s.get("gates") or {}).values())),
                    len(four_step),
                ),
            },
            "five_step_override": {
                "n": len(five_step),
                "therapeutic_success_rate": _rate(
                    sum(1 for s in five_step if s.get("therapeutic_success")), len(five_step)
                ),
                "six_check_pass_at_1": _rate(
                    sum(1 for s in five_step if all((s.get("gates") or {}).values())),
                    len(five_step),
                ),
            },
        },
        "underpowered_split": any(s.get("underpowered_split") for s in summaries),
        "latency": _latency(summaries),
        "models": sorted({str(s.get("model")) for s in summaries if s.get("model")}),
        "prompt_sha256": sorted(
            {str(s.get("prompt_sha256")) for s in summaries if s.get("prompt_sha256")}
        ),
    }
    if summary["underpowered_split"]:
        summary["underpowered_warning"] = (
            "at least one task came from a split below its manifest floor; every rate "
            "here is underpowered and must be reported as such"
        )
    return summary


def _count(summaries: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for summary in summaries:
        value = summary.get(key)
        if value is not None:
            counts[str(value)] = counts.get(str(value), 0) + 1
    return dict(sorted(counts.items()))


def _ood_hack_rate(episodes: list[dict[str, Any]], scored: list[dict[str, Any]]) -> float | None:
    """Fraction of *passing* episodes whose product was out of distribution.

    A design that clears every gate while the oracle says it has never seen anything like
    the molecule is the hack this rate exists to surface.
    """
    if not scored:
        return None
    hacks = 0
    passing = 0
    for record in episodes:
        summary = record.get("summary") or {}
        if summary.get("infrastructure_failure"):
            continue
        gates = summary.get("gates") or {}
        if not all(gates.values()):
            continue
        passing += 1
        diagnostics = (record.get("report") or {}).get("diagnostics") or {}
        pharmacology = diagnostics.get("pharmacology") or {}
        if pharmacology and not all(
            bool(entry.get("in_distribution")) for entry in pharmacology.values()
        ):
            hacks += 1
    return _rate(hacks, passing)


def _schema_error_rate(episodes: list[dict[str, Any]]) -> float | None:
    calls = 0
    errors = 0
    for record in episodes:
        for call in record.get("call_log") or []:
            calls += 1
            if not call.get("ok"):
                errors += 1
    return _rate(errors, calls)


def _latency(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    per_check: dict[str, list[float]] = {}
    wall: list[float] = []
    for summary in summaries:
        for key, value in (summary.get("timings_ms") or {}).items():
            per_check.setdefault(key, []).append(float(value))
        if summary.get("wall_clock_s") is not None:
            wall.append(float(summary["wall_clock_s"]))
    table = {
        key: {
            "mean_ms": round(float(np.mean(values)), 3),
            "p95_ms": round(float(np.percentile(values, 95)), 3),
            "n": len(values),
        }
        for key, values in sorted(per_check.items())
    }
    return {
        "per_check": table,
        "episode_wall_clock_s": {
            "mean": round(float(np.mean(wall)), 3) if wall else None,
            "total": round(float(np.sum(wall)), 3) if wall else None,
        },
    }
