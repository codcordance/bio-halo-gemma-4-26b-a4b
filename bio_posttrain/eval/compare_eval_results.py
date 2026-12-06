#!/usr/bin/env python3
"""Compare baseline vs post-trained 3-seed held-out eval summaries and emit submission.yaml block."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


def format_comparison(base: dict[str, Any], cand: dict[str, Any]) -> str:
    """Format a Markdown table and a `competition/submission.yaml` `result:` block."""
    lines: list[str] = []
    delta = round(cand["overall_mean_pct"] - base["overall_mean_pct"], 4)
    lines.append("## Held-Out 3-Seed Evaluation Comparison")
    lines.append("")
    lines.append(f"- Baseline: `{base['model']}` — **{base['overall_mean_pct']:.2f}% ± {base['overall_std_pct']:.2f}%**")
    lines.append(f"- Candidate: `{cand['model']}` — **{cand['overall_mean_pct']:.2f}% ± {cand['overall_std_pct']:.2f}%** (`{delta:+.2f} pp`)")
    lines.append("")
    lines.append("| Scope | Baseline (%) | Candidate (%) | Delta (pp) |")
    lines.append("| --- | ---: | ---: | ---: |")
    lines.append(
        f"| **Overall** | {base['overall_mean_pct']:.2f} | {cand['overall_mean_pct']:.2f} | {delta:+.2f} |"
    )

    points: list[dict[str, Any]] = []
    all_suites = sorted(set(base.get("by_suite", {})) | set(cand.get("by_suite", {})))
    for suite in all_suites:
        b_val = base.get("by_suite", {}).get(suite, {}).get("mean_pct")
        c_val = cand.get("by_suite", {}).get(suite, {}).get("mean_pct")
        if b_val is not None and c_val is not None:
            d_val = round(c_val - b_val, 4)
            lines.append(f"| Suite: `{suite}` | {b_val:.2f} | {c_val:.2f} | {d_val:+.2f} |")
            points.append({"label": f"suite:{suite}", "baseline": b_val, "value": c_val})

    all_fams = sorted(set(base.get("by_family", {})) | set(cand.get("by_family", {})))
    for fam in all_fams:
        b_val = base.get("by_family", {}).get(fam, {}).get("mean_pct")
        c_val = cand.get("by_family", {}).get(fam, {}).get("mean_pct")
        if b_val is not None and c_val is not None:
            d_val = round(c_val - b_val, 4)
            lines.append(f"| Family: `{fam}` | {b_val:.2f} | {c_val:.2f} | {d_val:+.2f} |")
            points.append({"label": fam, "baseline": b_val, "value": c_val})

    lines.append("")
    lines.append("## `competition/submission.yaml` `result:` block")
    lines.append("```yaml")
    lines.append("result:")
    lines.append(f'  metric: "{cand.get("metric", "held-out task pass rate")}"')
    lines.append(f'  unit: "{cand.get("unit", "%")}"')
    lines.append(f"  baseline: {base['overall_mean_pct']}")
    lines.append(f"  value: {cand['overall_mean_pct']}")
    lines.append(f"  repeats: {cand.get('repeats', 3)}")
    seed0 = (cand.get("seeds") or [42])[0]
    lines.append(f"  seed: {seed0}")
    lines.append(f'  conditions: "{cand.get("conditions", "")}"')
    lines.append("  points:")
    for pt in points:
        lines.append(f'    - {{label: "{pt["label"]}", baseline: {pt["baseline"]}, value: {pt["value"]}}}')
    lines.append("```")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare base vs post-trained eval_summary.json files.")
    parser.add_argument("--baseline", required=True, type=Path, help="Path to baseline eval_summary.json.")
    parser.add_argument("--candidate", required=True, type=Path, help="Path to candidate eval_summary.json.")
    args = parser.parse_args()

    if not args.baseline.is_file() or not args.candidate.is_file():
        print("Both --baseline and --candidate JSON files must exist.", file=sys.stderr)
        sys.exit(1)

    base = json.loads(args.baseline.read_text(encoding="utf-8"))
    cand = json.loads(args.candidate.read_text(encoding="utf-8"))
    print(format_comparison(base, cand))


if __name__ == "__main__":
    main()
