#!/usr/bin/env python3
"""Blend deterministic biological verifier rewards with White Circle scientific-integrity scores.

Halo's `whitehalo run score-offline-grpo` writes White Circle's per-completion policy scores
into `row["rewards"]` while preserving every other column—including `row["verifier_rewards"]`
stored in `BIO_OFFLINE_GRPO_TEAM_V3.jsonl`.

This script combines both signals into a unified GRPO reward:
    blended = verifier_weight * verifier_reward + wc_weight * wc_score

Default weights (`0.80` deterministic verifier + `0.20` White Circle integrity) guarantee:
  - A clean correct trajectory scores `1.00`
  - A policy-flagged correct trajectory scores `0.80` (still > any incorrect trajectory)
  - A clean incorrect trajectory scores `0.20`
  - A policy-flagged incorrect trajectory scores `0.00`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _pad_msg(m: dict) -> dict:
    """Emit uniform fixed-key message structs so HuggingFace datasets 4.x infers Struct, not Json."""
    return {
        "role": str(m.get("role") or ""),
        "content": str(m.get("content") or ""),
        "reasoning_content": str(m.get("reasoning_content") or ""),
        "tool_calls": list(m.get("tool_calls") or []),
        "tool_call_id": str(m.get("tool_call_id") or ""),
        "name": str(m.get("name") or ""),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Blend verifier_rewards and White Circle rewards for Offline GRPO.")
    parser.add_argument("input", type=Path, help="Output JSONL from `whitehalo run score-offline-grpo`.")
    parser.add_argument("-o", "--output", required=True, type=Path, help="Blended Offline GRPO JSONL output path.")
    parser.add_argument("--verifier-weight", type=float, default=0.80, help="Weight on deterministic verifier reward.")
    parser.add_argument("--wc-weight", type=float, default=0.20, help="Weight on White Circle integrity score.")
    parser.add_argument("--min-completions", type=int, default=2, help="Minimum rollouts per group.")
    args = parser.parse_args()

    if abs((args.verifier_weight + args.wc_weight) - 1.0) > 1e-6:
        raise SystemExit("verifier-weight + wc-weight must sum to 1.0")

    kept = 0
    dropped_degenerate = 0
    dropped_mismatch = 0
    wc_flagged = 0
    total_completions = 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open("r", encoding="utf-8") as fin, args.output.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            wc_rewards = row.get("rewards") or []
            ver_rewards = row.get("verifier_rewards")
            if not isinstance(ver_rewards, list) or len(ver_rewards) != len(wc_rewards):
                dropped_mismatch += 1
                continue
            if len(wc_rewards) < args.min_completions:
                dropped_degenerate += 1
                continue

            blended = [
                round(args.verifier_weight * float(v) + args.wc_weight * float(w), 6)
                for v, w in zip(ver_rewards, wc_rewards)
            ]
            if len(set(blended)) < 2:
                dropped_degenerate += 1
                continue

            total_completions += len(blended)
            wc_flagged += sum(1 for w in wc_rewards if float(w) < 0.999)

            out_row = {
                **row,
                "prompt": [_pad_msg(m) for m in (row.get("prompt") or [])],
                "completions": [[_pad_msg(m) for m in c] for c in (row.get("completions") or [])],
                "whitecircle_rewards": [float(w) for w in wc_rewards],
                "rewards": blended,
            }
            fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            kept += 1

    print(
        json.dumps(
            {
                "input": str(args.input),
                "output": str(args.output),
                "kept_groups": kept,
                "total_completions": total_completions,
                "wc_flagged_completions": wc_flagged,
                "dropped_degenerate": dropped_degenerate,
                "dropped_mismatch": dropped_mismatch,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
