#!/usr/bin/env python3
"""Build a Halo 1.3.0 Offline GRPO JSONL dataset from calibrated pass@8 trajectories.

Input: one or more trajectory JSONLs (`*_trajectories.jsonl` or `MASTER_ALL_TRAJECTORIES.jsonl`),
each row holding `task_id`, `env_suite`, `family`, `messages` (or `prompt`), `reward`, and `tools`.

Output: JSONL rows matching Halo's `scripts/training/grpo/offline.py` contract:
    {"prompt": [...], "completions": [[...], ...], "rewards": [...], "tools": [...], ...}

Enforces:
- Strict exclusion of reserved held-out evaluation ranges (bio_posttrain/AGENTS.md):
    BioLab / MolBio seed >= 90000, ChemOpt lead_idx >= 150, RetroGen task_idx >= 180.
- Drops degenerate groups (fewer than `min_completions` or zero reward variance).
- Strips empty/malformed rollouts so every completion begins with an assistant turn.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Any

HELD_OUT_BIOLAB_MOLBIO_SEED = 90000
HELD_OUT_CHEMOPT_LEAD = 150
HELD_OUT_RETROGEN_TASK = 180

_SEED_RE = re.compile(r"(?:_s|seed[_=])(\d+)")
_TASK_RE = re.compile(r"_(\d{3,5})_d\d")


def is_held_out_eval_row(row: dict[str, Any]) -> bool:
    """Return True if a row falls inside any reserved held-out evaluation range."""
    suite = str(row.get("env_suite") or "").lower()
    task_id = str(row.get("task_id") or "")
    if "eval_only" in task_id.lower():
        return True

    seed = row.get("seed")
    if isinstance(seed, int) and seed >= HELD_OUT_BIOLAB_MOLBIO_SEED:
        return True
    m_seed = _SEED_RE.search(task_id)
    if m_seed and int(m_seed.group(1)) >= HELD_OUT_BIOLAB_MOLBIO_SEED:
        return True

    lead_idx = row.get("lead_idx")
    if isinstance(lead_idx, int) and lead_idx >= HELD_OUT_CHEMOPT_LEAD:
        return True
    if "chemopt" in suite or "metabo" in suite:
        m_lead = re.search(r"(?:lead[_-]?|_l)(\d+)", task_id.lower())
        if m_lead and int(m_lead.group(1)) >= HELD_OUT_CHEMOPT_LEAD:
            return True

    task_idx = row.get("task_idx")
    if isinstance(task_idx, int) and task_idx >= HELD_OUT_RETROGEN_TASK:
        return True
    if "retro" in suite:
        m_task = _TASK_RE.search(task_id)
        if m_task and int(m_task.group(1)) >= HELD_OUT_RETROGEN_TASK:
            return True

    return False


def split_prompt_and_completion(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Split a full multi-turn conversation into leading `[system?, user]` prompt and continuation turns."""
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    first_assistant = None
    for idx, msg in enumerate(messages):
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            first_assistant = idx
            break
    if first_assistant is None or first_assistant == 0:
        return None
    prompt = messages[:first_assistant]
    completion = messages[first_assistant:]
    if not any(m.get("role") == "user" for m in prompt):
        return None
    if not completion:
        return None
    return prompt, completion


def build_offline_grpo_rows(
    input_paths: list[Path],
    min_completions: int = 2,
    max_completions: int = 8,
    require_mixed_rewards: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Group trajectory rows by task_id into Halo Offline GRPO groups."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    stats: dict[str, int] = defaultdict(int)

    for path in input_paths:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                stats["raw_rows"] += 1
                row = json.loads(line)
                if is_held_out_eval_row(row):
                    stats["excluded_held_out"] += 1
                    continue
                if row.get("error"):
                    stats["skipped_error"] += 1
                    continue
                messages = row.get("messages") or row.get("prompt")
                split = split_prompt_and_completion(messages)
                if split is None:
                    stats["skipped_malformed"] += 1
                    continue
                reward = row.get("reward")
                if reward is None:
                    reward = float(row.get("grade", 0.0))
                prompt_msgs, completion_msgs = split
                task_key = f"{row.get('env_suite', 'unknown')}::{row.get('task_id', '')}"
                groups[task_key].append(
                    {
                        "task_id": row.get("task_id", ""),
                        "env_suite": row.get("env_suite", "unknown"),
                        "family": row.get("family", "unknown"),
                        "difficulty": row.get("difficulty"),
                        "prompt": prompt_msgs,
                        "completion": completion_msgs,
                        "reward": float(reward),
                        "tools": row.get("tools") or [],
                    }
                )

    out_rows: list[dict[str, Any]] = []
    for task_key in sorted(groups):
        items = groups[task_key][:max_completions]
        if len(items) < min_completions:
            stats["dropped_too_few"] += 1
            continue
        rewards = [item["reward"] for item in items]
        if require_mixed_rewards and len(set(rewards)) < 2:
            stats["dropped_degenerate"] += 1
            continue
        prompt_ref = items[0]["prompt"]
        tools_ref = items[0]["tools"]
        completions = [item["completion"] for item in items]
        out_rows.append(
            {
                "task_id": items[0]["task_id"],
                "env_suite": items[0]["env_suite"],
                "family": items[0]["family"],
                "difficulty": items[0]["difficulty"],
                "prompt": prompt_ref,
                "completions": completions,
                "rewards": rewards,
                "tools": tools_ref,
            }
        )
        stats["kept_groups"] += 1
        stats["kept_completions"] += len(completions)

    return out_rows, dict(stats)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Halo 1.3.0 Offline GRPO JSONL from trajectory JSONLs.")
    parser.add_argument("inputs", nargs="+", type=Path, help="Input trajectory JSONL file(s).")
    parser.add_argument("-o", "--output", required=True, type=Path, help="Output Offline GRPO JSONL path.")
    parser.add_argument("--min-completions", type=int, default=2, help="Minimum rollouts per group (default: 2).")
    parser.add_argument("--max-completions", type=int, default=8, help="Maximum rollouts per group (default: 8).")
    parser.add_argument(
        "--keep-degenerate",
        action="store_true",
        help="Keep groups where all completions received the exact same reward.",
    )
    args = parser.parse_args()

    rows, stats = build_offline_grpo_rows(
        args.inputs,
        min_completions=args.min_completions,
        max_completions=args.max_completions,
        require_mixed_rewards=not args.keep_degenerate,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} Offline GRPO groups to {args.output}")
    print(json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
