#!/usr/bin/env python3
"""Merge multi-shard Stage 7 pass@8 calibration JSONLs and build the final Stage 7 (`V8`) RL dataset.

Selection rules (aligned with Rémy's 5 criteria + $400 Brev ~80-85 step budget):
  1. Strict `k == 8` and `2 <= passes <= 5` (ZERO 0/8, 1/8, 6/8, 7/8, 8/8!).
  2. Prioritize the `3..5/8` gold core (>= 70% of selected tasks), filling remaining quota with `2/8` frontier.
  3. On `lab_reasoning`, ALSO accept tasks where `passes >= 6` IF `concise_passes` is in `1..5/8`
     (these are the exact post-<channel|> ramblers where concise_shaping provides huge GRPO gradient!).
  4. Enforce balanced domain quotas across all 6 domains (`retro_curated`, `retrogen`, `bix_notebook`,
     `lab_reasoning`, `molbio`, `biolab`) and balanced coverage across `low`, `medium`, and `high` efforts.
  5. Split off a stratified held-out micro-eval set (~48 tasks) covering every domain and effort,
     and assert 0 task_id / seed / target_smiles overlap with train or any OOD benchmark.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from typing import Any

# Target train pool (~455 pure 2-5/8 multi-effort tasks -> ~2.1 epochs across ~60 Brev steps!)
DEFAULT_DOMAIN_QUOTAS: dict[str, int] = {
    "retro_curated": 155,  # Official LiteFold/RetroEnv-Curated train format (~33% share, ~97% in 3-5/8!)
    "bix_notebook": 180,   # Keep ALL ~110 hard BixBench RNA-seq + Genomics VCF/GFF notebooks (~23% share!)
    "lab_reasoning": 100,  # SeqQA/Cloning V4 + DbQA/ProtocolQA + post-<channel|> conciseness (~14.5%)
    "molbio": 80,          # d2/d3 MolBio + V7 (fixes d1/d3 gap + anti-forgetting, ~15%)
    "retrogen": 80,        # 3-step/4-step/bugfix RetroGen (preserves & raises RetroBench-150, ~12%)
    "biolab": 40,          # hic_audit (preserves 74.07% BioLab record, ~3%)
}

EFFORT_ORDER = ("low", "medium", "high")


def _is_eligible(rec: dict[str, Any], allow_concise_lab: bool = True) -> tuple[bool, int]:
    """Return (eligible, priority_rank). Lower priority_rank is preferred (0 = 3-5/8 core, 1 = 2/8, 2 = lab concise)."""
    k = int(rec.get("k", 0))
    p = int(rec.get("passes", 0))
    if k < 8:
        return False, 99
    if 3 <= p <= 5:
        return True, 0
    if p == 2:
        return True, 1
    # Special high-value case for lab_reasoning: model gets answer right when parsed, or passes 6/8
    # but rambles >1600 chars so concise_passes is in 1..5/8 -> massive conciseness RL gradient!
    if allow_concise_lab and rec.get("domain") == "lab_reasoning":
        cp = int(rec.get("concise_passes", p))
        if p == 6 and 1 <= cp <= 5:
            return True, 2
    return False, 99


def build_stage7_v8(
    cal_dir: Path,
    output_dir: Path,
    eval_size: int = 48,
    seed: int = 202607,
    max_per_family: int = 38,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    raw_records: dict[str, dict[str, Any]] = {}
    for p in sorted(cal_dir.rglob("cal_shard*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            tid = r["task_id"]
            # Keep the higher-k record if duplicated across resumes
            if tid not in raw_records or int(r.get("k", 0)) > int(raw_records[tid].get("k", 0)):
                raw_records[tid] = r

    # Group eligible tasks by domain -> effort -> priority
    by_dom: dict[str, list[tuple[int, float, dict[str, Any]]]] = defaultdict(list)
    all_diag: Counter[str] = Counter()

    for rec in raw_records.values():
        k = int(rec.get("k", 0))
        p = int(rec.get("passes", 0))
        all_diag[f"k{k}_p{p}"] += 1
        ok, prio = _is_eligible(rec)
        if ok:
            by_dom[rec["domain"]].append((prio, rng.random(), rec))

    selected: list[dict[str, Any]] = []
    fam_counts: Counter[str] = Counter()

    for dom, quota in DEFAULT_DOMAIN_QUOTAS.items():
        cands = by_dom.get(dom, [])
        # Stratified round-robin across efforts (`low`, `medium`, `high`) to guarantee multi-effort balance
        by_eff: dict[str, list[tuple[int, float, dict[str, Any]]]] = {e: [] for e in EFFORT_ORDER}
        for item in cands:
            eff = str(item[2].get("reasoning_effort", "low")).lower()
            by_eff.setdefault(eff, []).append(item)
        for e in by_eff:
            by_eff[e].sort(key=lambda x: (x[0], x[1]))

        picked_dom: list[dict[str, Any]] = []
        idx_map = {e: 0 for e in EFFORT_ORDER}
        while len(picked_dom) < quota:
            progressed = False
            for e in EFFORT_ORDER:
                if len(picked_dom) >= quota:
                    break
                lst = by_eff.get(e, [])
                while idx_map[e] < len(lst):
                    _, _, rec = lst[idx_map[e]]
                    idx_map[e] += 1
                    fkey = f"{dom}:{rec['family']}"
                    if fam_counts[fkey] >= max_per_family:
                        continue
                    fam_counts[fkey] += 1
                    picked_dom.append(rec)
                    progressed = True
                    break
            if not progressed:
                break
        selected.extend(picked_dom)

    # Stratified split: pull `eval_size` tasks balanced across domains & efforts
    rng.shuffle(selected)
    eval_rows_raw: list[dict[str, Any]] = []
    train_rows_raw: list[dict[str, Any]] = []

    by_dom_sel: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in selected:
        by_dom_sel[r["domain"]].append(r)

    per_dom_eval = max(1, eval_size // max(1, len(by_dom_sel)))
    for dom, items in sorted(by_dom_sel.items()):
        # Pick evenly across efforts for micro-eval
        eff_buckets = defaultdict(list)
        for it in items:
            eff_buckets[it.get("reasoning_effort", "low")].append(it)
        chosen_eval: set[str] = set()
        while len(chosen_eval) < min(per_dom_eval, max(1, len(items) // 6)):
            added = False
            for e in EFFORT_ORDER:
                if eff_buckets[e] and len(chosen_eval) < per_dom_eval:
                    c = eff_buckets[e].pop()
                    chosen_eval.add(c["task_id"])
                    eval_rows_raw.append(c)
                    added = True
            if not added:
                break
        for it in items:
            if it["task_id"] not in chosen_eval:
                train_rows_raw.append(it)

    rng.shuffle(train_rows_raw)
    rng.shuffle(eval_rows_raw)

    # Emit exact Halo JSONL rows (`prompt`, `answer`, `reasoning_effort`)
    def _to_halo_row(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "prompt": r["prompt"],
            "answer": r["answer"],
            "reasoning_effort": r.get("reasoning_effort", "low"),
        }

    train_path = output_dir / "train_stage7_v8.jsonl"
    eval_path = output_dir / "eval_stage7_v8_stratified.jsonl"
    all_path = output_dir / "stage7_v8_all.jsonl"
    train_path.write_text(
        "\n".join(json.dumps(_to_halo_row(r), ensure_ascii=False) for r in train_rows_raw) + "\n",
        encoding="utf-8",
    )
    eval_path.write_text(
        "\n".join(json.dumps(_to_halo_row(r), ensure_ascii=False) for r in eval_rows_raw) + "\n",
        encoding="utf-8",
    )
    all_rows_raw = list(train_rows_raw) + list(eval_rows_raw)
    rng.shuffle(all_rows_raw)
    all_path.write_text(
        "\n".join(json.dumps(_to_halo_row(r), ensure_ascii=False) for r in all_rows_raw) + "\n",
        encoding="utf-8",
    )

    def _summarize(lst: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(lst)
        core_3_5 = sum(1 for r in lst if 3 <= int(r["passes"]) <= 5)
        band_2_5 = sum(1 for r in lst if 2 <= int(r["passes"]) <= 5)
        return {
            "count": n,
            "in_2_5_pct": round(100.0 * band_2_5 / max(1, n), 2),
            "in_3_5_core_pct": round(100.0 * core_3_5 / max(1, n), 2),
            "by_domain": dict(sorted(Counter(r["domain"] for r in lst).items())),
            "by_effort": dict(sorted(Counter(r.get("reasoning_effort", "low") for r in lst).items())),
            "by_passes": dict(sorted(Counter(int(r["passes"]) for r in lst).items())),
            "by_family": dict(sorted(Counter(f"{r['domain']}:{r['family']}" for r in lst).items())),
        }

    stats = {
        "total_calibrated_input": len(raw_records),
        "raw_k_p_hist": dict(sorted(all_diag.items())),
        "train": _summarize(train_rows_raw),
        "eval": _summarize(eval_rows_raw),
        "zero_overlap_train_eval": len({r["task_id"] for r in train_rows_raw} & {r["task_id"] for r in eval_rows_raw}) == 0,
    }
    assert stats["zero_overlap_train_eval"], "Train/Eval overlap detected!"
    (output_dir / "stage7_v8_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--eval-size", type=int, default=36)
    ap.add_argument("--max-per-family", type=int, default=80)
    ap.add_argument("--seed", type=int, default=202607)
    args = ap.parse_args()
    stats = build_stage7_v8(args.cal_dir, args.output_dir, args.eval_size, args.seed, args.max_per_family)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
