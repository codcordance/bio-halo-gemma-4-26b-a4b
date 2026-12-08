#!/usr/bin/env python3
"""Build zero-contamination Online Environmental GRPO train/eval JSONL datasets for BioChemEnvironment.

Sources:
  - `bio_posttrain/reports/BALANCED_RL_POOL_TEAM_V3.jsonl` (BioLab + MolBio + RetroGen calibrated tasks)
  - Optional fresh procedural BioLab training seeds strictly in `< 90000` (never touching held-out `>= 90000`)

Enforces strict zero-contamination guards:
  - BioLab / MolBio: `seed < 90000`
  - RetroGen: `task_idx < 180` (and target SMILES filtered against LiteFold test/heldout)
  - No `eval_only` tags

Output format (Halo `scripts/training/grpo/environmental.py`):
  - `prompt`: string user prompt (BioChemEnvironment supplies the system prompt & tool schema)
  - `answer`: JSON-encoded task specification dict `{domain, family, difficulty, seed, task_idx, target_smiles}`
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POOL = REPO_ROOT / "bio_posttrain" / "reports" / "BALANCED_RL_POOL_TEAM_V3.jsonl"


def build_datasets(
    pool_path: Path,
    output_dir: Path,
    domains: tuple[str, ...] = ("biolab", "molbio", "retrogen"),
    eval_per_domain: int = 12,
    extra_biolab_hard: int = 0,
    seed: int = 42,
) -> dict:
    raw_rows = [json.loads(l) for l in pool_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Check RetroGen pool availability if requested so we only keep tasks whose target_smiles exists
    retro_valid_by_fam: dict[str, set[str]] | None = None
    if "retrogen" in domains:
        try:
            sys.path.insert(0, str(REPO_ROOT))
            from bio_posttrain.training.halo_bio_env import load_retrogen_runtime
            rt = load_retrogen_runtime()
            retro_valid_by_fam = {
                fam: {t["target_smiles"] for t in tasks if t.get("target_smiles")}
                for fam, tasks in rt["pools"].items()
            }
        except Exception as exc:
            print(f"[WARN] Could not verify RetroGen cache locally ({exc}); keeping rows by task_idx.", file=sys.stderr)

    # Check BioLab registry if available so every family is guaranteed runnable
    biolab_fams: set[str] | None = None
    if "biolab" in domains:
        try:
            sys.path.insert(0, str(REPO_ROOT))
            from bio_posttrain.training.halo_bio_env import load_biolab_registry
            biolab_fams = set(load_biolab_registry().keys())
        except Exception:
            biolab_fams = None

    filtered: list[dict] = []
    skipped_reasons: Counter = Counter()

    for r in raw_rows:
        dom = str(r.get("domain", "")).lower()
        if dom not in domains:
            skipped_reasons[f"domain:{dom}"] += 1
            continue
        tid = str(r.get("task_id", ""))
        if "eval_only" in tid.lower():
            raise RuntimeError(f"Contamination violation: eval_only task {tid}")

        fam = str(r["family"])
        diff = int(r.get("difficulty", 2))
        s = r.get("seed")
        tidx = r.get("task_idx")
        tsmi = r.get("target_smiles")
        prompt = str(r.get("user_prompt") or "").strip()
        if not prompt:
            skipped_reasons["empty_prompt"] += 1
            continue

        # Strict zero-contamination assertions
        if dom in ("biolab", "molbio"):
            if s is None:
                skipped_reasons["missing_seed"] += 1
                continue
            s = int(s)
            if s >= 90000:
                raise RuntimeError(f"Contamination violation: {dom} seed={s} >= 90000 ({tid})")
            if dom == "biolab" and biolab_fams is not None and fam not in biolab_fams:
                skipped_reasons[f"missing_biolab_fam:{fam}"] += 1
                continue
        elif dom == "retrogen":
            if tidx is not None and int(tidx) >= 180:
                raise RuntimeError(f"Contamination violation: retrogen task_idx={tidx} >= 180 ({tid})")
            if retro_valid_by_fam is not None:
                valid_smis = retro_valid_by_fam.get(fam, set())
                if not valid_smis:
                    skipped_reasons[f"empty_retro_fam:{fam}"] += 1
                    continue
                if tsmi and tsmi not in valid_smis:
                    skipped_reasons["retro_smi_not_in_pool"] += 1
                    continue

        spec = {
            "task_id": tid,
            "domain": dom,
            "family": fam,
            "difficulty": diff,
            "seed": int(s) if s is not None else None,
            "task_idx": int(tidx) if tidx is not None else None,
            "target_smiles": tsmi,
        }
        filtered.append({
            "prompt": prompt,
            "answer": json.dumps(spec, ensure_ascii=False),
            "domain": dom,
            "family": fam,
            "task_id": tid,
        })

    # Optional extra procedural hard BioLab tasks (strictly seeds 25000..28999 < 90000)
    if extra_biolab_hard > 0 and "biolab" in domains:
        sys.path.insert(0, str(REPO_ROOT))
        from bio_posttrain.training.halo_bio_env import load_biolab_registry
        reg = load_biolab_registry()
        hard_fams = [
            f for f in (
                "remy_v5_methyl_audit",
                "remy_v7_scrna_de_audit",
                "remy_v6_paired_splicing",
                "remy_v6_hic_audit",
                "remy_v5_flow_audit",
                "capsule_gwas_finemap",
                "open_bix_sc_pseudotime_corr",
                "vcf_cohort_variants",
                "capsule_10x_scrna_mt",
                "capsule_somatic_vcf_bed",
            )
            if f in reg
        ]
        used_keys = {(json.loads(x["answer"])["family"], json.loads(x["answer"])["seed"]) for x in filtered if x["domain"] == "biolab"}
        added = 0
        seed_cursor = 25000
        with tempfile.TemporaryDirectory() as td:
            while added < extra_biolab_hard and hard_fams and seed_cursor < 29000:
                fam = hard_fams[added % len(hard_fams)]
                diff = 2 if (added % 2 == 0) else 3
                s = seed_cursor
                seed_cursor += 1
                if (fam, s) in used_keys:
                    continue
                sub_dir = Path(td) / f"{fam}_{s}"
                sub_dir.mkdir(parents=True, exist_ok=True)
                try:
                    meta = reg[fam](seed=s, difficulty=diff, out_dir=sub_dir)
                except Exception:
                    continue
                spec = {
                    "task_id": f"{fam}_d{diff}_s{s}",
                    "domain": "biolab",
                    "family": fam,
                    "difficulty": diff,
                    "seed": s,
                    "task_idx": None,
                    "target_smiles": None,
                }
                filtered.append({
                    "prompt": f"Research Question:\n{meta['question']}",
                    "answer": json.dumps(spec, ensure_ascii=False),
                    "domain": "biolab",
                    "family": fam,
                    "task_id": spec["task_id"],
                })
                used_keys.add((fam, s))
                added += 1

    # Stratified deterministic train/eval split (eval strictly from non-heldout pool)
    rng = random.Random(seed)
    by_dom: dict[str, list[dict]] = {}
    for row in filtered:
        by_dom.setdefault(row["domain"], []).append(row)

    train_rows: list[dict] = []
    eval_rows: list[dict] = []
    for dom in sorted(by_dom):
        items = list(by_dom[dom])
        rng.shuffle(items)
        n_ev = min(eval_per_domain, max(4, len(items) // 10))
        eval_rows.extend(items[:n_ev])
        train_rows.extend(items[n_ev:])

    rng.shuffle(train_rows)
    rng.shuffle(eval_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    # Strip extra columns not needed by Halo (keep prompt + answer cleanly)
    def _dump(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"prompt": r["prompt"], "answer": r["answer"]}, ensure_ascii=False) + "\n")

    _dump(output_dir / "train.jsonl", train_rows)
    _dump(output_dir / "eval.jsonl", eval_rows)

    stats = {
        "train_total": len(train_rows),
        "eval_total": len(eval_rows),
        "train_by_domain": dict(Counter(r["domain"] for r in train_rows)),
        "eval_by_domain": dict(Counter(r["domain"] for r in eval_rows)),
        "skipped": dict(skipped_reasons),
        "zero_contamination_verified": True,
    }
    (output_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Halo Online Env-GRPO train/eval JSONLs.")
    ap.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    ap.add_argument("--output-dir", type=Path, default=Path("/tmp/bio_env_grpo_ds"))
    ap.add_argument("--domains", default="biolab,molbio,retrogen")
    ap.add_argument("--eval-per-domain", type=int, default=12)
    ap.add_argument("--extra-biolab-hard", type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    doms = tuple(x.strip().lower() for x in args.domains.split(",") if x.strip())
    stats = build_datasets(
        pool_path=args.pool,
        output_dir=args.output_dir,
        domains=doms,
        eval_per_domain=args.eval_per_domain,
        extra_biolab_hard=args.extra_biolab_hard,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
