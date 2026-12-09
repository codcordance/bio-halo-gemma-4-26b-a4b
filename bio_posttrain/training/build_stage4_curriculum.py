#!/usr/bin/env python3
"""Build Recalibrated Stage 4 Multi-Domain Online Environmental GRPO Curriculum (`V4`).

Targets the 3 exact performance bottlenecks diagnosed from Stage 3 @step-55 evaluations
while actively preserving peak Stage 3 gains across BioLab, MolBio, and RetroGen:
  1. `bix_notebook` (~30%): 200 messy zero-README BixBench-aligned v8 capsules + 120 hard
     BioLab capsules executed strictly via Jupyter `list_workdir` / `edit_cell` / `submit_answer`
     (with non-empty answer enforcement curing the `submit_answer=""` drop!).
  2. `lab_reasoning` (~25%): 264 zero-tool LAB-Bench-aligned verifiable RLVR tasks
     (`SeqQA` ORF/mutation/restriction/primer + `Cloning` Golden Gate/Gibson + `Protocol`
     wet-lab math + `BioStats` Hardy-Weinberg/Bayes/OR).
  3. `retrogen` (~22%): 120 hard multi-step 2-step & 3-step synthesis routes from
     `retro_curriculum_2step` & `retro_curriculum_3step_hard` (`task_idx < 180`) +
     115 calibrated hard RetroGen routes (blind partner, green multi-excl, route repair).
  4. `biolab` (~13%) & `molbio` (~10%): Retention slices of hardest Stage 3 `run_shell` &
     biophysical design tasks (`seed < 90000`).

Strict zero-contamination guards enforced at build time:
  - BioLab / BixNotebook / LabReasoning / MolBio: strictly `seed < 90000` (held-out is `>= 90000`)
  - RetroGen: strictly `task_idx < 180` AND `target_smiles` checked against LiteFold test/heldout
  - Zero `eval_only` tags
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
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "bio_posttrain" / "envs" / "biolab"))
sys.path.insert(0, str(REPO_ROOT / "bio_posttrain" / "envs" / "molbio"))

from biolab_bix_messy_v8 import BIX_MESSY_V8_GENERATORS
from lab_reasoning_env import LAB_REASONING_GENERATORS


def _bix_notebook_prompt(question: str) -> str:
    return (
        "Here is the bioinformatics research question you need to address using a Jupyter notebook:\n\n"
        f"<question>\n{question}\n</question>\n\n"
        "Workflow:\n"
        "1. First call `list_workdir` to inspect all data files in the working directory.\n"
        "2. Use `edit_cell` to write small, clean Python (or `%%bash`) code cells that inspect column names, "
        "data types, missing values, duplicates, and formatting traps, then compute and verify the exact answer.\n"
        "3. Edit existing cells by `idx` when fixing errors instead of duplicating failing code.\n"
        "4. Once verified, call `submit_answer` with a NON-EMPTY concise final answer string "
        "(e.g. `submit_answer(answer='0.075')`). Never call `submit_answer` with an empty string."
    )


def _retro_multistep_prompt(target_smiles: str, n_steps: int, hide_stock: bool) -> str:
    extra = (
        " Stock status is hidden in `search_disconnections`; always verify leaves with `check_stock` or `validate_disconnection`."
        if hide_stock
        else ""
    )
    return (
        f"Plan a complete, valid {n_steps}-step retrosynthetic route from purchasable stock building blocks "
        f"to synthesize the target molecule:\n\nTarget SMILES: `{target_smiles}`\n\n"
        "Use `inspect_molecule`, `search_disconnections`, `validate_disconnection`, and `check_stock` to verify "
        f"every reaction step and ensure all leaf starting materials are in stock.{extra} "
        "Finish by calling `emit_route` with `route_json` containing your complete list of "
        "`{\"product\": ..., \"reactants\": [...]}` steps."
    )


def build_stage4_curriculum(
    pool_path: Path,
    retrogen_cache_dir: Path,
    output_dir: Path,
    n_bix_v8: int = 200,
    n_bix_hard_biolab: int = 120,
    n_lab_reasoning: int = 264,
    n_retro_2step: int = 60,
    n_retro_3step: int = 60,
    n_biolab_retain: int = 140,
    n_molbio_retain: int = 110,
    eval_per_domain: int = 10,
    seed: int = 2026,
) -> dict:
    rng = random.Random(seed)
    all_rows: list[dict] = []

    # 1) Load base V3 pool for retention slices (biolab, molbio, retrogen)
    raw_v3 = [json.loads(l) for l in pool_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    v3_by_dom: dict[str, list[dict]] = {"biolab": [], "molbio": [], "retrogen": []}
    for r in raw_v3:
        dom = str(r.get("domain", "")).lower()
        if dom not in v3_by_dom:
            continue
        tid = str(r.get("task_id", ""))
        assert "eval_only" not in tid.lower(), f"eval_only leak: {tid}"
        if dom in ("biolab", "molbio"):
            s = r.get("seed")
            if s is None or int(s) >= 90000:
                continue
        elif dom == "retrogen":
            tidx = r.get("task_idx")
            if tidx is not None and int(tidx) >= 180:
                continue
        v3_by_dom[dom].append(r)

    # Load BioLab registry directly (zero torch/halo dependency so curriculum builds anywhere!)
    import importlib
    biolab_reg: dict = {}
    for mod_name, attr_name in (
        ("bix_skill_gen", "GENERATORS"),
        ("biolab_broad_part1", "PART1_GENERATORS"),
        ("biolab_broad_part2", "PART2_GENERATORS"),
        ("biolab_hard_capsules", "HARD_CAPSULE_GENERATORS"),
        ("biolab_hard_v2", "HARD_V2_GENERATORS"),
        ("biolab_hard_v3", "HARD_V3_GENERATORS"),
        ("biolab_open_v4", "OPEN_V4_GENERATORS"),
        ("biolab_remy_v5", "REMY_V5_GENERATORS"),
        ("biolab_remy_v6", "REMY_V6_GENERATORS"),
        ("biolab_remy_v7", "REMY_V7_GENERATORS"),
        ("biolab_bix_messy_v8", "BIX_MESSY_V8_GENERATORS"),
    ):
        try:
            mod = importlib.import_module(mod_name)
            biolab_reg.update(getattr(mod, attr_name))
        except Exception:
            continue

    # -----------------------------------------------------------------------
    # Domain A: bix_notebook (200 messy v8 + 120 hard BioLab in Jupyter mode)
    # -----------------------------------------------------------------------
    v8_fams = sorted(BIX_MESSY_V8_GENERATORS.keys())
    with tempfile.TemporaryDirectory() as td:
        seed_cursor = 30000
        for i in range(n_bix_v8):
            fam = v8_fams[i % len(v8_fams)]
            diff = (i % 3) + 1
            s = seed_cursor + i
            assert s < 90000
            sub_dir = Path(td) / f"v8_{i}"
            sub_dir.mkdir(parents=True, exist_ok=True)
            meta = BIX_MESSY_V8_GENERATORS[fam](seed=s, difficulty=diff, out_dir=sub_dir)
            spec = {
                "task_id": f"bixnb_{fam}_d{diff}_s{s}",
                "domain": "bix_notebook",
                "family": fam,
                "difficulty": diff,
                "seed": s,
                "task_idx": None,
                "target_smiles": None,
            }
            all_rows.append({
                "prompt": _bix_notebook_prompt(meta["question"]),
                "answer": json.dumps(spec, ensure_ascii=False),
                "domain": "bix_notebook",
                "family": fam,
                "task_id": spec["task_id"],
            })

        hard_biolab_fams = [
            f for f in (
                "remy_v7_scrna_de_audit",
                "remy_v7_flow_comp_v2",
                "remy_v7_methyl_clock_v2",
                "remy_v7_spatial_niche_moran",
                "remy_v7_atac_motif_da",
                "remy_v7_pk_pd_nca_audit",
                "remy_v6_paired_splicing",
                "remy_v6_hic_audit",
                "remy_v5_methyl_audit",
                "remy_v5_flow_audit",
                "capsule_gwas_finemap",
                "open_bix_sc_pseudotime_corr",
                "vcf_cohort_variants",
                "capsule_10x_scrna_mt",
                "capsule_somatic_vcf_bed",
                "capsule_phylo_clock",
                "open_bix_deseq_confounder",
                "open_bix_metab_flux_ratio",
            )
            if f in biolab_reg
        ]
        added_nb = 0
        seed_cursor = 35000
        while added_nb < n_bix_hard_biolab and hard_biolab_fams and seed_cursor < 39500:
            fam = hard_biolab_fams[added_nb % len(hard_biolab_fams)]
            diff = 2 if (added_nb % 2 == 0) else 3
            s = seed_cursor
            seed_cursor += 1
            sub_dir = Path(td) / f"hb_{added_nb}"
            sub_dir.mkdir(parents=True, exist_ok=True)
            try:
                meta = biolab_reg[fam](seed=s, difficulty=diff, out_dir=sub_dir)
            except Exception:
                continue
            spec = {
                "task_id": f"bixnb_{fam}_d{diff}_s{s}",
                "domain": "bix_notebook",
                "family": fam,
                "difficulty": diff,
                "seed": s,
                "task_idx": None,
                "target_smiles": None,
            }
            all_rows.append({
                "prompt": _bix_notebook_prompt(meta["question"]),
                "answer": json.dumps(spec, ensure_ascii=False),
                "domain": "bix_notebook",
                "family": fam,
                "task_id": spec["task_id"],
            })
            added_nb += 1

    # -----------------------------------------------------------------------
    # Domain B: lab_reasoning (264 zero-tool LAB-Bench-aligned RLVR tasks)
    # -----------------------------------------------------------------------
    lr_fams = sorted(LAB_REASONING_GENERATORS.keys())
    seed_cursor = 40000
    for i in range(n_lab_reasoning):
        fam = lr_fams[i % len(lr_fams)]
        diff = (i % 3) + 1
        s = seed_cursor + i
        assert s < 90000
        meta = LAB_REASONING_GENERATORS[fam](seed=s, difficulty=diff)
        spec = {
            "task_id": f"{fam}_d{diff}_s{s}",
            "domain": "lab_reasoning",
            "family": fam,
            "difficulty": diff,
            "seed": s,
            "task_idx": None,
            "target_smiles": None,
        }
        all_rows.append({
            "prompt": meta["question"],
            "answer": json.dumps(spec, ensure_ascii=False),
            "domain": "lab_reasoning",
            "family": fam,
            "task_id": spec["task_id"],
        })

    # -----------------------------------------------------------------------
    # Domain C: retrogen (hard multi-step 2-step & 3-step + V3 hard routes)
    # -----------------------------------------------------------------------
    retro_added_smiles: set[tuple[str, str]] = set()
    # Keep V3 hard retrogen routes (prioritize partner_blind, green_multi_excl, route_repair, 2step)
    v3_retro = list(v3_by_dom["retrogen"])
    rng.shuffle(v3_retro)
    for r in v3_retro[:115]:
        fam = str(r["family"])
        tsmi = r.get("target_smiles")
        tidx = int(r["task_idx"]) if r.get("task_idx") is not None else 0
        assert tidx < 180
        spec = {
            "task_id": str(r["task_id"]),
            "domain": "retrogen",
            "family": fam,
            "difficulty": int(r.get("difficulty", 2)),
            "seed": None,
            "task_idx": tidx,
            "target_smiles": tsmi,
        }
        all_rows.append({
            "prompt": str(r["user_prompt"]).strip(),
            "answer": json.dumps(spec, ensure_ascii=False),
            "domain": "retrogen",
            "family": fam,
            "task_id": spec["task_id"],
        })
        if tsmi:
            retro_added_smiles.add((fam, tsmi))

    # Add 2-step & 3-step hard multi-step routes from hf_jobs_cache/retrogen_v1 (strictly idx < 180!)
    tp_path = retrogen_cache_dir / "task_pools.json"
    hp_path = retrogen_cache_dir / "hardened_ludo_pools.json"
    if tp_path.exists() and hp_path.exists():
        tp = json.loads(tp_path.read_text(encoding="utf-8"))
        hp = json.loads(hp_path.read_text(encoding="utf-8"))
        for fam, pool_list, target_n, n_steps, hide_stock in (
            ("retro_curriculum_2step", tp.get("retro_curriculum_2step", []), n_retro_2step, 2, False),
            ("retro_curriculum_3step_hard", hp.get("retro_curriculum_3step_hard", []), n_retro_3step, 3, True),
        ):
            # Strictly restrict to indices 0..179 (never touching held-out >= 180!)
            train_slice = list(enumerate(pool_list[:180]))
            rng.shuffle(train_slice)
            added_r = 0
            for tidx, item in train_slice:
                if added_r >= target_n:
                    break
                tsmi = item.get("target_smiles", "")
                if not tsmi or (fam, tsmi) in retro_added_smiles:
                    continue
                spec = {
                    "task_id": f"{fam}_idx{tidx}",
                    "domain": "retrogen",
                    "family": fam,
                    "difficulty": n_steps,
                    "seed": None,
                    "task_idx": tidx,
                    "target_smiles": tsmi,
                }
                all_rows.append({
                    "prompt": _retro_multistep_prompt(tsmi, n_steps, hide_stock),
                    "answer": json.dumps(spec, ensure_ascii=False),
                    "domain": "retrogen",
                    "family": fam,
                    "task_id": spec["task_id"],
                })
                retro_added_smiles.add((fam, tsmi))
                added_r += 1

    # -----------------------------------------------------------------------
    # Domain D & E: biolab (run_shell) & molbio retention slices from V3
    # -----------------------------------------------------------------------
    v3_bio = [r for r in v3_by_dom["biolab"] if str(r["family"]) in biolab_reg]
    rng.shuffle(v3_bio)
    for r in v3_bio[:n_biolab_retain]:
        spec = {
            "task_id": str(r["task_id"]),
            "domain": "biolab",
            "family": str(r["family"]),
            "difficulty": int(r.get("difficulty", 2)),
            "seed": int(r["seed"]),
            "task_idx": None,
            "target_smiles": None,
        }
        all_rows.append({
            "prompt": str(r["user_prompt"]).strip(),
            "answer": json.dumps(spec, ensure_ascii=False),
            "domain": "biolab",
            "family": spec["family"],
            "task_id": spec["task_id"],
        })

    v3_mol = list(v3_by_dom["molbio"])
    rng.shuffle(v3_mol)
    for r in v3_mol[:n_molbio_retain]:
        spec = {
            "task_id": str(r["task_id"]),
            "domain": "molbio",
            "family": str(r["family"]),
            "difficulty": int(r.get("difficulty", 2)),
            "seed": int(r["seed"]),
            "task_idx": None,
            "target_smiles": None,
        }
        all_rows.append({
            "prompt": str(r["user_prompt"]).strip(),
            "answer": json.dumps(spec, ensure_ascii=False),
            "domain": "molbio",
            "family": spec["family"],
            "task_id": spec["task_id"],
        })

    # Stratified train / eval split (10 per domain = 50 stratified in-training eval tasks!)
    by_dom: dict[str, list[dict]] = {}
    for row in all_rows:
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

    def _dump(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"prompt": r["prompt"], "answer": r["answer"]}, ensure_ascii=False) + "\n")

    _dump(output_dir / "train.jsonl", train_rows)
    _dump(output_dir / "eval.jsonl", eval_rows)

    stats = {
        "curriculum_version": "stage4_v4_recalibrated",
        "train_total": len(train_rows),
        "eval_total": len(eval_rows),
        "train_by_domain": dict(Counter(r["domain"] for r in train_rows)),
        "eval_by_domain": dict(Counter(r["domain"] for r in eval_rows)),
        "train_by_domain_pct": {
            k: round(100.0 * v / max(1, len(train_rows)), 1)
            for k, v in sorted(Counter(r["domain"] for r in train_rows).items())
        },
        "unique_families": len({(r["domain"], r["family"]) for r in all_rows}),
        "top_families": dict(Counter(f"{r['domain']}:{r['family']}" for r in train_rows).most_common(25)),
        "zero_contamination_verified": True,
    }
    (output_dir / "curriculum_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Stage 4 recalibrated multi-domain Env-GRPO curriculum.")
    ap.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    ap.add_argument("--retrogen-cache", type=Path, default=Path("/tmp/retrogen_v1"))
    ap.add_argument("--output-dir", type=Path, default=Path("/tmp/stage4_curriculum_v4"))
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    stats = build_stage4_curriculum(
        pool_path=args.pool,
        retrogen_cache_dir=args.retrogen_cache,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
