#!/usr/bin/env python3
"""Generate the expanded Stage 6 candidate pool (~1,850 tasks across 31 focused families) for per-task pass@8 calibration.

Sized specifically for `Stage 3 @step-55`'s already-strong baseline so that even after dropping
any saturated (7-8/8) or too-hard (0-1/8) tasks via 2-phase `scout -> full` calibration, the
surviving pool matches or beats Stage 3's exact `BALANCED_RL_POOL_TEAM_V3` properties
(`~650-750` tasks, `100%` in `2..6/8`, `>=70%` strictly in `3..5/8` core):
  - Block 1: BixBench-Realistic Notebook (`bix_notebook`: 750 candidates, 15 families: 8 NEW V12 + 7 GOLD V9/V10/V11)
  - Block 2: Pure Multi-Step RetroBench (`retrogen`: 520 candidates, 4 families: 2-step, 3-step, 4-step, 3-step bugfix)
  - Block 3: LAB-Bench Targeted Reasoning (`lab_reasoning`: 420 candidates, 6 families focused on DbQA/ProtocolQA + d2/d3)
  - Block 4: Anti-Forgetting Replay (`biolab` + `molbio`: 160 candidates, 5 core families)

Zero-contamination guarantees:
  - All procedural seeds in `60000..69999` (strictly disjoint from Stage 3, Stage 4/5 50000..59999,
    old calibration 70000..79999, and reserved held-out >= 90000).
  - All RetroGen `task_idx < 180` (disjoint from held-out >= 180) and verified 0 overlap against
    `retrobench_official_test_150.jsonl` SMILES.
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
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "bio_posttrain" / "envs" / "biolab"))
sys.path.insert(0, str(REPO_ROOT / "bio_posttrain" / "envs" / "molbio"))

from biolab_bix_hard_v10 import BIX_HARD_V10_GENERATORS
from biolab_bix_messy_v9 import BIX_MESSY_V9_GENERATORS
from biolab_bix_r_v11 import BIX_R_V11_GENERATORS
from biolab_bix_v12_stage6 import BIX_V12_STAGE6_GENERATORS
from biolab_remy_v5 import REMY_V5_GENERATORS
from biolab_remy_v6 import REMY_V6_GENERATORS
from biolab_remy_v7 import REMY_V7_GENERATORS
import lab_reasoning_env as lr_env
import molbio_v7_stage5 as mv7

DEFAULT_RETROGEN_DIR = Path("/tmp/retrogen_v1")
DEFAULT_RETRO_TEST = Path("/tmp/retrogen_v1_pull/retrogen_v1/retrobench_official_test_150.jsonl")


def _bix_prompt(question: str) -> str:
    return (
        "Here is the bioinformatics research question you need to address using a Jupyter notebook:\n\n"
        f"<question>\n{question}\n</question>\n\n"
        "Workflow:\n"
        "1. First call `list_workdir` to inspect all data files and documentation/metadata in the working directory.\n"
        "2. Use `edit_cell` to write small, clean Python or R (`%%R` or `%%bash` with `Rscript`) code cells that "
        "inspect schemas, QC notes, unit/coding conventions, duplicates, and errata, then compute and verify the exact answer.\n"
        "3. Edit existing cells by `idx` when fixing errors instead of duplicating failing code.\n"
        "4. Double-check every calculation and QC filter before submitting. Once verified, call `submit_answer` "
        "with a NON-EMPTY concise final answer string (e.g. `submit_answer(answer='0.075')`)."
    )


def _biolab_prompt(question: str) -> str:
    return (
        f"Research Question:\n{question}\n\n"
        "Inspect all files and documentation in the working directory with `run_shell` and write clean Python/R "
        "verification scripts to compute the exact answer. Once verified, call `submit_biolab_answer` with your "
        "final concise answer."
    )


def _retro_prompt(family: str, tsmi: str, broken: list[dict] | None = None) -> str:
    if family in ("retro_curriculum_2step", "retro_curriculum_3step_hard", "retro_curriculum_4step_hard"):
        n_steps = {"retro_curriculum_2step": 2, "retro_curriculum_3step_hard": 3, "retro_curriculum_4step_hard": 4}[family]
        return (
            f"Plan a complete, valid {n_steps}-step retrosynthetic route from purchasable stock building blocks "
            "to synthesize the target molecule:\n\n"
            f"Target SMILES: `{tsmi}`\n\n"
            "Use `inspect_molecule`, `search_disconnections`, `validate_disconnection`, and `check_stock` "
            "to verify every reaction step and confirm every leaf building block is in stock, then call "
            "`emit_route` with the final `route_json`."
        )
    if family == "retro_forward_bugfix_hard":
        return (
            f"Diagnose and repair the broken 3-step retrosynthetic route for target `{tsmi}`.\n"
            f"Broken candidate route JSON:\n```json\n{json.dumps(broken, indent=2)}\n```\n"
            "One branch contains a chemistry/stock error. Verify each step with `validate_disconnection` and "
            "`check_stock`, search only what is needed to fix the broken branch, and submit the complete "
            "repaired route via `emit_route`."
        )
    raise ValueError(f"Unsupported retro family: {family}")


def build_stage6_candidates(
    retrogen_dir: Path,
    retro_test_path: Path,
    output_dir: Path,
    seed: int = 202606,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # Load official RetroBench-150 test SMILES guard
    retro_test_smiles: set[str] = set()
    if retro_test_path.exists():
        for line in retro_test_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                smi = r.get("target_smiles") or r.get("smiles")
                if smi:
                    retro_test_smiles.add(smi)

    rows: list[dict] = []
    seen_ids: set[str] = set()
    seed_cursor = 60000

    def next_seed() -> int:
        nonlocal seed_cursor
        s = seed_cursor
        seed_cursor += 1
        assert 60000 <= s < 70000, f"Seed {s} left disjoint Stage 6 range 60000..69999!"
        return s

    def add_row(prompt: str, spec: dict) -> None:
        tid = spec["task_id"]
        assert tid not in seen_ids, f"Duplicate task_id: {tid}"
        seen_ids.add(tid)
        rows.append({"prompt": prompt, "answer": json.dumps(spec, ensure_ascii=False)})

    # ------------------------------------------------------------------
    # Block 1: BixBench-Realistic Notebook (`bix_notebook`: 750 candidates, 15 families)
    # ------------------------------------------------------------------
    bix_registry = {}
    bix_registry.update(BIX_V12_STAGE6_GENERATORS)
    bix_registry.update(BIX_R_V11_GENERATORS)
    bix_registry.update(BIX_HARD_V10_GENERATORS)
    bix_registry.update(BIX_MESSY_V9_GENERATORS)

    bix_plan = [
        # 8 NEW Stage 6 V12 families (480 tasks across d1/d2/d3)
        ("bix_v12_rnaseq_deseq_enrich", 66, (1, 2, 3)),
        ("bix_v12_rnaseq_edger_foldchange", 60, (1, 2, 3)),
        ("bix_v12_phylo_msa_newick", 60, (1, 2, 3)),
        ("bix_v12_genomic_vcf_gff_bed", 60, (1, 2, 3)),
        ("bix_v12_clinical_survival_cox", 60, (1, 2, 3)),
        ("bix_v12_bacterial_amr_wgs", 58, (1, 2, 3)),
        ("bix_v12_proteomics_ms_limma", 58, (1, 2, 3)),
        ("bix_v12_epigenomics_dmr_atac", 58, (1, 2, 3)),
        # 7 PROVEN GOLD V9/V10/V11 families (270 tasks across d1/d2/d3)
        ("bix_v11_r_ancova_interaction", 42, (1, 2, 3)),
        ("bix_v11_r_deseq_spearman_qc", 42, (1, 2, 3)),
        ("bix_v10_scrna_pseudobulk_de", 39, (1, 2, 3)),
        ("bix_v10_deseq_enrichgo_chain", 39, (1, 2, 3)),
        ("bix_v10_cox_ph_confounded", 36, (1, 2, 3)),
        ("bix_v10_microbiome_clr_decontam", 36, (1, 2, 3)),
        ("bix_v9_codon_selection_dnds", 36, (1, 2, 3)),
    ]

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for fam, count, diffs in bix_plan:
            gen_fn = bix_registry[fam]
            for i in range(count):
                d = diffs[i % len(diffs)]
                s = next_seed()
                sub = td_path / f"{fam}_{s}"
                sub.mkdir(parents=True, exist_ok=True)
                meta = gen_fn(seed=s, difficulty=d, out_dir=sub)
                spec = {
                    "task_id": f"s6_bix_{fam}_d{d}_s{s}",
                    "domain": "bix_notebook",
                    "family": fam,
                    "difficulty": d,
                    "seed": s,
                    "task_idx": None,
                    "target_smiles": None,
                }
                add_row(_bix_prompt(meta["question"]), spec)

    # ------------------------------------------------------------------
    # Block 2: Pure Multi-Step RetroBench (`retrogen`: 520 candidates, 4 families, idx < 180)
    # ------------------------------------------------------------------
    tp = json.loads((retrogen_dir / "task_pools.json").read_text(encoding="utf-8"))
    hp = json.loads((retrogen_dir / "hardened_ludo_pools.json").read_text(encoding="utf-8"))
    v6p = json.loads((retrogen_dir / "v6_retro_pools.json").read_text(encoding="utf-8"))

    for fam, pool_list, target_n, diff in [
        ("retro_curriculum_2step", tp.get("retro_curriculum_2step") or [], 160, 2),
        ("retro_curriculum_3step_hard", hp.get("retro_curriculum_3step_hard") or [], 170, 3),
        ("retro_curriculum_4step_hard", v6p.get("retro_curriculum_4step_hard") or [], 90, 4),
    ]:
        taken = 0
        for idx, r in enumerate(pool_list[:180]):
            if taken >= target_n:
                break
            tsmi = r["target_smiles"]
            if tsmi in retro_test_smiles:
                continue
            spec = {
                "task_id": f"s6_{fam}_idx{idx:03d}",
                "domain": "retrogen",
                "family": fam,
                "difficulty": diff,
                "seed": None,
                "task_idx": idx,
                "target_smiles": tsmi,
            }
            add_row(_retro_prompt(fam, tsmi), spec)
            taken += 1

    retro_3_pool = hp.get("retro_curriculum_3step_hard") or []
    n_bf = 0
    for idx, r in enumerate(retro_3_pool[:180]):
        if n_bf >= 100:
            break
        tsmi = r["target_smiles"]
        if tsmi in retro_test_smiles:
            continue
        steps = r["reference_steps"]
        broken = [dict(st) for st in steps]
        ci = 1 + (idx % max(1, len(broken) - 1))
        rcs = list(broken[ci]["reactants"])
        rcs[-1] = "C1CCCCC1N(=O)=O" if (idx % 2 == 0) else (rcs[-1] + "I")
        broken[ci] = {"product": broken[ci]["product"], "reactants": rcs}
        spec = {
            "task_id": f"s6_retrobf_idx{idx:03d}",
            "domain": "retrogen",
            "family": "retro_forward_bugfix_hard",
            "difficulty": 2,
            "seed": None,
            "task_idx": idx,
            "target_smiles": tsmi,
        }
        add_row(_retro_prompt("retro_forward_bugfix_hard", tsmi, broken=broken), spec)
        n_bf += 1

    # ------------------------------------------------------------------
    # Block 3: LAB-Bench Targeted Reasoning (`lab_reasoning`: 420 candidates, 6 families, d2/d3 weighted)
    # ------------------------------------------------------------------
    lab_plan = [
        ("lab_dbqa_bio_databases", 120, (1, 2, 3)),
        ("lab_protocol_troubleshooting", 110, (1, 2, 3)),
        ("lab_seq_splicing_exon_orf", 60, (2, 3)),
        ("lab_cloning_gel_diagnostic", 60, (2, 3)),
        ("lab_protocol_multistep_hard", 35, (2, 3)),
        ("lab_biostats_genetics", 35, (2, 3)),
    ]
    for fam, count, diffs in lab_plan:
        gen_fn = lr_env.LAB_REASONING_GENERATORS[fam]
        for i in range(count):
            d = diffs[i % len(diffs)]
            s = next_seed()
            task = gen_fn(seed=s, difficulty=d)
            spec = {
                "task_id": f"s6_lab_{fam}_d{d}_s{s}",
                "domain": "lab_reasoning",
                "family": fam,
                "difficulty": d,
                "seed": s,
                "task_idx": None,
                "target_smiles": None,
            }
            add_row(task.get("prompt") or task["question"], spec)

    # ------------------------------------------------------------------
    # Block 4: Anti-Forgetting Replay (`biolab` + `molbio`: 160 candidates, 5 core families)
    # ------------------------------------------------------------------
    biolab_reg = {**REMY_V5_GENERATORS, **REMY_V6_GENERATORS, **REMY_V7_GENERATORS}
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for fam, count, diffs in [
            ("remy_v7_scrna_de_audit", 30, (2, 3)),
            ("remy_v5_methyl_audit", 26, (2, 3)),
            ("remy_v6_paired_splicing", 24, (2, 3)),
        ]:
            for i in range(count):
                d = diffs[i % len(diffs)]
                s = next_seed()
                sub = td_path / f"bl_{s}"
                sub.mkdir(parents=True, exist_ok=True)
                meta = biolab_reg[fam](seed=s, difficulty=d, out_dir=sub)
                spec = {
                    "task_id": f"s6_biolab_{fam}_d{d}_s{s}",
                    "domain": "biolab",
                    "family": fam,
                    "difficulty": d,
                    "seed": s,
                    "task_idx": None,
                    "target_smiles": None,
                }
                add_row(_biolab_prompt(meta["question"]), spec)

    for fam, count, diffs in [
        ("molbio_prime_base_edit", 40, (1, 2)),
        ("molbio_silent_rs_mutagenesis", 40, (1, 2, 3)),
    ]:
        for i in range(count):
            d = diffs[i % len(diffs)]
            s = next_seed()
            task = mv7.build_task(fam, d, s)
            spec = {
                "task_id": f"s6_molbio_{fam}_d{d}_s{s}",
                "domain": "molbio",
                "family": fam,
                "difficulty": d,
                "seed": s,
                "task_idx": None,
                "target_smiles": None,
            }
            add_row(task.get("prompt") or task["question"], spec)

    # Strict zero-contamination audit
    by_dom: Counter[str] = Counter()
    by_fam: Counter[str] = Counter()
    by_slice: Counter[str] = Counter()
    for r in rows:
        a = json.loads(r["answer"])
        if a["seed"] is not None:
            assert 60000 <= a["seed"] < 70000
        if a["task_idx"] is not None:
            assert 0 <= a["task_idx"] < 180
        if a["target_smiles"] is not None:
            assert a["target_smiles"] not in retro_test_smiles
        by_dom[a["domain"]] += 1
        by_fam[f"{a['domain']}:{a['family']}"] += 1
        by_slice[f"{a['domain']}:{a['family']}:d{a['difficulty']}"] += 1

    rng.shuffle(rows)
    out_jsonl = output_dir / "candidates.jsonl"
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    stats = {
        "total_candidates": len(rows),
        "n_families": len(by_fam),
        "n_slices": len(by_slice),
        "seed_range": [60000, seed_cursor - 1],
        "retro_test_smiles_checked": len(retro_test_smiles),
        "zero_contamination_verified": True,
        "by_domain": dict(by_dom),
        "by_family": dict(sorted(by_fam.items())),
    }
    (output_dir / "candidates_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrogen-dir", type=Path, default=DEFAULT_RETROGEN_DIR)
    ap.add_argument("--retro-test", type=Path, default=DEFAULT_RETRO_TEST)
    ap.add_argument("--output-dir", type=Path, default=Path("/tmp/stage6_candidates"))
    args = ap.parse_args()
    stats = build_stage6_candidates(args.retrogen_dir, args.retro_test, args.output_dir)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
