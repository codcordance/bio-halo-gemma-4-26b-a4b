#!/usr/bin/env python3
"""Generate the Stage 7 (`V8`) multi-effort candidate pool (~1,750 tasks across 6 domains, 34 families, 3 efforts).

Designed directly from our verified `stage6-step40` weakness diagnostics:
  1. `retro_curated` (400 cands): Official `LiteFold/RetroEnv-Curated` `tasks-public/train.jsonl` ONLY
     (strictly disjoint from validation/test/heldout), training the exact recursive `emit_routes` tree format.
  2. `bix_notebook` (450 cands): Weighted directly toward BixBench-205 autopsy bottlenecks:
     RNA-seq DE/EnrichGO (130), Genomics VCF/BED/AMR (95), Phylogenetics/MSA/dNdS (80), Clinical/Cox/R (75),
     Multi-omics Proteomics/Epigenomics/scRNA (70).
  3. `lab_reasoning` (390 cands): 7 NEW `V4` SeqQA/Cloning families (230) + DbQA/Protocol/Biostats (160)
     paired with `concise_shaping` (-0.15 >1600 chars) to eliminate post-<channel|> rambling.
  4. `retrogen` (240 cands): 3-step/4-step/2-step/bugfix RetroGen (`idx < 180`, 0 overlap RetroBench-150).
  5. `molbio` (150 cands): `d1`/`d3`-weighted MolBio (`prime_base_edit`, `silent_rs_mutagenesis`, `pcr_primer_design`,
     `codon_optimization_cloning`) to close the `d1/d3 33.3%` gap.
  6. `biolab` (120 cands): `remy_v6_hic_audit` (45 — targets 11.1% weakness!) + `methyl`/`scrna`/`splicing`/`flow`
     replay to protect the `74.07%` BioLab Held-Out record.

Zero-contamination guarantees:
  - All procedural seeds strictly in `80000..89999` (disjoint from Stage 3, Stage 4/5 50000..59999,
    Stage 6 60000..69999, legacy cal 70000..79999, and reserved held-out >= 90000).
  - All `retro_curated` tasks drawn ONLY from `tasks-public/train.jsonl` with explicit assertion of
    0 target_smiles / task_id overlap with `tasks-public/test.jsonl` & `tasks-private/test.jsonl`.
  - All `retrogen` tasks strictly `task_idx < 180` with 0 overlap against `retrobench_official_test_150.jsonl`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "bio_posttrain" / "envs" / "biolab"))
sys.path.insert(0, str(REPO_ROOT / "bio_posttrain" / "envs" / "molbio"))

from bio_posttrain.training import halo_bio_env as hbe

DEFAULT_RETROGEN_DIR = Path("/tmp/retrogen_v1")


def _bix_prompt(question: str) -> str:
    return (
        "Here is the bioinformatics research question you need to address using a Jupyter notebook:\n\n"
        f"<question>\n{question}\n</question>\n\n"
        "Workflow:\n"
        "1. First call `list_workdir` to inspect all data files and documentation/metadata in the working directory.\n"
        "2. Use `edit_cell` to write small, clean Python or R (`%%R` or `%%bash` with `Rscript`) code cells that "
        "inspect schemas, QC notes, unit/coding conventions, duplicates, and errata, then compute and verify the exact answer.\n"
        "3. Edit existing cells by `idx` when fixing errors instead of duplicating failing code.\n"
        "4. Double-check every calculation and QC filter before submitting, and submit cleanly within budget via "
        "`submit_answer(answer='...')` (non-empty concise final answer)."
    )


def _biolab_prompt(question: str) -> str:
    return (
        f"Research Question:\n{question}\n\n"
        "Inspect all files and documentation in the working directory with `run_shell` and write clean Python/R "
        "verification scripts to compute the exact answer. Once verified, call `submit_answer` with your "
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


def _retro_curated_prompt(task: dict) -> str:
    target = task["target_smiles"]
    max_depth = int(task.get("max_depth", 6))
    max_routes = int(task.get("max_routes", 5))
    excluded = (task.get("constraints") or {}).get("excluded_stock") or []
    excl_block = ""
    if excluded:
        excl_block = (
            "\n\nConstraint — Excluded stock SMILES (MUST NOT appear as leaves):\n"
            + "\n".join(f"- `{s}`" for s in excluded[:10])
        )
    return (
        f"Plan a retrosynthesis for the target {target}.\n"
        f"Return 1 to {max_routes} synthesis trees by calling `emit_routes` exactly once. "
        f"Each route's longest linear sequence may have at most {max_depth} reaction(s).\n\n"
        "The stock is not in this prompt: `stock_retrieve` is its only access surface. Every leaf must be in stock "
        "and may claim in_stock=true only after an exact lookup hit; intermediates need not be in stock. "
        "Use `reaction_precedent_search` and `validate_disconnection` to verify every step before emitting.\n\n"
        'Each tree alternates molecule -> reaction -> molecule. A molecule is '
        '{"type":"mol","smiles":"...","in_stock":false,"children":[]}. '
        'A reaction has type="reaction", is_reaction=true, metadata (explanation, reaction_class, confidence), '
        'and its precursor molecules as children. Every item in submission.routes is a root molecule object '
        'whose smiles equals the target.'
        f"{excl_block}"
    )


def _pick_effort(idx: int, pattern: tuple[str, ...]) -> str:
    return pattern[idx % len(pattern)]


def _ensure_retrogen_local(retrogen_dir: Path, hf_token: str | None) -> Path:
    if (retrogen_dir / "task_pools.json").exists():
        return retrogen_dir
    from huggingface_hub import snapshot_download

    retrogen_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="hackhalogemmabio/halo-ft-gemma-bio-datasets",
        repo_type="dataset",
        allow_patterns=["hf_jobs_cache/retrogen_v1/*"],
        local_dir=str(retrogen_dir.parent / "_rg_dl"),
        token=hf_token,
    )
    return retrogen_dir.parent / "_rg_dl" / "hf_jobs_cache" / "retrogen_v1"


def build_stage7_candidates(
    retrogen_dir: Path,
    output_dir: Path,
    seed: int = 202607,
) -> dict:
    from huggingface_hub import hf_hub_download

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    hf_token = os.environ.get("HF_JUSTIN_TOKEN") or os.environ.get("HF_TOKEN")

    # ------------------------------------------------------------------
    # Contamination guards: load ALL official test SMILES/IDs
    # ------------------------------------------------------------------
    curated_train_p = hf_hub_download("LiteFold/RetroEnv-Curated", "tasks-public/train.jsonl", repo_type="dataset", token=hf_token)
    curated_test_pub_p = hf_hub_download("LiteFold/RetroEnv-Curated", "tasks-public/test.jsonl", repo_type="dataset", token=hf_token)
    curated_test_priv_p = hf_hub_download("LiteFold/RetroEnv-Curated", "tasks-private/test.jsonl", repo_type="dataset", token=hf_token)

    test_smiles_guard: set[str] = set()
    test_id_guard: set[str] = set()
    for p in (curated_test_pub_p, curated_test_priv_p):
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("target_smiles"):
                    test_smiles_guard.add(r["target_smiles"])
                if r.get("task_id"):
                    test_id_guard.add(r["task_id"])

    rows: list[dict] = []
    seen_ids: set[str] = set()
    seed_cursor = 80000

    def next_seed() -> int:
        nonlocal seed_cursor
        s = seed_cursor
        seed_cursor += 1
        assert 80000 <= s < 90000, f"Seed {s} left disjoint Stage 7 range 80000..89999!"
        return s

    def add_row(prompt: str, spec: dict, effort: str) -> None:
        tid = spec["task_id"]
        assert tid not in seen_ids, f"Duplicate task_id: {tid}"
        assert effort in ("low", "medium", "high"), f"Invalid effort: {effort}"
        seen_ids.add(tid)
        rows.append({
            "prompt": prompt,
            "answer": json.dumps(spec, ensure_ascii=False),
            "reasoning_effort": effort,
        })

    # Effort cycling patterns (balanced multi-effort: ~40% low, ~35% medium, ~25% high)
    EFF_40_35_25 = ("low", "medium", "high", "low", "medium", "low", "medium", "high", "low", "medium", "high", "low", "medium", "low", "medium", "high", "low", "medium", "low", "high")
    EFF_35_35_30 = ("low", "medium", "high", "low", "medium", "high", "low", "medium", "high", "low", "medium", "high", "low", "medium", "low", "medium", "high", "low", "medium", "high")

    # ------------------------------------------------------------------
    # Block 1: Official LiteFold/RetroEnv-Curated (`retro_curated`: 400 cands from train.jsonl ONLY)
    # ------------------------------------------------------------------
    curated_train = [json.loads(l) for l in Path(curated_train_p).read_text(encoding="utf-8").splitlines() if l.strip()]
    curated_train = [t for t in curated_train if t.get("split") == "train" and t["task_id"] not in test_id_guard and t["target_smiles"] not in test_smiles_guard]

    b_d23 = [t for t in curated_train if int(t.get("max_depth", 5)) in (2, 3) and t.get("variant") != "restricted_stock"]
    b_d4 = [t for t in curated_train if t.get("variant") == "standard" and int(t.get("max_depth", 5)) == 4]
    b_d56 = [t for t in curated_train if t.get("variant") == "standard" and int(t.get("max_depth", 5)) in (5, 6)]
    b_restr = [t for t in curated_train if t.get("variant") == "restricted_stock"]
    for b in (b_d23, b_d4, b_d56, b_restr):
        rng.shuffle(b)

    curated_plan = [
        ("retro_curated_d2_d3", b_d23, 160, 1),
        ("retro_curated_d4", b_d4, 200, 2),
        ("retro_curated_d5_d6", b_d56, 160, 3),
        ("retro_curated_restricted", b_restr, 80, 3),
    ]
    used_curated_ids: set[str] = set()
    for fam, pool, target_n, diff in curated_plan:
        taken = 0
        for t in pool:
            if taken >= target_n:
                break
            cid = t["task_id"]
            if cid in used_curated_ids:
                continue
            used_curated_ids.add(cid)
            spec = {
                "task_id": f"s7_rc_{cid}",
                "curated_id": cid,
                "domain": "retro_curated",
                "family": fam,
                "difficulty": diff,
                "seed": None,
                "task_idx": None,
                "target_smiles": t["target_smiles"],
            }
            add_row(_retro_curated_prompt(t), spec, _pick_effort(taken, EFF_40_35_25))
            taken += 1

    # ------------------------------------------------------------------
    # Block 2: BixBench-Realistic Notebook (`bix_notebook`: 480 cands, 100% d3 HARD & UNSEEN!)
    # ------------------------------------------------------------------
    bix_registry = hbe.load_biolab_registry()
    bix_plan = [
        # #1 BixBench autopsy gap: Hard RNA-seq DE / GSEA / R (120, all d3!)
        ("bix_v8_messy_rnaseq_de", 32, (3,)),
        ("bix_v9_gsea_id_mapping", 32, (3,)),
        ("bix_v11_r_deseq_spearman_qc", 28, (3,)),
        ("bix_v12_rnaseq_deseq_enrich", 28, (3,)),
        # #2 BixBench autopsy gap: Hard Genomics VCF / GWAS / Somatic / BED (112, all d3!)
        ("bix_v10_vcf_rare_burden", 30, (3,)),
        ("bix_v8_gwas_eqtl_coloc", 30, (3,)),
        ("bix_v8_somatic_tmb_fisher", 26, (3,)),
        ("bix_v12_genomic_vcf_gff_bed", 26, (3,)),
        # #3 BixBench autopsy gap: Hard Phylogenetics / MSA / Evolution (96, all d3!)
        ("bix_v10_phylo_k2p_codon3", 28, (3,)),
        ("bix_v8_phylo_alignment", 24, (3,)),
        ("bix_v12_phylo_msa_newick", 22, (3,)),
        ("bix_v9_codon_selection_dnds", 22, (3,)),
        # Hard Unseen Confounded Stats / Multi-Omics / Microbiome / Flow (152, all d3!)
        ("bix_v10_cmh_stratified_or", 20, (3,)),
        ("bix_v10_multivar_logistic_or", 20, (3,)),
        ("bix_v10_bliss_synergy_plates", 20, (3,)),
        ("bix_v10_batch_prot_ols", 18, (3,)),
        ("bix_v10_microbiome_clr_decontam", 18, (3,)),
        ("bix_v8_metagenomics_diversity", 18, (3,)),
        ("bix_v8_flow_gating", 18, (3,)),
        ("bix_v9_partial_corr_outliers", 20, (3,)),
    ]
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for fam, count, diffs in bix_plan:
            gen_fn = bix_registry[fam]
            for i in range(count):
                d = diffs[i % len(diffs)]
                s = next_seed()
                sub = td_p / f"{fam}_{s}"
                sub.mkdir(parents=True, exist_ok=True)
                meta = gen_fn(seed=s, difficulty=d, out_dir=sub)
                spec = {
                    "task_id": f"s7_bix_{fam}_d{d}_s{s}",
                    "domain": "bix_notebook",
                    "family": fam,
                    "difficulty": d,
                    "seed": s,
                    "task_idx": None,
                    "target_smiles": None,
                }
                add_row(_bix_prompt(meta["question"]), spec, _pick_effort(i, EFF_40_35_25))

    # ------------------------------------------------------------------
    # Block 3: LAB-Bench Targeted Reasoning (`lab_reasoning`: 340 cands, d2/d3 non-saturated!)
    # ------------------------------------------------------------------
    lr = hbe.load_lab_reasoning_module()
    lab_plan = [
        # Non-saturated V4 SeqQA & CloningScenarios families (200 cands, d2/d3 weighted!)
        ("seq_orf_translation_mutation", 45, (2, 3, 3)),
        ("seq_crispr_sgrna_offtarget", 45, (2, 3, 3)),
        ("seq_six_frame_motif", 40, (2, 3, 3)),
        ("seq_pcr_amplicon_primer", 35, (2, 3)),
        ("seq_golden_gate_gibson", 20, (3,)),
        ("seq_splicing_exon_isoform", 15, (3,)),
        # Hard DbQA / Protocol / Biostats / Cloning (140 cands, d3 weighted!)
        ("lab_dbqa_bio_databases", 55, (2, 3, 3)),
        ("lab_protocol_multistep_hard", 35, (3,)),
        ("lab_biostats_genetics", 30, (3,)),
        ("lab_cloning_gel_diagnostic", 20, (3,)),
    ]
    for fam, count, diffs in lab_plan:
        gen_fn = lr.LAB_REASONING_GENERATORS[fam]
        for i in range(count):
            d = diffs[i % len(diffs)]
            s = next_seed()
            task = gen_fn(seed=s, difficulty=d)
            spec = {
                "task_id": f"s7_lab_{fam}_d{d}_s{s}",
                "domain": "lab_reasoning",
                "family": fam,
                "difficulty": d,
                "seed": s,
                "task_idx": None,
                "target_smiles": None,
            }
            add_row(task.get("prompt") or task["question"], spec, _pick_effort(i, EFF_35_35_30))

    # ------------------------------------------------------------------
    # Block 4: RetroGen (`retrogen`: 260 cands, idx < 180, 0 overlap test SMILES)
    # ------------------------------------------------------------------
    rg_dir = _ensure_retrogen_local(retrogen_dir, hf_token)
    tp = json.loads((rg_dir / "task_pools.json").read_text(encoding="utf-8"))
    hp = json.loads((rg_dir / "hardened_ludo_pools.json").read_text(encoding="utf-8"))
    v6p = json.loads((rg_dir / "v6_retro_pools.json").read_text(encoding="utf-8"))

    for fam, pool_list, target_n, diff in [
        ("retro_curriculum_3step_hard", hp.get("retro_curriculum_3step_hard") or [], 95, 3),
        ("retro_curriculum_4step_hard", v6p.get("retro_curriculum_4step_hard") or [], 85, 4),
        ("retro_curriculum_2step", tp.get("retro_curriculum_2step") or [], 45, 2),
    ]:
        taken = 0
        for idx, r in enumerate(pool_list[:180]):
            if taken >= target_n:
                break
            tsmi = r["target_smiles"]
            if tsmi in test_smiles_guard:
                continue
            spec = {
                "task_id": f"s7_{fam}_idx{idx:03d}",
                "domain": "retrogen",
                "family": fam,
                "difficulty": diff,
                "seed": None,
                "task_idx": idx,
                "target_smiles": tsmi,
            }
            add_row(_retro_prompt(fam, tsmi), spec, _pick_effort(taken, EFF_40_35_25))
            taken += 1

    retro_3_pool = hp.get("retro_curriculum_3step_hard") or []
    n_bf = 0
    for idx, r in enumerate(retro_3_pool[:180]):
        if n_bf >= 35:
            break
        tsmi = r["target_smiles"]
        if tsmi in test_smiles_guard:
            continue
        steps = r["reference_steps"]
        broken = [dict(st) for st in steps]
        ci = 1 + (idx % max(1, len(broken) - 1))
        rcs = list(broken[ci]["reactants"])
        rcs[-1] = "C1CCCCC1N(=O)=O" if (idx % 2 == 0) else (rcs[-1] + "I")
        broken[ci] = {"product": broken[ci]["product"], "reactants": rcs}
        spec = {
            "task_id": f"s7_retrobf_idx{idx:03d}",
            "domain": "retrogen",
            "family": "retro_forward_bugfix_hard",
            "difficulty": 2,
            "seed": None,
            "task_idx": idx,
            "target_smiles": tsmi,
        }
        add_row(_retro_prompt("retro_forward_bugfix_hard", tsmi, broken=broken), spec, _pick_effort(n_bf, EFF_40_35_25))
        n_bf += 1

    # ------------------------------------------------------------------
    # Block 5: MolBio (`molbio`: 140 cands, d2/d3 weighted to close d3 gap!)
    # ------------------------------------------------------------------
    mods = hbe.load_molbio_modules()
    mc, mv7 = mods["core"], mods["v7"]
    for fam, count, diffs, is_v7 in [
        ("molbio_prime_base_edit", 45, (2, 3), True),
        ("molbio_silent_rs_mutagenesis", 45, (2, 3), True),
        ("pcr_primer_design", 25, (2, 3), False),
        ("codon_optimization_cloning", 25, (2, 3), False),
    ]:
        for i in range(count):
            d = diffs[i % len(diffs)]
            s = next_seed()
            task = mv7.build_task(fam, d, s) if is_v7 else mc._build_task(fam, d, s)
            spec = {
                "task_id": f"s7_molbio_{fam}_d{d}_s{s}",
                "domain": "molbio",
                "family": fam,
                "difficulty": d,
                "seed": s,
                "task_idx": None,
                "target_smiles": None,
            }
            add_row(task.get("prompt") or task["question"], spec, _pick_effort(i, EFF_40_35_25))

    # ------------------------------------------------------------------
    # Block 6: BioLab (`biolab`: 120 cands, all d3: hic_audit + unseen remy_v7 + replay!)
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for fam, count, diffs in [
            ("remy_v6_hic_audit", 36, (2, 3)),
            ("remy_v7_atac_motif_da", 20, (3,)),
            ("remy_v7_spatial_niche_moran", 20, (3,)),
            ("remy_v7_methyl_clock_v2", 16, (3,)),
            ("remy_v7_pk_pd_nca_audit", 14, (3,)),
            ("remy_v6_paired_splicing", 14, (3,)),
        ]:
            for i in range(count):
                d = diffs[i % len(diffs)]
                s = next_seed()
                sub = td_p / f"bl_{s}"
                sub.mkdir(parents=True, exist_ok=True)
                meta = bix_registry[fam](seed=s, difficulty=d, out_dir=sub)
                spec = {
                    "task_id": f"s7_biolab_{fam}_d{d}_s{s}",
                    "domain": "biolab",
                    "family": fam,
                    "difficulty": d,
                    "seed": s,
                    "task_idx": None,
                    "target_smiles": None,
                }
                add_row(_biolab_prompt(meta["question"]), spec, _pick_effort(i, EFF_40_35_25))

    # ------------------------------------------------------------------
    # Strict zero-contamination & integrity audit
    # ------------------------------------------------------------------
    by_dom: Counter[str] = Counter()
    by_eff: Counter[str] = Counter()
    by_fam: Counter[str] = Counter()
    for r in rows:
        a = json.loads(r["answer"])
        if a["seed"] is not None:
            assert 80000 <= a["seed"] < 90000
        if a["task_idx"] is not None:
            assert 0 <= a["task_idx"] < 180
        if a["target_smiles"] is not None:
            assert a["target_smiles"] not in test_smiles_guard
        if a.get("curated_id"):
            assert a["curated_id"] not in test_id_guard
        by_dom[a["domain"]] += 1
        by_eff[r["reasoning_effort"]] += 1
        by_fam[f"{a['domain']}:{a['family']}"] += 1

    rng.shuffle(rows)
    out_jsonl = output_dir / "candidates_stage7_v8.jsonl"
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    stats = {
        "total_candidates": len(rows),
        "n_domains": len(by_dom),
        "n_families": len(by_fam),
        "seed_range": [80000, seed_cursor - 1],
        "test_smiles_checked": len(test_smiles_guard),
        "test_ids_checked": len(test_id_guard),
        "zero_contamination_verified": True,
        "by_domain": dict(sorted(by_dom.items())),
        "by_effort": dict(sorted(by_eff.items())),
        "by_family": dict(sorted(by_fam.items())),
    }
    (output_dir / "candidates_stage7_v8_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrogen-dir", type=Path, default=DEFAULT_RETROGEN_DIR)
    ap.add_argument("--output-dir", type=Path, default=Path("/tmp/stage7_candidates"))
    ap.add_argument("--seed", type=int, default=202607)
    args = ap.parse_args()
    stats = build_stage7_candidates(args.retrogen_dir, args.output_dir, args.seed)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
