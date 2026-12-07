#!/usr/bin/env python3
"""Canonical strictly held-out evaluation manifest and zero-contamination auditor.

Every task in this manifest is drawn strictly from the reserved evaluation ranges in
`bio_posttrain/AGENTS.md` (NEVER used in SFT or GRPO training):
  - BioLab / MolBio: seed >= 90000
  - ChemOpt:         lead_offset >= 150
  - RetroGen:        task_offset >= 180
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = REPO_ROOT / "bio_posttrain" / "reports"

RESERVED_BIOLAB_MOLBIO_SEED_MIN = 90000
RESERVED_CHEMOPT_LEAD_MIN = 150
RESERVED_RETROGEN_TASK_MIN = 180

DEFAULT_EVAL_SEEDS = (42, 43, 44)


@dataclass(frozen=True)
class HeldOutTaskSpec:
    task_id: str
    suite: str
    family: str
    difficulty: int
    index: int  # seed for biolab/molbio, task_idx for retrogen, lead_idx for chemopt
    local_runnable: bool = False


def build_heldout_manifest() -> list[HeldOutTaskSpec]:
    """Return the fixed 72-task held-out evaluation split (18 tasks per suite across all 4 suites)."""
    specs: list[HeldOutTaskSpec] = []

    # 1. BioLab (18 tasks, seeds 90000..90017; pure-stdlib families calibrated in the 13-75% band,
    #    100% runnable locally in the Halo Docker image & on Modal; excludes 94-100% ceiling v7 families)
    biolab_families = [
        ("remy_v5_flow_audit", 3, 4, True),
        ("remy_v5_methyl_audit", 3, 4, True),
        ("remy_v6_paired_splicing", 3, 3, True),
        ("remy_v6_hic_audit", 2, 3, True),
        ("remy_v7_scrna_de_audit", 3, 4, True),
    ]
    seed = RESERVED_BIOLAB_MOLBIO_SEED_MIN
    for family, diff, count, is_local in biolab_families:
        for _ in range(count):
            specs.append(
                HeldOutTaskSpec(
                    task_id=f"eval_only_{family}_d{diff}_s{seed}",
                    suite="biolab",
                    family=family,
                    difficulty=diff,
                    index=seed,
                    local_runnable=is_local,
                )
            )
            seed += 1

    # 2. MolBio (18 tasks, seeds 91000..91017; calibrated 18-50% base dynamic range on Modal)
    molbio_families = [
        ("gibson_four_fragment_remy_v3", 2, 3),
        ("multiplex_pcr_remy_v5", 3, 3),
        ("codon_optimization_cloning", 3, 3),
        ("gibson_overhang_design", 2, 3),
        ("amp_peptide_design", 1, 3),
        ("crispr_grna_hdr_design", 1, 3),
    ]
    seed = RESERVED_BIOLAB_MOLBIO_SEED_MIN + 1000
    for family, diff, count in molbio_families:
        for _ in range(count):
            specs.append(
                HeldOutTaskSpec(
                    task_id=f"eval_only_{family}_d{diff}_s{seed}",
                    suite="molbio",
                    family=family,
                    difficulty=diff,
                    index=seed,
                    local_runnable=False,
                )
            )
            seed += 1

    # 3. RetroGen (18 tasks, task_offset 180..197; RDKit on Modal, calibrated across Ludo's hardened suite)
    retrogen_families = [
        ("retro_green_constrained", 3, 4),
        ("retro_partner_blind_hard", 3, 4),
        ("retro_green_multi_excl_hard", 1, 4),
        ("retro_reagent_partner", 3, 3),
        ("retro_route_repair", 2, 3),
    ]
    task_idx = RESERVED_RETROGEN_TASK_MIN
    for family, diff, count in retrogen_families:
        for _ in range(count):
            specs.append(
                HeldOutTaskSpec(
                    task_id=f"eval_only_{family}_{task_idx:04d}_d{diff}",
                    suite="retrogen",
                    family=family,
                    difficulty=diff,
                    index=task_idx,
                    local_runnable=False,
                )
            )
            task_idx += 1

    # 4. ChemOpt (18 tasks, lead_offset 150..167; strictly Brad's 3 Oracle-B-validated families on Modal)
    chemopt_families = [
        ("detox_ames_cyp3a4", 1, 3),
        ("detox_ames_cyp3a4", 2, 3),
        ("leadopt_herg_sol", 3, 3),
        ("leadopt_herg_sol", 4, 3),
        ("metab_shield_scaffoldhop", 2, 3),
        ("metab_shield_scaffoldhop", 3, 3),
    ]
    lead_idx = RESERVED_CHEMOPT_LEAD_MIN
    for family, diff, count in chemopt_families:
        for _ in range(count):
            specs.append(
                HeldOutTaskSpec(
                    task_id=f"eval_only_{family}_lead{lead_idx:03d}_d{diff}",
                    suite="chemopt",
                    family=family,
                    difficulty=diff,
                    index=lead_idx,
                    local_runnable=False,
                )
            )
            lead_idx += 1

    return specs


def verify_zero_contamination(
    specs: list[HeldOutTaskSpec],
    extra_train_files: list[Path] | None = None,
) -> dict[str, Any]:
    """Verify every held-out spec is inside reserved eval ranges and disjoint from training manifests."""
    violations: list[str] = []
    eval_task_ids = {s.task_id for s in specs}

    for s in specs:
        if s.suite in ("biolab", "molbio") and s.index < RESERVED_BIOLAB_MOLBIO_SEED_MIN:
            violations.append(f"{s.task_id}: seed {s.index} < {RESERVED_BIOLAB_MOLBIO_SEED_MIN}")
        elif s.suite == "chemopt" and s.index < RESERVED_CHEMOPT_LEAD_MIN:
            violations.append(f"{s.task_id}: lead_idx {s.index} < {RESERVED_CHEMOPT_LEAD_MIN}")
        elif s.suite == "retrogen" and s.index < RESERVED_RETROGEN_TASK_MIN:
            violations.append(f"{s.task_id}: task_idx {s.index} < {RESERVED_RETROGEN_TASK_MIN}")

    train_files: list[Path] = []
    for name in (
        "BALANCED_RL_POOL_TEAM_V3.jsonl",
        "BALANCED_RL_POOL_V2.jsonl",
        "BALANCED_RL_POOL_MODAL_HALO_ONLY_V2.jsonl",
        "CALIBRATED_100_AT_50PCT_ENVS.jsonl",
        "CALIBRATED_25_75_ENVS.jsonl",
    ):
        p = REPORTS_DIR / name
        if p.is_file():
            train_files.append(p)
    if extra_train_files:
        train_files.extend(p for p in extra_train_files if p.is_file())

    checked_rows = 0
    seed_re = re.compile(r"(?:_s|seed[_=])(\d+)")
    lead_re = re.compile(r"(?:lead[_-]?|_l)(\d+)")
    task_re = re.compile(r"_(\d{3,5})_d\d")
    for tf in train_files:
        with tf.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                checked_rows += 1
                row = json.loads(line)
                tid = str(row.get("task_id") or "")
                suite = str(row.get("env_suite") or "").lower()
                if tid in eval_task_ids or "eval_only" in tid.lower():
                    violations.append(f"exact task_id overlap in {tf.name}: {tid}")
                seed = row.get("seed")
                if isinstance(seed, int) and seed >= RESERVED_BIOLAB_MOLBIO_SEED_MIN:
                    violations.append(f"reserved eval seed {seed} leaked into {tf.name}: {tid}")
                m = seed_re.search(tid)
                if m and int(m.group(1)) >= RESERVED_BIOLAB_MOLBIO_SEED_MIN:
                    violations.append(f"reserved eval seed in task_id leaked into {tf.name}: {tid}")
                lead_idx = row.get("lead_idx")
                if isinstance(lead_idx, int) and lead_idx >= RESERVED_CHEMOPT_LEAD_MIN:
                    violations.append(f"reserved eval lead_idx {lead_idx} leaked into {tf.name}: {tid}")
                if "chemopt" in suite or "metabo" in suite:
                    ml = lead_re.search(tid.lower())
                    if ml and int(ml.group(1)) >= RESERVED_CHEMOPT_LEAD_MIN:
                        violations.append(f"reserved eval lead_idx in task_id leaked into {tf.name}: {tid}")
                task_idx = row.get("task_idx")
                if isinstance(task_idx, int) and task_idx >= RESERVED_RETROGEN_TASK_MIN:
                    violations.append(f"reserved eval task_idx {task_idx} leaked into {tf.name}: {tid}")
                if "retro" in suite:
                    mt = task_re.search(tid)
                    if mt and int(mt.group(1)) >= RESERVED_RETROGEN_TASK_MIN:
                        violations.append(f"reserved eval task_idx in task_id leaked into {tf.name}: {tid}")

    return {
        "ok": len(violations) == 0,
        "heldout_tasks": len(specs),
        "train_files_checked": [str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p) for p in train_files],
        "train_rows_checked": checked_rows,
        "violations": violations,
    }


def main() -> None:
    specs = build_heldout_manifest()
    audit = verify_zero_contamination(specs)
    print(json.dumps({"audit": audit, "sample_tasks": [asdict(s) for s in specs[:4]]}, indent=2))
    if not audit["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
