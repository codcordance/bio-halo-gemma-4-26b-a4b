# Verifiable Multi-Turn Bio-Chem Environments (`bio_posttrain/envs/`)

All four environment suites are deterministic, programmatic, multi-turn tool-use sandboxes designed for **Halo 1.3.0** (`bf16`, `gemma4-reasoning-effort.jinja`) with strict zero-contamination separation between training pools and held-out/OOD benchmarks (`0` collisions audited by `bio_posttrain/eval/heldout_manifest.py`).

## Suite Overview & Tool Interfaces

| Suite | Directory | Sandbox & Tools | Verification | Held-Out Disjoint Seed / Index Range |
|---|---|---|---|---|
| **BioLab** | `envs/biolab/` | Bash + Python/R/`samtools`/`bedtools`/`bcftools` (`run_shell`, `submit_answer`) | Deterministic multi-metric scientific capsule grading | `seed >= 90000` (`18` tasks × `3` seeds = `54` eps) |
| **MolBio** | `envs/molbio/` | Python + Biopython/NumPy/SciPy (`run_python`, `evaluate_design`, `submit_design`) | Deterministic biophysical / thermodynamic / sequence constraints | `seed >= 91000` (`18` tasks × `3` seeds = `54` eps) |
| **RetroGen & RetroEnv** | `envs/retrogen/` | 5-tool RDKit workbench (`inspect_molecule`, `check_stock`, `search_disconnections`, `validate_disconnection`, `emit_route`) & official 4-tool `09-retroenv` verifier | Exact PaRoutes stock grounding + SMARTS/reaction validity + atom economy | `task_idx >= 180` (`18` tasks × `3` seeds = `54` eps) + all `150` `LiteFold/RetroEnv-Curated` test SMILES blacklisted |
| **ChemOpt** | `envs/chemopt/` | RDKit + 5-head `ibm/MoLFormer-XL-both-10pct` ADMET surrogates + Mahalanobis OOD gate + Morgan-FP GBDT Oracle-B | Pessimistic ensemble bounds (`μ ± 0.5σ`) + Oracle-B anti-reward-hacking check | `lead_idx >= 150` (`18` tasks × `3` seeds = `54` eps) |

## Environment Evolution by Training Round

| Round | New Environment Modules Introduced | Calibration & Pool Construction |
|---|---|---|
| **Stage 1 (SFT) & Stage 2 (Offline-GRPO)** | `biolab/biolab_broad_part{1,2}.py`, `biolab_hard_capsules.py`, `biolab_hard_v{2,3}.py`, `biolab_open_v4.py`, `biolab_remy_v{5,6,7}.py`; `molbio/molbio_design*_modal.py`, `molbio_remy_v{3,4,5,6}.py`; `retrogen/retrogen_modal.py`, `retrogen_ludo_hardened.py`; `chemopt/chemopt_molformer_v2_modal.py`, `chemopt_leadpool_v3_modal.py` | `2,173` tasks `pass@8`-calibrated on Base `gemma-4-26B-A4B-it` → `curated_v3` (`5,602` SFT traces + `1,002` White-Circle-scored Offline-GRPO groups) |
| **Stage 3 (Online Env-GRPO, steps 1–55)** | Native Ray `BioChemEnvironment` (`training/halo_bio_env.py`) wrapping BioLab + MolBio + RetroGen for live on-policy rollouts | `BALANCED_RL_POOL_TEAM_V3.jsonl` (`763` calibrated tasks in the `2/8–6/8` pass-rate band) |
| **Stage 4–5 (OPSD & V6 Ablation)** | `biolab/biolab_bix_messy_v{8,9}.py`, `biolab_bix_hard_v10.py`, `biolab_bix_r_v11.py`; `molbio/lab_reasoning_env.py`, `lab_reasoning_v{2,3}.py`, `molbio_v7_stage5.py` | Expanded messy multi-file bioinformatics & protocol reasoning curricula (`stage4_curriculum_v{4,5}`) |
| **Stage 6 (V7 Pure Online RL, cum steps 56–95)** | `biolab/biolab_bix_v12_stage6.py` + hardened `submission_reward=0.0` (accuracy-only reward, eliminating submission-bonus reward hacking) | `326` tasks re-calibrated on `stage3-step55` strictly in the `2/8–5/8` learning band (`calibration/calibrate_stage6_pertask_modal.py`) |
| **Stage 7 (V8 Multi-Effort Online RL, cum steps 96–150)** | `biolab/biolab_bix_v13_stage7.py`, `biolab_bix_v14_hard_bixbench.py`, `molbio/lab_reasoning_v4_seq_cloning.py`, official-tool `RetroEnv` (`train` split only) | `458` multi-effort (`low`/`medium`/`high` thinking budget) tasks re-calibrated on `stage6-step40` (`training/hf_jobs/calibrate_stage7_hf_local.py`, `training/build_stage7_v8_dataset.py`) |

## Zero-Contamination Verification

Run the built-in self-test and contamination audit from the repo root (token-free, `<5s`):

```bash
python3 bio_posttrain/eval/run_heldout_eval.py --backend selftest --output-dir /tmp/halo_selftest
```
