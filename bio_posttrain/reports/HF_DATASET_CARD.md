---
license: apache-2.0
tags:
  - white-circle-halo-competition
  - halo
  - biology
  - chemistry
  - retrosynthesis
  - tool-use
  - rl
  - sft
---

# Halo FT-Gemma Bio-Chem Post-Training Datasets & Calibrated RL Curriculums

> **Built for the White Circle Halo Competition (`ft-gemma` track) — used to post-train `google/gemma-4-26B-A4B-it` with Halo 1.3.0.**  
> **Writeup:** [`https://huggingface.co/spaces/hackhalogemmabio/bio-halo`](https://huggingface.co/spaces/hackhalogemmabio/bio-halo) · **Model:** [`hackhalogemmabio/bio-halo-gemma-4-26b-a4b`](https://huggingface.co/hackhalogemmabio/bio-halo-gemma-4-26b-a4b) · **Code:** [`https://github.com/codcordance/halo`](https://github.com/codcordance/halo)  
> **Team lead:** `@codcordance` (with `@ludocomito`, `@thecolorblue`, `@Just1777`).

This dataset repository holds the audited SFT trajectories, White-Circle-scored Offline-GRPO groups, and `pass@8`-calibrated multi-turn Online Env-GRPO curricula used to post-train `google/gemma-4-26B-A4B-it` with **Halo 1.3.0** into our final champion **`hackhalogemmabio/bio-halo-gemma-4-26b-a4b@stage7-step55`**.

## Contents

- **`curated_v3/` (`722 MB`):** Stage 1 Full-Param SFT trajectory dataset (`COMBINED_KICKSTART_SFT_TEAM_V3.jsonl`, `5,602` zero-contamination audited multi-turn tool-use episodes across BioLab, MolBio, RetroGen, and ChemOpt), Stage 3 RL pool (`BALANCED_RL_POOL_TEAM_V3.jsonl`), and White-Circle-scored Offline-GRPO dataset (`BIO_OFFLINE_GRPO_TEAM_V3_WC_BLENDED.jsonl`, `1,002` groups / `7,219` completions scored across 5 scientific-integrity policies).
- **`stage6_curriculum_v7/` (`3.4 MB`):** Stage 6 V7 Online Env-GRPO curriculum (`train_stage6_optA_326.jsonl`, `326` calibrated tasks + `eval_stratified_stage6.jsonl`, `27` internal eval tasks + `8,115` calibration rollouts).
- **`stage7_curriculum_v8/` (`1.1 MB`):** Final Stage 7 V8 multi-effort (`low` / `medium` / `high` thinking budgets) Online Env-GRPO curriculum (`train_stage7_v8.jsonl`, `458` empirically calibrated tasks + `eval_stage7_v8_stratified.jsonl`, `33` eval tasks across BioLab, MolBio, RetroGen, official-tool RetroEnv, LAB-Reasoning, and BixNotebook).
- **`stage7_calibration_*`, `stage7_candidates*` (`8.6 MB`):** Per-task multi-effort `pass@8` calibration logs and candidate pools used to filter Stage 7 tasks strictly into the high-signal GRPO learning band.
- **`stage4_curriculum_v4/`, `stage4_curriculum_v5/`, `stage4_opsd_v4*/` (`27 MB`):** Intermediate curriculum and OPSD ablation datasets (`4,353` verified examples).
- **`eval_sets/`, `hf_jobs_evals/`, `modal_evals/` (`2.9 MB`):** Held-out evaluation manifest (`heldout_manifest.py`) and logged multi-suite / OOD evaluation trajectories & summaries.
- **`oracles/` (`49 MB`):** 5-head MoLFormer-XL ADMET surrogate weights and Morgan-FP GBDT Oracle-B validators for ChemOpt.
- **`datasets/`, `curated_v2/`, `runs/` (`1.53 GB`):** Raw and intermediate calibration rollouts across all four bio-chem environments (`BioLab`, `MolBio`, `RetroGen`, `ChemOpt`).
- **`trajectories/` (`5.5 MB`):** Sanitized coding-agent session trajectories (`trajectories_remy_dec1_13.tar.gz`, `trajectories_thecolorblue.tar.gz`, audited with `0` secrets).

## Contamination Audit

All training splits were programmatically audited against:
1. Our 3-suite held-out evaluation manifest (`bio_posttrain/eval/heldout_manifest.py`, seed ranges `>=90000` / `>=91000` / `>=180` / `>=150`)
2. Official `LiteFold/RetroEnv-Curated` `test.jsonl` (`150` canonical target SMILES blacklisted)
3. External OOD benchmarks (`LAB-Bench` `1,460` questions, `BixBench` `205` questions)

Zero train/eval overlap (`0` collisions).

## Attribution & Third-Party Sources

Builds on `LiteFold/RetroEnv-Curated` (train split only), `AdithyaSK/RetroEnv-SFT` (`chemist/train.jsonl`), `ibm/MoLFormer-XL-both-10pct`, and TDC ADMET datasets via `scikit-fingerprints`. Teacher trajectories harvested with `google/gemma-4-26B-A4B-it` (Modal/OpenRouter) and `deepseek-ai/DeepSeek-V4-Pro-0813` (Nebius Token Factory).
