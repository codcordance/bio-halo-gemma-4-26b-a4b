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

- **`curated_v3/` (`0.72 GB`):** Stage 1 Full-Param SFT trajectory dataset (`5,602` zero-contamination audited multi-turn tool-use episodes across BioLab, MolBio, RetroGen, and ChemOpt) and White-Circle-scored Offline-GRPO dataset (`1,002` groups / `7,219` completions scored across 5 scientific-integrity policies).
- **`stage7_curriculum_v8/`:** Final Stage 7 V8 multi-effort (`low` / `medium` / `high` thinking budgets) Online Env-GRPO curriculum (`458` empirically calibrated tasks in the `2/8–5/8` pass-rate band across BioLab, MolBio, RetroGen, official-tool RetroEnv, LAB-Reasoning, and BixNotebook).
- **`stage7_calibration_v8/`, `stage7_calibration_v81/`, `stage7_candidates*/`:** Per-task `pass@8` calibration logs used to filter tasks strictly into the high-signal GRPO learning band.
- **`stage4_curriculum_v4/`, `stage4_curriculum_v5/`, `stage4_opsd_v4*/`:** Intermediate curriculum and OPSD ablation datasets.
- **`oracles/` (`0.05 GB`):** 5-head MoLFormer-XL ADMET surrogate weights and Morgan-FP GBDT Oracle-B validators for ChemOpt.

## Contamination Audit

All training splits were programmatically audited against:
1. Our 3-suite held-out evaluation manifest (`bio_posttrain/eval/heldout_manifest.py`, seed ranges `>=90000` / `>=91000` / `>=180` / `>=150`)
2. Official `LiteFold/RetroEnv-Curated` `test.jsonl` (`150` canonical target SMILES blacklisted)
3. External OOD benchmarks (`LAB-Bench` `1,460` questions, `BixBench` `205` questions)

Zero train/eval overlap (`0` collisions).

## Attribution & Third-Party Sources

Builds on `LiteFold/RetroEnv-Curated` (train split only), `AdithyaSK/RetroEnv-SFT` (`chemist/train.jsonl`), `ibm/MoLFormer-XL-both-10pct`, and TDC ADMET datasets via `scikit-fingerprints`. Teacher trajectories harvested with `google/gemma-4-26B-A4B-it` (Modal/OpenRouter) and `deepseek-ai/DeepSeek-V4-Pro-0813` (Nebius Token Factory).
