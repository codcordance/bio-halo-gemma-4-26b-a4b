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

# Bio-Halo Post-Training Datasets

> **Built for the White Circle Halo Competition (`ft-gemma` track), used to post-train `google/gemma-4-26B-A4B-it` with Halo 1.3.0.**  
> **Writeup:** [`https://huggingface.co/spaces/hackhalogemmabio/bio-halo`](https://huggingface.co/spaces/hackhalogemmabio/bio-halo) · **Model:** [`hackhalogemmabio/bio-halo-gemma-4-26b-a4b`](https://huggingface.co/hackhalogemmabio/bio-halo-gemma-4-26b-a4b) · **Code:** [`https://github.com/codcordance/halo`](https://github.com/codcordance/halo)  
> **Team lead:** `@codcordance` (with `@ludocomito`, `@thecolorblue`, `@Just1777`).

Training datasets, `pass@8`-calibrated online GRPO curricula, White Circle integrity-scored offline GRPO groups, evaluation sets, ADMET oracles, and sanitized coding-agent trajectories for **Bio-Halo 26B-A4B** (`hackhalogemmabio/bio-halo-gemma-4-26b-a4b`).

## Contents

- **`curated_v3/` (`722 MB`):** Phase 1 SFT traces (`COMBINED_KICKSTART_SFT_TEAM_V3.jsonl`, `5,602` multi-turn episodes across BioLab, MolBio, RetroGen, and ChemOpt), Phase 3 RL pool (`BALANCED_RL_POOL_TEAM_V3.jsonl`), and White Circle-scored offline GRPO groups (`BIO_OFFLINE_GRPO_TEAM_V3_WC_BLENDED.jsonl`, `1,002` groups / `7,219` completions across 5 policies).
- **`stage6_curriculum_v7/` (`3.4 MB`):** Phase 6 online GRPO curriculum (`train_stage6_optA_326.jsonl`, `326` tasks + `eval_stratified_stage6.jsonl`, `36` internal eval tasks + `8,115` calibration rollouts).
- **`stage7_curriculum_v8/` (`1.1 MB`):** Phase 7 multi-effort (`low` / `medium` / `high`) online GRPO curriculum (`train_stage7_v8.jsonl`, `458` tasks + `eval_stage7_v8_stratified.jsonl`, `33` internal eval tasks across BioLab, MolBio, RetroGen, RetroEnv, LAB-Reasoning, and BixNotebook).
- **`stage7_calibration_*`, `stage7_candidates*` (`8.6 MB`):** Multi-effort `pass@8` calibration logs and candidate pools for Phase 7.
- **`stage4_curriculum_v4/`, `stage4_curriculum_v5/`, `stage4_opsd_v4*/` (`27 MB`):** Intermediate curricula and OPSD ablation datasets (`4,353` examples).
- **`eval_sets/`, `hf_jobs_evals/`, `modal_evals/` (`2.9 MB`):** Held-out evaluation manifest (`heldout_manifest.py`) and logged multi-suite / external evaluation outputs.
- **`oracles/` (`49 MB`):** 5-head MoLFormer-XL ADMET surrogate weights and Morgan-FP GBDT Oracle-B validators for ChemOpt.
- **`datasets/`, `curated_v2/`, `runs/` (`1.53 GB`):** Raw and intermediate calibration rollouts across BioLab, MolBio, RetroGen, and ChemOpt.
- **`trajectories/` (`7.3 MB`):** Three secret-scrubbed coding-agent trajectory archives (`trajectories_remy_dec1_13.tar.gz` covering Dec 1–14 Antigravity + subagents, `trajectories_codex_astra.tar.gz` covering Codex CLI Astra Dec 13–14, and `trajectories_thecolorblue.tar.gz` covering 9 Codex sessions).

## Contamination Checks

Training splits were checked against:
1. Reserved held-out seed ranges in `bio_posttrain/eval/heldout_manifest.py` (`0` hits across `2,086` audited rows).
2. All `150` canonical test target SMILES from `LiteFold/RetroEnv-Curated` `test.jsonl`.
3. External benchmarks (`LAB-Bench`, `BixBench`).

## Third-Party Sources & License

Original synthetic tasks, rollouts, and curricula are released under **Apache-2.0**. Reused upstream datasets and models retain their original licenses: `LiteFold/RetroEnv-Curated` (train split only), `AdithyaSK/RetroEnv-SFT` (`chemist/train.jsonl`), `ibm/MoLFormer-XL-both-10pct`, and TDC ADMET datasets via `scikit-fingerprints`. Teacher traces were generated using `google/gemma-4-26B-A4B-it` (Modal, OpenRouter) and `deepseek-ai/DeepSeek-V4-Pro-0813` (Nebius Token Factory).
