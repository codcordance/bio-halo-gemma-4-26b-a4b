# Bio-Halo 26B-A4B — Biology Post-Training for `google/gemma-4-26B-A4B-it`

- **Track:** `ft-gemma` (White Circle Halo Competition, Dec 1–13, 2026)
- **Base Model:** `google/gemma-4-26B-A4B-it` (`26B` total / `4B` active parameters)
- **Partner Tracks:** `modal`, `baseten`, `nebius`, `openrouter`, `white-circle`
- **Team lead:** `@codcordance` (with `@ludocomito`, `@thecolorblue`, `@Just1777`)
- **Writeup (HF Space):** [`https://huggingface.co/spaces/hackhalogemmabio/bio-halo`](https://huggingface.co/spaces/hackhalogemmabio/bio-halo)
- **Model & Checkpoints (HF):** [`hackhalogemmabio/bio-halo-gemma-4-26b-a4b`](https://huggingface.co/hackhalogemmabio/bio-halo-gemma-4-26b-a4b) (`main` = `stage7-step55`, `51.64 GB` `bf16`; branches: `stage7-step55`, `stage7-step40`, `stage6-step40`, `stage3-step55`, `stage1-sft`, and separate ablation `stage2b-offline-grpo-kl-lora`)
- **Datasets & Oracles (HF):** [`hackhalogemmabio/halo-ft-gemma-bio-datasets`](https://huggingface.co/datasets/hackhalogemmabio/halo-ft-gemma-bio-datasets)
- **W&B Logs:** [`remy-siahaan/halo`](https://wandb.ai/remy-siahaan/halo)

## Overview

Full-parameter `bf16` post-training of **`google/gemma-4-26B-A4B-it`** with **Halo 1.3.0** across four verifiable multi-turn biology and chemistry environments:

1. **BioLab (`envs/biolab/`, 48 families):** Multi-file bioinformatics capsules (flow cytometry, DNA methylation, Hi-C chromatin, paired splicing, scRNA-seq DE, GWAS, CRISPR, proteomics, metabolomics) in a bash/Python/R sandbox (`run_shell`, `submit_answer`). Synthetic data with deterministic verification.
2. **MolBio (`envs/molbio/`, 6 families):** Multi-constraint DNA, RNA, and peptide design (`pcr_primer_design`, `codon_optimization_cloning`, `amp_peptide_design`, `crispr_grna_hdr_design`, `sirna_knockdown_design`, `gibson_overhang_design`) in a Biopython/NumPy/SciPy sandbox (`run_python`, `evaluate_design`, `submit_design`).
3. **RetroGen & RetroEnv (`envs/retrogen/`):** Multi-step retrosynthesis, route repair, excluded-stock planning, and missing-partner completion built on the `train` split of `LiteFold/RetroEnv-Curated` (all `150` test targets excluded).
4. **ChemOpt (`envs/chemopt/`, 6 families):** Multi-objective lead optimization using RDKit and 5-head `ibm/MoLFormer-XL-both-10pct` ADMET surrogates with Morgan-FP GBDT validation (Oracle B). Used in SFT data; omitted from online RL.

## Training Lineage (`150` Cumulative Online RL Steps, Full-Param `bf16`)

1. **Phase 1 — SFT (`8× H200 EP=8`, Modal):** `5,602` multi-turn traces (`curated_v3/COMBINED_KICKSTART_SFT_TEAM_V3.jsonl`, 2 epochs / 138 steps, `eval_acc 93.62%`).
2. **Phase 3 — Online Env-GRPO (`EP=4`, 55 steps, HF Jobs `h200x8`):** Ray `BioChemEnvironment` (`training/halo_bio_env.py`) with `vLLM 0.32.0` + Halo `EP=4` (`636` train / `36` eval tasks).
3. **Phase 6 — Recalibrated Online Env-GRPO (`EP=4`, 40 steps, cum `95`, Modal):** `326` tasks recalibrated on the Phase 3 checkpoint (`submission_reward=0.0`).
4. **Phase 7 — Multi-Effort Online Env-GRPO (`DP=5 FSDP2 ZeRO-3, EP=1` + `1× vLLM TP=2`, 55 steps, cum `150`, NVIDIA Brev `7× H100`):** `491` rows (`test_size=0.067`, calibrated across `low`, `medium`, and `high` reasoning efforts, `0` NaNs, 10-step block train pass `45.25% → 57.00%`).

*(Discarded branches — Phase 2 offline GRPO with White Circle integrity scoring, and Phases 4–5 OPSD + RL — are documented in the writeup and [`reports/POSTTRAIN_EVAL_SUMMARY.md`](reports/POSTTRAIN_EVAL_SUMMARY.md).)*

## Benchmark Results

### Held-out Suites (`20` turns, `max_tokens=8192`, `3` seeds, `low` effort)

| Model | Params (Active) | BioLab (54) | MolBio (54) | RetroGen (54) | Combined (162) |
|---|---:|---:|---:|---:|---:|
| **Bio-Halo 26B-A4B** | **26B (4B)** | **81.48%** | **57.41%** | **85.19%** | **74.69%** |
| Base Gemma-4-26B-A4B-it | 26B (4B) | 74.07% | 51.85% | 68.52% | 64.81% |
| GPT-6-Luna | Closed | 75.93% | 59.26% | 88.89% | 74.69% |
| DeepSeek-V4.1-Flash | 552B (16B) | 38.89% | 90.74% | 90.74% | 73.46% |
| GLM-5.3-Flash | 320B (18B) | 24.07% | 62.96% | 81.48% | 56.17% |
| Mistral Small 4\* | 119B (6B) | 42.59% | 18.52% | 5.56% | 22.22% |
| Qwen4-35B-A3B | 35B (3B) | 70.37% | 85.19% | 96.30% | 83.95% |
| GPT-5.6-Terra | Closed | 96.30% | 79.63% | 96.30% | 90.74% |
| GPT-6.1-Terra | Closed | 79.63% | 94.44% | 100.00% | 91.36% |

### External Benchmarks

| Model | Params (Active) | RetroBench-150 (25t, low) | Official RetroEnv-150 (30t, low) | LAB-Bench 1,460 (no-CoT, overall / macro) |
|---|---:|---:|---:|---:|
| **Bio-Halo 26B-A4B** | **26B (4B)** | **30.00%** | **10.00%** *(11.33% med)* | **41.85% / 42.39%** |
| Base Gemma-4-26B-A4B-it | 26B (4B) | 10.67% | 0.67% | 37.95% / 36.11% |
| GPT-6-Luna | Closed | 22.67% | 12.00% | 36.71% / 35.56% |
| DeepSeek-V4.1-Flash | 552B (16B) | 51.33% | 25.33%† | 49.11% / 49.88% |
| GLM-5.3-Flash | 320B (18B) | 28.67% | 0.67%† | 47.12%‡ / 44.24%‡ |
| Mistral Small 4 | 119B (6B) | — | — | 41.85% / 39.44% |
| Qwen4-35B-A3B | 35B (3B) | 42.67% | 32.00%§ *(40/125)* | 44.04% / 42.93% |
| GPT-5.6-Terra | Closed | 39.33% | 36.67% | 52.88% / 53.33% |
| GPT-6.1-Terra | Closed | 54.00% | 62.00% | 54.86% / 59.26% |

*\*Mistral Small 4 used reasoning off. †DeepSeek-V4.1-Flash and GLM-5.3-Flash used 16 turns on RetroEnv. ‡GLM-5.3-Flash used low effort on LAB-Bench. §Qwen4-35B-A3B completed 40/125 targets before the 45-minute job limit.*

## Directory Layout

- `envs/` — Verifiable multi-turn environments (`biolab/`, `molbio/`, `retrogen/`, `chemopt/`).
- `calibration/` — `pass@8` calibration and dataset curation scripts.
- `recipes/` — Halo 1.3.0 `bf16` SFT, Offline-GRPO, and Online Env-GRPO YAML configs + `recipes/whitecircle/` policies.
- `training/` — Ray `BioChemEnvironment` and Modal / HF Jobs / NVIDIA Brev training scripts ([`training/README.md`](training/README.md)).
- `eval/` — 3-seed held-out runner (`run_heldout_eval.py`), `LAB-Bench` runner (`run_labbench_eval.py`), and external API adapters ([`eval/README.md`](eval/README.md)).
- `reports/` — Summary tables, White Circle audit reports, HF cards, and per-run `eval_summary.json` / `rows.jsonl` outputs.
- `trajectories/` — Secret-scrubbed agent session logs (`trajectories_remy.tar.gz`).
