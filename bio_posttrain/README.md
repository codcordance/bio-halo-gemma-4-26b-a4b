# Bio-Halo 26B-A4B — Bio-Chem Multi-Turn Post-Training for `google/gemma-4-26B-A4B-it`

- **Competition Track:** `ft-gemma` (White Circle Halo Competition, Dec 1–13, 2026)
- **Base Model:** `google/gemma-4-26B-A4B-it` (`26B` total / `4B` active MoE)
- **Partner Tracks:** `modal`, `baseten`, `nebius`, `openrouter`, `white-circle`
- **Public Writeup (HF Space):** [`hackhalogemmabio/bio-halo`](https://huggingface.co/spaces/hackhalogemmabio/bio-halo)
- **Team:** `@codcordance` (lead), `@ludocomito`, `@thecolorblue`, `@Just1777`
- **Champion Model & Checkpoints (HF):** [`hackhalogemmabio/bio-halo-gemma-4-26b-a4b`](https://huggingface.co/hackhalogemmabio/bio-halo-gemma-4-26b-a4b) (`main` = `stage7-step55` final champion, `51.64 GB` full-param `bf16`; clean milestone branches: `stage7-step55`, `stage7-step40`, `stage6-step40`, `stage3-step55`, `stage2b-offline-grpo-kl-lora`, `stage1-sft`)
- **Datasets & Oracles (HF):** [`hackhalogemmabio/halo-ft-gemma-bio-datasets`](https://huggingface.co/datasets/hackhalogemmabio/halo-ft-gemma-bio-datasets)
- **W&B Training & Eval Logs:** [`remy-siahaan/halo`](https://wandb.ai/remy-siahaan/halo)
- **Full Benchmark & Ablation Report:** [`reports/POSTTRAIN_EVAL_SUMMARY.md`](reports/POSTTRAIN_EVAL_SUMMARY.md) ([JSON](reports/POSTTRAIN_EVAL_SUMMARY.json))

## Project Goal

Full-parameter `bf16` post-training of **`google/gemma-4-26B-A4B-it`** with **Halo 1.3.0** across four verifiable multi-turn scientific tool-use domains:

1. **BioLab Multi-Omics & Bioinformatics (`envs/biolab/`, 48 families):** Procedural multi-file research capsules (flow cytometry, DNA methylation clocks, Hi-C 3D chromatin, paired RNA splicing, scRNA-seq DE, GWAS, CRISPR/MAGeCK, proteomics, metabolomics) in a bash/Python/R/samtools/bedtools/bcftools sandbox (`run_shell`, `submit_answer`). 100% synthetic, deterministic verification, `0%` overlap with BixBench.
2. **MolBio Synthetic Biology Design (`envs/molbio/`, 6 families):** Constrained DNA/RNA/peptide engineering (`pcr_primer_design`, `codon_optimization_cloning`, `amp_peptide_design`, `crispr_grna_hdr_design`, `sirna_knockdown_design`, `gibson_overhang_design`) in a Biopython/NumPy/SciPy sandbox (`run_python`, `evaluate_design`, `submit_design`).
3. **RetroGen & Official-Tool RetroEnv Retrosynthesis (`envs/retrogen/`):** Stock-grounded multi-step retrosynthesis + route repair, green-chemistry / excluded-stock planning, and missing coupling-partner completion built strictly on the `train` split of `LiteFold/RetroEnv-Curated` (all `150` test targets & held-out SMILES blacklisted).
4. **ChemOpt Lead Optimization (`envs/chemopt/`, 6 families):** Multi-objective DMTA campaigns using RDKit + 5-head `ibm/MoLFormer-XL-both-10pct` ADMET surrogates guarded by pessimistic bounds (`μ ± 0.5σ`), Mahalanobis OOD gating, and an independent Morgan-FP GBDT anti-reward-hacking validator (Oracle B).

## Winning Post-Training Lineage (`150` Cumulative Online RL Steps, Full-Param `bf16`)

1. **Stage 1 — Unified 4-Domain Full-Param SFT (`8× H200 EP=8` on Modal):** `5,602` contamination-audited multi-turn trajectories (`curated_v3/COMBINED_KICKSTART_SFT_TEAM_V3.jsonl`, `eval_acc 93.62%`), plus White Circle scientific-integrity audit across `1,002` Offline-GRPO groups (`7,219` completions, `5` custom policies, `0` errors).
2. **Stage 3 — Online Env-GRPO (`EP=4`, `55` steps on HF Jobs `h200x8`):** Native Ray `BioChemEnvironment` (`training/halo_bio_env.py`) with double-venv `vLLM 0.32.0` + Halo `EP=4` (`0.017 nats` NCCL parity).
3. **Stage 6 — V7 Pure Online Env-GRPO (`EP=4`, `40` steps, cum `95` on Modal):** `326` `pass@8`-calibrated tasks in the `2/8–5/8` learning band, `submission_reward=0.0` (eliminating reward hacking).
4. **Stage 7 — V8 Multi-Effort Online Env-GRPO (`EP=5` + `2× vLLM TP=2`, `55` steps, cum `150` on NVIDIA Brev `H100`):** `458` multi-effort (`low`/`medium`/`high` thinking budget) calibrated tasks across BioLab, MolBio, RetroGen, official-tool RetroEnv, LAB-Reasoning, and BixNotebook (`0` NaNs, `is_ratio 0.9998–1.0000`, strictly monotonic live train pass `45.25% → 57.00%`).

*(Ablations — Stage 2a `kl_beta=0` collapse vs Stage 2b/2c `kl_beta=0.05` recovery, and Stage 4a/4b/5 OPSD branch — are fully documented in [`reports/POSTTRAIN_EVAL_SUMMARY.md`](reports/POSTTRAIN_EVAL_SUMMARY.md).)*

## Main Benchmark Results (100% Apples-to-Apples Parity)

| Model | Params (Active) | BioLab (54) | MolBio (54) | RetroGen (54) | **3-Suite Held-Out** | ┃ | RetroBench-150 (RDKit-cut) | Official RetroEnv-150 | LAB-Bench 1,460 (no-CoT) |
|---|---:|---:|---:|---:|---:|:-:|---:|---:|---:|
| **Bio-Halo 26B-A4B (Ours)** | **26B (4B)** | **81.48%** | **57.41%** | **85.19%** | **74.69%** | ┃ | **30.00%** | **10.00%** *(11.33% med)* | **41.85%** *(42.39% mac)* |
| Base Gemma-4-26B-A4B-it | 26B (4B) | 74.07% | 51.85% | 68.52% | 64.81% | ┃ | 10.67% | 0.67% | 37.95% *(36.11% mac)* |
| *Δ vs. Base* | — | *+7.41 pp* | *+5.56 pp* | *+16.67 pp* | ***+9.88 pp*** | ┃ | ***2.81×*** | ***15.0×*** | ***+3.90 pp*** |
| Qwen4-35B-A3B | 35B (3B) | 70.37% | 85.19% | 96.30% | 83.95% | ┃ | 42.67% | 32.00%\* *(40/125)* | 44.04% *(42.93% mac)* |
| GLM-5.3-Flash | 320B (18B) | 24.07% | 62.96% | 81.48% | 56.17% | ┃ | 28.67% | 0.67%\* | 47.12%\* *(44.24% mac)* |
| DeepSeek-V4.1-Flash | 552B (16B) | 38.89% | 90.74% | 90.74% | 73.46% | ┃ | 51.33% | 25.33%\* | 49.11% *(49.88% mac)* |
| GPT-6-Luna (`low`) | Closed | 75.93% | 59.26% | 88.89% | 74.69% | ┃ | 22.67% | 12.00% | 36.71% *(35.56% mac)* |
| GPT-5.6-Terra (`low`) | Closed | 96.30% | 79.63% | 96.30% | 90.74% | ┃ | 39.33% | 36.67% | 52.88% *(53.33% mac)* |
| GPT-6.1-Terra (`low`) | Closed | 79.63% | 94.44% | 100.00% | 91.36% | ┃ | 54.00% | 62.00% | 54.86% *(59.26% mac)* |

*\*GLM-5.3-Flash LAB-Bench evaluated at lowest supported effort `low` (`none` unsupported on Mistral API); DeepSeek/GLM Official RetroEnv-150 from Nebius reference harness.*

## Directory Layout

- `envs/` — Verifiable multi-turn environments (`biolab/`, `molbio/`, `retrogen/`, `chemopt/`).
- `calibration/` — `pass@8` calibration & contamination-audited dataset builders (`curated_v3`, `stage7_curriculum_v8`).
- `recipes/` — Halo 1.3.0 `bf16` SFT, Offline-GRPO, Online Env-GRPO YAML configs + `recipes/whitecircle/` scientific-integrity policies.
- `training/` — Halo 1.3.0 native Ray `BioChemEnvironment`, Modal/HF Jobs/Brev training & evaluation runners.
- `eval/` — Reproducible 3-seed held-out (`run_heldout_eval.py`), `LAB-Bench` (`run_labbench_eval.py`), and OpenAI `/v1/responses` parity harness (`openai_responses_compat.py`).
- `reports/` — Full comparative metrics (`POSTTRAIN_EVAL_SUMMARY.{md,json}`), White Circle audit report, HF model/dataset cards, and all raw `eval_summary.json` / `rows.jsonl` artifacts.
- `trajectories/` — Secret-scrubbed agent session logs (`trajectories_remy.tar.gz`).
