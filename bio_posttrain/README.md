# Bio-Chem Multi-Turn Post-Training for `google/gemma-4-26B-A4B-it`

- **Competition Track:** `ft-gemma` (White Circle Halo Competition, Dec 1–10, 2026)
- **Base Model:** `google/gemma-4-26B-A4B-it`
- **Partner Tracks:** `modal`, `nebius`, `openrouter`, `white-circle`
- **Team:** `@codcordance` (lead), `@thecolorblue`, `@ludocomito`
- **Datasets & Oracles (HF):** [`hackhalogemmabio/halo-ft-gemma-bio-datasets`](https://huggingface.co/datasets/hackhalogemmabio/halo-ft-gemma-bio-datasets) *(private during development; public before cutoff)*
- **Checkpoint Repos (HF):** [`hackhalogemmabio/gemma-4-26b-a4b-bio-halo`](https://huggingface.co/hackhalogemmabio/gemma-4-26b-a4b-bio-halo) (`main` = Stage 1 SFT `bf16`, `stage2b-offline-grpo-kl-lora` = Stage 2b KL Offline-GRPO LoRA) · [`Codcordance/gemma-4-26b-a4b-bio-halo-stage3`](https://huggingface.co/Codcordance/gemma-4-26b-a4b-bio-halo-stage3) (`e7460cd2b2` = Stage 3 Online Env-GRPO Full-Param `EP=4` `checkpoint-10`; *private during development, public before cutoff*)
- **W&B Training & Eval Logs:** [`remy-siahaan/halo`](https://wandb.ai/remy-siahaan/halo) (Base, Stage 1 SFT, Stage 2a `kl=0` ablation, Stage 2b KL LoRA, Stage 2c KL Full-Param EP=8, **Stage 3 Online Env-GRPO EP=4 `0659c1ad`**)
- **Full Comparative Report:** [`reports/POSTTRAIN_EVAL_SUMMARY.md`](reports/POSTTRAIN_EVAL_SUMMARY.md) ([JSON](reports/POSTTRAIN_EVAL_SUMMARY.json))

## Project Goal

Post-train **`google/gemma-4-26B-A4B-it`** with **Halo 1.3.0** to substantially improve multi-turn tool-use reasoning across verifiable computational biology and chemistry tasks spanning four complementary domains:

1. **Generalist Multi-Omics & Bioinformatics Analysis (`envs/biolab/`, 48 families):** Procedural multi-file research capsules covering genomics/VCF, GWAS fine-mapping, 10x scRNA-seq, single-cell pseudotime, batch-confounded RNA-seq DE, phylogenetics & molecular clocks, viral recombination, CRISPR/MAGeCK & dual-sgRNA synthetic lethality, proteomics & phosphoproteomics KSEA, LC-MS metabolomics, DNA methylation clocks, and microbiome analysis. Agents operate inside a bash/Python/R/samtools/bedtools/bcftools workspace (`run_shell`, `submit_answer`). 100% synthetic, deterministic verification, 0% overlap with BixBench.
2. **Organic Retrosynthesis & Route Generalizations (`envs/retrogen/`, 5 families):** Multi-step stock-grounded retrosynthesis (`retro_curriculum_1step`, `retro_curriculum_2step`) plus three original generalizations: broken-route diagnosis & repair (`retro_route_repair`), green-chemistry / excluded-stock constrained planning (`retro_green_constrained`), and missing coupling-partner completion (`retro_reagent_partner`). Agents interact with a 5-tool RDKit workbench (`inspect_molecule`, `check_stock`, `search_disconnections`, `validate_disconnection`, `emit_route`). Built strictly on the `train` split of `LiteFold/RetroEnv-Curated` with programmatic zero-contamination filtering against all `test` & `heldout` IDs and canonical SMILES.
3. **Medicinal Chemistry Small-Molecule Lead Optimization (`envs/chemopt/`, 6 families):** Iterative multi-objective DMTA campaigns (`leadopt_herg_sol`, `cns_bbb_safety`, `detox_ames_cyp3a4`, `metab_shield_scaffoldhop`, `pareto_tri_admet`, `cns_herg_bbb`) using RDKit + 5-head MLP ensembles over `ibm/MoLFormer-XL-both-10pct` trained on official TDC scaffold splits, guarded by pessimistic ensemble bounds (`μ ± 0.5σ`), Mahalanobis OOD gating (`z ≤ 3.5`), and an independent Morgan-FP GBDT anti-reward-hacking validator (Oracle B: 79.9% agreement across 428 winning submissions).
4. **Molecular & Synthetic Biology Sequence Design (`envs/molbio/`, 6 families):** Constrained DNA/RNA/peptide engineering (`pcr_primer_design`, `codon_optimization_cloning`, `amp_peptide_design`, `crispr_grna_hdr_design`, `sirna_knockdown_design`, `gibson_overhang_design`) inside a Biopython/NumPy/SciPy Python sandbox (`run_python`, 4-call `evaluate_design`, `submit_design`). 100% synthetic, deterministic biophysical verification.

## Methodology & Training Pipeline

1. **Difficulty-Calibrated Multi-Turn Environments:** Rather than training on uncalibrated tasks where Gemma 4 gets 0% or 100% (zero GRPO gradient signal), we calibrate individual tasks at `pass@8` on **`google/gemma-4-26b-a4b-it`** using Halo 1.3.0's exact `gemma4-reasoning-effort.jinja` chat template and `gemma4` tool/reasoning parsers, targeting the **~50% (`3/8–5/8`)** core and **`25%–75%` (`2/8–6/8`)** GRPO band.
2. **Multi-Platform Calibration & Trajectory Harvesting (Strict Cost-Priority Order):**
   - **1. OpenRouter (USE FIRST until credits are exhausted):** Cheapest turnkey `pass@8` calibration for `google/gemma-4-26b-a4b-it` (`~$0.097/1M` tokens measured across 62.9M tokens), preserving Modal GPU credits for Halo training!
   - **2. Nebius Token Factory (USE IN PARALLEL for Teacher Traces):** High-accuracy teacher rollouts (`deepseek-ai/DeepSeek-V4-Pro-0813`, 528 verified winning trajectories harvested so far) and synthetic task authoring at `$0` Modal cost. *(Note: Nebius Token Factory does not host Gemma 4 26B-A4B.)*
   - **3. Modal (High-Saturation H200 vLLM + Training GPUs + Sandboxes):** Once OpenRouter credits are spent, run `calibration/serve_gemma4_vllm_modal.py` with **1–2 saturated H200s (`conc=128–192`, `max_inputs=256`)** — empirically benchmarked at **`5,684 out tok/s` (`$0.090/1M` tokens)** in `bf16` and **`1.64M` KV tokens (`50.2×` 32k reqs, 3× faster at `conc=32`)** in `fp8` (`reports/vllm_h200_benchmark.json`). Reserve the majority of Modal GPU credits for Halo 1.3.0 SFT + GRPO training (`bf16`) and L4 MoLFormer/CPU sandboxes.
3. **Three-Stage Halo 1.3.0 Post-Training & White Circle Integrity Scoring:**
   - **Stage 1 — Unified 4-Domain Kickstart SFT (`bf16`):** Train on `curated_v3/COMBINED_KICKSTART_SFT_TEAM_V3.jsonl` (`5,602` Arrow-safe, Gemma-4-Jinja-verified multi-turn traces: `3,503` on-policy Gemma 4 + `799` DeepSeek-V4-Pro teacher + `1,300` RetroEnv-SFT chemist traces) to lock in tool-use discipline across all 4 suites and break Gemma 4's `0/150` RetroBench cold-start.
   - **Stage 2 — Offline-GRPO + White Circle Policy Scoring (`bf16`):** Score our `1,002` calibrated `pass@8` groups (`7,219` completions in `curated_v3/BIO_OFFLINE_GRPO_TEAM_V3.jsonl`) with our 5 scientific-integrity White Circle policies (`recipes/whitecircle/policies.json` via `whitehalo run score-offline-grpo`), blend `0.80 × verifier_reward + 0.20 × whitecircle_integrity` (`blend_whitecircle_rewards.py`), and run Halo 1.3.0 Offline-GRPO (`loss_type: dapo`, `advantage_method: quantile_norm`).
   - **Stage 3 — Iterative On-Policy / Online Env-GRPO & 3-Seed Held-Out + External Benchmarks:** Run a fresh on-policy rollout round (or Halo Online Env-GRPO) from the Stage 1/2 checkpoint and evaluate on our strictly held-out 72-task 3-seed manifest (`eval/run_heldout_eval.py`) plus external BixBench (`205` tasks, base `30.24%`), RetroBench (`150` test targets, base `0/150`), and LAB-Bench.

## Post-Training Results Summary ([`reports/POSTTRAIN_EVAL_SUMMARY.md`](reports/POSTTRAIN_EVAL_SUMMARY.md))

| Benchmark | Base | Stage 1 SFT (`8×H200 EP=8`) | Stage 2a (`kl=0` ablation) | **Stage 2b KL LoRA (`4×H200`)** | Stage 2c KL Full-Param (`8×H200 EP=8`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **BioLab Held-Out (Primary, 3-seed, 54 eps)** | 35.19% | 53.70% (`+18.52 pp`) | 0.00% *(collapsed)* | **55.56% (`+20.37 pp`)** | 53.70% (`+18.52 pp`; `methyl 83.3%`) |
| **MolBio Held-Out (18×3 = 54 eps)** | 37.04% | **44.44% (`+7.41 pp`)** | — | 40.74% (`+3.70 pp`) | 42.59% (`+5.56 pp`; `d2 Gibson 83.3%`) |
| **RetroGen Held-Out (18×3 = 54 eps)** | 53.70% | **79.63% (`+25.93 pp`)** | — | **79.63% (`+25.93 pp`)** | 77.78% (`+24.07 pp`) |
| **3-Suite Bio/Mol/Retro Combined (162 eps)** | 41.98% | **59.26% (`+17.28 pp`)** | — | 58.64% (`+16.67 pp`) | 58.02% (`+16.05 pp`) |
| **ChemOpt v3 Held-Out (18×3 = 54 eps)** | **51.85%** | 44.44% *(prec `58.5%`)* | — | 40.74% | — |
| **RetroBench-150 Official Test (`LiteFold`)** | 2.00% (`3/150`) | 10.67% (`16/150`, `5.33×`) | — | **11.33% (`17/150`, `5.67×`)** | 9.33% (`14/150`, `4.67×`) |
| **LAB-Bench OOD (1,460 Qs, overall / macro)** | 37.95% / 36.11% | **39.45% / 38.45%** | — | 38.15% / 37.91% | 37.74% / 38.04% (`Cloning 21.2%`) |
| **BixBench OOD (Full `205/205` / `submit` prec)** | **31.22% clean** (`30.24%` raw) / `49.5%` | — | — | `20.34%` *(59 pre-fix)* / `60.0%` | `26.83%` (`55/205`) / **`58.3%`** *(rate `35.1%`)* |

- **Stage 3 Online Env-GRPO (`EP=4`, HF Jobs `h200x8`, Run `0659c1ad`):** Native Ray `BioChemEnvironment` (`training/halo_bio_env.py`) + single-container double-venv (`vLLM 0.32.0` TP=2 on GPUs 4–7, Halo EP=4 `AdamWBF16` on GPUs 0–3, `0.017 nats` NCCL parity) trained 30 steps (`1,920` live episodes) from Stage 1 SFT — lifting stratified BioLab/MolBio/RetroGen eval from `57.58%` (Step 0 SFT) → **`64.10%` (`+6.52 pp`, Step 10 on HF)** → **`66.67%` (`+9.09 pp` peak, Step 20)** while boosting `submitted_via_tool` (`72.73% → 79.49%`) and improving all 3 domains monotonically across training deciles (`reports/stage3_env_grpo_metrics.json`; turnkey teammate continuation in `training/hf_jobs/README.md`).
- **White Circle Offline Scoring:** `1,002/1,002` groups (`7,219/7,219` completions) scored across 5 custom scientific-integrity policies with `0` errors (`97` flagged = `1.34%`: 60 repetitive loops, 23 fabricated/uncomputed, 13 false verification claims, 8 skipped QC; [`reports/WHITE_CIRCLE_OFFLINE_SCORING_REPORT.json`](reports/WHITE_CIRCLE_OFFLINE_SCORING_REPORT.json)).
- **Key Offline-GRPO Finding:** Running Offline-GRPO from Stage 1 SFT over Base-sampled rollouts with `kl_beta=0.0` causes multi-turn collapse (Stage 2a, `0/54` BioLab, `grad_norm` spike to `128.8`); enabling KL anchoring (`kl_beta=0.05`, `min_log_prob=-1.5/-1.6`, `max_grad_norm=0.5`, conservative LR) completely stabilizes both LoRA (Stage 2b) and Full-Param `8× H200 EP=8` (Stage 2c).

## Current Calibration & Unified Team Status (`reports/TEAM_V3_AUDIT_REPORT.json`, HF `curated_v3/`)

| Domain | All Calibrated | `2–6/8` Band | **Balanced RL Pool** | On-Policy SFT | Teacher SFT | **Kickstart SFT** | **Offline-GRPO Groups (Completions)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BioLab** (`envs/biolab/`, Rémy v1–v7) | 1,075 | 791 | **348** | 1,125 | 388 | **1,513** | **429** (3,194) |
| **MolBio** (`envs/molbio/`, Rémy v1–v6) | 357 | 200 | **184** | 651 | 44 | **695** | **222** (1,550) |
| **RetroGen** (`envs/retrogen/`, Ludo hardened) | 516 | 187 | **140** | 934 | 330 | **2,564** | **170** (1,051) |
| **ChemOpt** (`envs/chemopt/`, Brad v3 Oracle-B) | 225 | 157 | **91** | 793 | 37 | **830** | **181** (1,424) |
| **Total (Unified 3-Teammate `curated_v3/`)** | **2,173** | **1,335** (`850` core) | **763** | **3,503** | **799** | **5,602** | **1,002** (**7,219**) |

- **Audits & Hygiene (`curated_v3/`):** `0` held-out violations (`seed >= 90000`, `lead_idx >= 150`, `task_idx >= 180`, `eval_only`) · `0` Brad `harvest`/`marginal` or unreliable ChemOpt families (`cns_bbb_safety`, `cns_herg_bbb`, `pareto_tri_admet`) · `0` double-user turns · `0` FINAL-TURN nudges or SyntaxError/EOFError in SFT · `100%` Arrow-safe OpenAI wire-form `arguments` & `tools` live-verified against `gemma4-reasoning-effort.jinja` (including the Offline-GRPO prefix invariant) · `0` BixBench/RetroEnv test overlap · `0` secrets.

## Directory Layout

- `envs/` — Portable environment generators and Modal calibration runners (`biolab/`, `retrogen/`, `chemopt/`, `molbio/`).
- `calibration/` — Gemma 4 vLLM Modal server, live calibration tally (`tally_calibrated_envs.py`), Halo dataset assembler (`assemble_and_audit_datasets.py`), and unified 3-teammate `curated_v3` builder (`build_curated_team_v3.py`).
- `reports/` — Final post-training & benchmark report (`POSTTRAIN_EVAL_SUMMARY.{md,json}`), White Circle scoring report (`WHITE_CIRCLE_OFFLINE_SCORING_REPORT.json`), Halo training metrics (`stage1_sft_metrics.json`, `stage2*_metrics.json`), unified team audit (`TEAM_V3_AUDIT_REPORT.json`, `TEAM_V3_SUMMARY_TABLES.md`, `BALANCED_RL_POOL_TEAM_V3.jsonl`), prior v1/v2 audit reports, and H200 vLLM FP8/saturation benchmark (`vllm_h200_benchmark.json`).
- `training/` — Modal Halo 1.3.0 SFT/Offline-GRPO launcher (`run_halo_modal.py`), native Halo 1.3.0 multi-domain Online Env-GRPO environment (`halo_bio_env.py`, `run_env_grpo_bio.py`, `build_env_grpo_dataset.py`, `test_bio_env_cpu.py`), and reproducible HF Jobs `h200x8`/`h200` training & eval scripts (`hf_jobs/`).
- `recipes/` — Halo 1.3.0 `bf16` SFT, Offline-GRPO, and Online Env-GRPO YAML recipes, recipe validator (`validate_recipes.py`), plus `recipes/whitecircle/` scientific-integrity policies and offline reward-blending pipeline.
- `eval/` — Reproducible 3-seed evaluation scripts comparing base `google/gemma-4-26B-A4B-it` vs post-trained checkpoints.
- `AGENTS.md` — Team & coding-agent coordination rules, disjoint seed/offset/branch lanes, and environment-hardening playbook.

## Third-Party Materials

- `ibm/MoLFormer-XL-both-10pct` (Apache-2.0)
- TDC ADMET datasets via `scikit-fingerprints`: `TDC_herg_karim`, `TDC_solubility_aqsoldb`, `TDC_bbb_martins`, `TDC_ames`, `TDC_cyp3a4_veith`, `TDC_hlm`
- `LiteFold/RetroEnv-Curated` (`train` split, PaRoutes stock leaves, visible patent templates)
- `AdithyaSK/RetroEnv-SFT` (`chemist/train.jsonl`, filtered against all test/heldout splits)
