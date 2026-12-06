# Bio-Chem Multi-Turn Post-Training for `google/gemma-4-26B-A4B-it`

- **Competition Track:** `ft-gemma` (White Circle Halo Competition, Dec 1–10, 2026)
- **Base Model:** `google/gemma-4-26B-A4B-it`
- **Partner Tracks:** `modal`, `nebius`, `openrouter`
- **Team:** `@codcordance` (lead), `@thecolorblue`, `@ludocomito`
- **Datasets & Oracles (HF):** [`hackhalogemmabio/halo-ft-gemma-bio-datasets`](https://huggingface.co/datasets/hackhalogemmabio/halo-ft-gemma-bio-datasets) *(private during development; public before cutoff)*
- **Checkpoint Repo (HF):** [`hackhalogemmabio/gemma-4-26b-a4b-bio-halo`](https://huggingface.co/hackhalogemmabio/gemma-4-26b-a4b-bio-halo) *(private during development; public before cutoff)*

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
3. **Two-Stage Halo 1.3.0 Post-Training:**
   - **Stage 1 — Kickstart SFT / Offline-GRPO:** Train on verified Halo 1.3.0 trajectories (`MASTER_ONPOLICY_GEMMA4_SFT.jsonl`, `MASTER_TEACHER_NEBIUS_SFT.jsonl`, `MASTER_ALL_TRAJECTORIES.jsonl` hosted on HF) to lock in tool-use formatting, file exploration discipline, and multi-step planning.
   - **Stage 2 — Calibrated RL (GRPO):** Scale calibrated tasks in the `25%–75%` band toward **800–1,200+ tasks** (see [`AGENTS.md`](AGENTS.md)) and run Halo 1.3.0 GRPO with strictly held-out evaluation splits.

## Current Calibration Status (`reports/MASTER_V2_AUDIT_REPORT.json`, HF `curated_v2/`)

| Domain | Calibrated (`n=8`) | `0/8` | `1/8` | `2/8` | **Core `3–5/8`** | `6/8` | **GRPO Band `2–6/8`** | `7–8/8` | **Balanced RL Pool** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **BioLab** (`envs/biolab/`, 58 families incl. v5–v7) | 1,075 | 29 | 50 | 100 | **545** | 146 | **791** | 205 | **348** |
| **MolBio** (`envs/molbio/`, 11 families incl. v3–v6) | 357 | 43 | 33 | 46 | **111** | 43 | **200** | 81 | **184** |
| **ChemOpt** (`envs/chemopt/`, 6 families) | 100 | 35 | 7 | 3 | **17** | 4 | **24** | 34 | **24** |
| **RetroGen** (`envs/retrogen/`, 5 families) | 88 | 23 | 8 | 9 | **20** | 5 | **34** | 23 | **34** |
| **Total (All 4 Domains, 73 families)** | **1,620** | **130** | **98** | **158** | **693** | **198** | **1,049** | **343** | **590** |

- **Modal Halo-Template (`f798c1d6...`) Verified Subset:** **`1,047`** tasks → **`813`** in band `2–6/8` (**`561`** core `3–5/8`), curated to **`432`** balanced RL tasks (`reports/BALANCED_RL_POOL_MODAL_HALO_ONLY_V2.jsonl`).
- **Curated Clean Halo 1.3.0 SFT Kickstart Traces (HF `curated_v2/`):** **`4,352`** total (`2,413` clean on-policy Gemma 4 with `0` double-user / `0` FINAL-TURN nudges / `0` EOF truncations / `0` SyntaxErrors + `639` clean Nebius `DeepSeek-V4-Pro` teacher traces + `1,300` zero-contamination audited `AdithyaSK/RetroEnv-SFT`).
- **Audits:** `0` cross-cohort collisions · `0` held-out seed (`>=90000`) violations · `0` BixBench overlap · `0` grader leakage · `0` secrets.

## Directory Layout

- `envs/` — Portable environment generators and Modal calibration runners (`biolab/`, `retrogen/`, `chemopt/`, `molbio/`).
- `calibration/` — Gemma 4 vLLM Modal server, live calibration tally (`tally_calibrated_envs.py`), and Halo dataset assembler/auditor (`assemble_and_audit_datasets.py`).
- `reports/` — Compact audit summary (`MASTER_REPORT.json`), H200 vLLM FP8/saturation benchmark (`vllm_h200_benchmark.json`), and calibrated task manifests (`CALIBRATED_100_AT_50PCT_ENVS.jsonl`, `CALIBRATED_25_75_ENVS.jsonl`).
- `recipes/` — Halo 1.3.0 SFT and offline/online GRPO YAML recipes.
- `eval/` — Reproducible 3-seed evaluation scripts comparing base `google/gemma-4-26B-A4B-it` vs post-trained checkpoints.
- `AGENTS.md` — Team & coding-agent coordination rules, disjoint seed/offset/branch lanes, and environment-hardening playbook.

## Third-Party Materials

- `ibm/MoLFormer-XL-both-10pct` (Apache-2.0)
- TDC ADMET datasets via `scikit-fingerprints`: `TDC_herg_karim`, `TDC_solubility_aqsoldb`, `TDC_bbb_martins`, `TDC_ames`, `TDC_cyp3a4_veith`, `TDC_hlm`
- `LiteFold/RetroEnv-Curated` (`train` split, PaRoutes stock leaves, visible patent templates)
- `AdithyaSK/RetroEnv-SFT` (`chemist/train.jsonl`, filtered against all test/heldout splits)
