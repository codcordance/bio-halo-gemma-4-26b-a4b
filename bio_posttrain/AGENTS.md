# Team & Coding-Agent Coordination Guide (`bio_posttrain/`)

> **Read the root [`../AGENTS.md`](../AGENTS.md) first** for all binding White Circle Halo Competition rules (zero secrets, `<10 MB/file`, `<100 MB` repo diff, zero contamination, attribution, cutoff Dec 10 23:59 CET).
> This file coordinates **parallel environment authoring, difficulty hardening, and `pass@8` calibration** across teammates (`@codcordance`, `@thecolorblue`, `@ludocomito`) and their coding agents so nobody overwrites code, collides on task IDs/seeds, or leaks held-out evaluation items.

---

## 1. Current RL Scaling Target (3-Person Pooled Budget)

- **Current calibrated baseline (Dec 4):** `109` tasks in strict ~50% (`3/8–5/8`), `192` tasks in the GRPO `25%–75%` band (`2/8–6/8`) across 502 tested tasks, plus `~4,500` uncalibrated tasks in the pool.
- **Pooled Team Target (`~$550` Modal + OpenRouter + `~$250–$300` Nebius across 3 teammates):**
  - **Pre-calibrated individual RL pool (`pass@8` verified in `[25%, 75%]`):** **`500–600` distinct tasks** (`~300–350` strictly in `3/8–5/8`, across `35–45` families) — i.e., `+120–150` new calibrated tasks per teammate (`~$15–$25` calibration cost each). Used directly for **Offline-GRPO** and to certify which families sit cleanly at ~40–60%.
  - **Total RL pool for Online / Environmental GRPO:** **`1,000–1,500` tasks** (`500–600` pre-calibrated + `500–900` fresh seeds drawn from certified ~50% families without paying to pre-calibrate them twice).
  - **Strictly held-out evaluation split:** **`60–80` tasks** (~15–20 per suite, 3 seeds) drawn from the reserved eval ranges below (NEVER trained on!).
- **Highest-ROI work right now:**
  1. **Harden "too easy (`7/8–8/8`)" families** (~20 BioLab families, `sirna_knockdown_design`, `leadopt_herg_sol`, `retro_reagent_partner`) into the `3/8–5/8` sweet spot instead of discarding them.
  2. **Calibrate new disjoint seeds / leads / targets** on proven high-yield families (`capsule_gwas_finemap`, `vcf_cohort_variants`, `capsule_10x_scrna_mt`, `open_bix_sc_pseudotime_corr`, `capsule_somatic_vcf_bed`, `capsule_codon_dnds`, `retro_route_repair`, `retro_curriculum_2step`, `retro_green_constrained`, `metab_shield_scaffoldhop`, `cns_bbb_safety`, `cns_herg_bbb`, `pcr_primer_design`, `codon_optimization_cloning`, `amp_peptide_design`, `crispr_grna_hdr_design`).
  3. **Harvest Nebius `DeepSeek-V4-Pro` teacher traces** on hard tasks where Gemma 4 scores `0/8–2/8` (zero Modal GPU cost!).
  4. **Build Halo 1.3.0 SFT + offline-GRPO / online-GRPO recipes** (`recipes/`, **ALWAYS in `bf16`**, NEVER `lowp_precision: fp8` for speed — Halo's FP8 training path is QAT-only and slower than `bf16` on H200!) and reproducible 3-seed eval (`eval/`).

---

## 1b. Strict Compute & Provider Priority Rules (READ BEFORE RUNNING ROLLOUTS!)

1. **FIRST — Exhaust your OpenRouter API key completely** for `pass@8` Gemma 4 calibration (`~$0.097/1M` tokens measured across 62.9M tokens). Every dollar spent on OpenRouter saves Modal GPU credits for Halo 1.3.0 SFT/GRPO training!
2. **IN PARALLEL — Use Nebius Token Factory credits for Teacher Traces (`DeepSeek-V4-Pro-0813`, `Qwen3.8`, `GLM-5.4`)** and synthetic task authoring/verification. *(Nebius Token Factory does NOT host Gemma 4 26B-A4B — only `gemma-3-27b-it` without tool-calling — so dedicate Nebius exclusively to teacher SFT harvesting at `$0` Modal cost!)*
3. **ONLY AFTER OpenRouter is exhausted — Use our benchmarked Modal H200 vLLM (`calibration/serve_gemma4_vllm_modal.py`):**
   - **Empirical H200 Benchmark (`reports/vllm_h200_benchmark.json`, `vllm/vllm-openai:v0.32.0`, `google/gemma-4-26B-A4B-it`, `$4.54/hr`):**

   | Config (`VLLM_SERVING_MODE`) | KV Cache (32k reqs) | `conc=32` out tok/s | `conc=64` out tok/s | `conc=128` out tok/s | `conc=192` out tok/s | Cost @192 (`$/1M tot`) | Tool-Calls Valid |
   | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
   | **`bf16`** *(default, 100% Halo parity)* | 643k (`19.6×`) | 697 | 2,656 | 4,194 | **5,684** (`14,017` tot) | **`$0.090`** | **100.0%** |
   | **`bf16_fp8_kv`** (`--kv-cache-dtype fp8`) | 1.27M (`38.8×`) | 1,223 | 2,224 | 3,919 | 4,963 (`12,184` tot) | `$0.104` | **100.0%** |
   | **`fp8`** (`--quantization fp8 --kv-cache-dtype fp8`) | **1.64M (`50.2×`)** | **2,101** *(3×)* | **2,773** | **4,491** | 5,420 (`13,164` tot) | `$0.096` | 99.0% |

   - **How subagents MUST run Modal vLLM efficiently:**
     - **NEVER under-saturate an H200!** At `conc=32` in `bf16`, cost is `$0.75/1M` (**8.3× worse** than `$0.090/1M` at `conc=192`!). Always launch **`16–24` tasks in parallel (`--concurrency 16` to `24` × 8 rollouts = `128–192` active requests)** against **1 single H200** (`max_containers=2`, `max_inputs=256`).
     - Use **`VLLM_SERVING_MODE=bf16`** (default) for high-saturation 8–12 turn calibration batches (`conc=128–192`, cheapest + 100% Halo `bf16` parity).
     - Use **`VLLM_SERVING_MODE=fp8`** for moderate concurrency (`conc=32–128`) or very long 16-turn contexts needing **2.56× KV cache (`1.64M` tokens)**.
     - **Cancel trailing 1–2 slow stragglers** rather than keeping an H200 idling at 5% load for 20 minutes, and **ALWAYS run `modal app stop -y gemma4-vllm-server`** immediately after your batch finishes!

---

## 2. Disjoint Ownership Lanes & Reserved Seed / Offset Ranges

**STRICT RULE:** Every contributor and coding agent MUST stay inside their assigned **git branch prefix**, **calibration tag prefix**, and **numeric seed/lead/task offset range**. Never reuse another teammate's range or touch the **HELD-OUT EVAL** range during training or calibration!

| Contributor | Git Branch Prefix | Primary Code Ownership | Calibration Tag Prefix | BioLab / MolBio `seed_offset` | ChemOpt `lead_offset` | RetroGen `task_offset` |
| --- | --- | --- | --- | :---: | :---: | :---: |
| **`@codcordance` (Rémy)** | `work` or `work/remy-*` | `envs/biolab/` (V1–V4), `envs/molbio/`, `calibration/`, `reports/` | `remy_*` | `1000–29999` | `0–49` | `0–59` |
| **`@thecolorblue` (Brad)** | `work/brad-*` | `envs/chemopt/` (MoLFormer + MetaboEnv), new medchem/metabolite envs | `brad_*` | `30000–59999` | `50–99` | `60–119` |
| **`@ludocomito` (Ludovico)** | `work/ludo-*` | `envs/retrogen/`, `recipes/` (Halo SFT/GRPO), `eval/` | `ludo_*` | `60000–89999` | `100–149` | `120–179` |
| **STRICT HELD-OUT EVAL (DO NOT TRAIN)** | — | `eval/` only (NEVER included in SFT/RL pools!) | `eval_only_*` | **`>= 90000`** | **`>= 150`** | **`>= 180`** |

### File-Conflict Avoidance Rules
- **New environment generators go in NEW versioned files**, never by mutating another teammate's generator in place:
  - BioLab: add `envs/biolab/biolab_<author>_v5.py` and register its dict in `run_biolab_broad_modal.py` (1-line merge).
  - ChemOpt / MetaboEnv: add `envs/chemopt/chemopt_<author>_ext.py` or new named `env_name` entries.
  - RetroGen: add new named `env_name` pools in `envs/retrogen/`.
  - MolBio: add new named `env_name` entries in `envs/molbio/`.
- **Never commit raw `runs/*.jsonl` trajectories to Git.** All calibration run outputs go to local `runs/` (gitignored if large) and are uploaded to our private Hugging Face dataset repo `hackhalogemmabio/halo-ft-gemma-bio-datasets` under `runs/<author>/`.
- **Keep `competition/submission.yaml` and `competition/SUBMISSION.md` edits coordinated through `@codcordance`** (team lead) to avoid YAML merge conflicts.

---

## 3. How to Harden "Too Easy (`7/8–8/8`)" Environments into the `~50%` Sweet Spot

Empirically, Gemma 4 26B-A4B scores `8/8` whenever a prompt spoon-feeds a step-by-step mathematical formula, and lands squarely in `3/8–5/8` when it must **discover real domain traps and perform multi-stage reasoning under budget**:

### A. BioLab-Broad (`envs/biolab/`) — Turning `7/8–8/8` into `3/8–5/8`
1. **Remove step-by-step recipes from the user prompt:** Keep the prompt to 2–3 concise scientific sentences (like BixBench) and move QC thresholds, sample-swap notes, normalization rules, and edge-case definitions into raw workspace files (`LAB_NOTES.txt`, `PROTOCOL.md`, VCF/GFF headers, or a separate QC manifest).
2. **Add realistic bioinformatics format & QC traps (verified solvable!):**
   - 0-based half-open BED vs 1-based VCF/GFF coordinate joins;
   - Phased (`0|1`) + missing (`./.`) genotypes, multi-allelic sites, or sample-ID mismatches between metadata and count matrices;
   - Outlier/hypermutator/low-RIN/high-MT% samples or swapped condition labels documented in a separate audit file;
   - Mixed scales (e.g. M-values vs beta-values, log2 vs natural log, raw counts vs CPM/TPM, ddof=1 vs ddof=0 specified in protocol).
3. **Tighten turn budget:** Use `--max-turns 7` or `--max-turns 8` (instead of 12) for analysis capsules — careless rollouts that fail to read all files first run out of turns, while disciplined rollouts pass in 4–6 turns.
4. **Always run `--mode selftest` first:** Every generator MUST pass 9/9 `(difficulty × seed)` deterministic reference-solver checks before burning any GPU calibration rollouts.

### B. ChemOpt-MoLFormer (`envs/chemopt/`) — Tuning `leadopt_herg_sol` / `pareto_tri_admet`
- Use `difficulty=4` (tighter ADMET thresholds, higher Tanimoto floor `≥ 0.50`, higher QED floor `≥ 0.52`, and reduced `max_assays=5` or `6`).
- Add harder multi-endpoint conflicts (e.g. **BBB penetration vs hERG safety**, **Murcko scaffold hop + LogP drop + CYP3A4 + solubility**).
- Always run the 2-hop beam search solvability check (`--mode filter_solvable`) so every new lead is **mathematically verified solvable** (avoiding `0/8` unsolvable tasks!).

### C. RetroGen (`envs/retrogen/`) — Tuning `retro_reagent_partner` / `retro_curriculum_1step`
- At `d=3`, disable `search_disconnections` (`search_cap=0`) or cap template hints to `max_results=2–3` and hide stock annotations (`hide_stock=True`), forcing explicit `check_stock` and `validate_disconnection` reasoning.
- Add 3-step routes, stricter atom-economy floors (`>= 65%`), or multi-reagent stock exclusions (always checking that at least one valid clean alternative route remains solvable!).

### D. MolBio-Design (`envs/molbio/`) — Tuning `sirna_knockdown_design` / `gibson_overhang_design`
- Add coupled multi-constraint trade-offs that cannot be solved by a 3-line greedy scan: e.g., **dual-target siRNA** (must knock down 2 isoforms while avoiding 5 homologous off-target 3'-UTRs + strict ΔΔG window), or **4-fragment Golden Gate / Gibson assembly** with strict Tm matching (`±0.8°C`) and zero cross-dimers.
- Keep `evaluate_design` budget tight (`3–4` calls) and verify 100% solvability across 20 seeds with a reference solver before running Gemma 4 calibration.

---

## 4. Standard Calibration & Submission Workflow (For Agents)

1. **Always check Modal containers before & after:**
   ```bash
   modal container list
   ```
   When running `calibration/serve_gemma4_vllm_modal.py`, **ALWAYS stop it immediately when your calibration batch finishes**:
   ```bash
   modal app stop -y gemma4-vllm-server
   ```
2. **Calibrate at `n_rollouts=8` on `google/gemma-4-26b-a4b-it`** using Halo 1.3.0's exact Jinja template (`reasoning_effort="low"`), tagging outputs with your assigned prefix (`--tag <author>_<desc>`).
3. **Run the tally & zero-contamination auditor:**
   ```bash
   python3 bio_posttrain/calibration/tally_calibrated_envs.py
   python3 bio_posttrain/calibration/assemble_and_audit_datasets.py
   ```
   Confirm `halo_schema_errors == 0`, `bixbench_question_overlap == 0`, and `0` overlap with `RetroEnv` `test`/`heldout`.
4. **Upload large datasets/trajectories (>10 MB) to Hugging Face (`hackhalogemmabio/halo-ft-gemma-bio-datasets`), NEVER to Git.**
5. **Before any commit to `halo-private`:**
   - Verify no file exceeds `10 MB` and total repo diff stays well under `100 MB`.
   - Scan staged files and any agent session archives for API keys/secrets (NEVER commit `.env`, `.env.bixbench`, `.modal.toml`, `hf_*`, `sk-or-*`, or Nebius keys).
   - Keep `competition/submission.yaml` strictly schema-valid (do not add/rename/delete top-level keys).
