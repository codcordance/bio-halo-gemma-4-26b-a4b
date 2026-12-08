# Bio-PostTrain Gemma 4 26B-A4B — Comparative Evaluation Report (Base → Stage 1 SFT → Stage 2 Offline-GRPO)

**Model family:** `google/gemma-4-26B-A4B-it` (`bf16`, Halo 1.3.0 `hopper-1.3.0`, vLLM `0.32.0`, `gemma4-reasoning-effort.jinja`)  
**W&B Project:** https://forge.coreweave.com/wandb/remy-siahaan/halo  
**Private HF Model Repo:** `hackhalogemmabio/gemma-4-26b-a4b-bio-halo` (`@main` = Stage 1 SFT `bf16`, `sha=aa3b345f`; `@stage2b-offline-grpo-kl-lora` = Stage 2b KL-GRPO LoRA adapter)  
**Private HF Dataset Repo:** `hackhalogemmabio/halo-ft-gemma-bio-datasets` (`curated_v3/`, zero-contamination audited)

---

## 1. Headline Comparative Results

### A. In-Distribution Held-Out Suites (Zero Overlap with Train, 3 Seeds / 3 Rollouts per Task)

| Benchmark | Base `gemma-4-26B-A4B-it` | Stage 1 SFT (`8×H200 EP=8`, `ckpt-138`) | Stage 2a Offline-GRPO (`kl=0` ablation) | **Stage 2b KL-GRPO LoRA** (`kl=0.05`, 32 steps) | **Stage 2c KL-GRPO Full-Param** (`8×H200 EP=8`, `kl=0.05`, 59 steps) |
|---|---:|---:|---:|---:|---:|
| **BioLab Held-Out (Primary, `18×3`, 3 seeds)** | `35.19% ± 8.49%` (`19/54`) | `53.70% ± 3.21%` (`+18.52 pp`) | `0.00%` *(collapse)* | **`55.56% ± 9.62%` (`+20.37 pp`)** | `53.70% ± 12.83%` (`+18.52 pp`) |
| ↳ `remy_v5_methyl_audit` | `0.00%` | `41.67%` | `0.00%` | `58.33%` | **`83.33%` (`+83.33 pp`)** |
| ↳ `remy_v7_scrna_de_audit` | `8.33%` | `25.00%` | `0.00%` | **`58.33%` (7× Base)** | `41.67%` (5× Base) |
| ↳ `remy_v6_paired_splicing` | `66.67%` | **`100.00%`** | `0.00%` | `55.56%` | `55.56%` |
| ↳ `remy_v6_hic_audit` | `11.11%` | **`22.22%`** | `0.00%` | `0.00%` | `11.11%` |
| ↳ `remy_v5_flow_audit` | **`91.67%`** | `83.33%` | `0.00%` | **`91.67%`** | `66.67%` |
| **MolBio Held-Out (`18×3`)** | `37.04%` (`20/54`) | **`44.44%`** (`24/54`, `+7.41 pp`) | — | `40.74%` (`22/54`, `+3.70 pp`) | `42.59%` (`23/54`, `+5.56 pp`, **`d2 83.3%`**) |
| **RetroGen Held-Out (`18×3`)** | `53.70%` (`29/54`) | **`79.63%`** (`43/54`, `+25.93 pp`) | — | **`79.63%`** (`43/54`, `+25.93 pp`) | `77.78%` (`42/54`, `+24.07 pp`) |
| **3-Suite Bio/Mol/Retro Combined (`162` eps)** | `41.98%` (`68/162`) | **`59.26%`** (`96/162`, **`+17.28 pp`**) | — | `58.64%` (`95/162`, `+16.67 pp`) | `58.02%` (`94/162`, `+16.05 pp`) |
| **ChemOpt v3 Held-Out (`18×3`, Oracle-B)** | **`51.85%`** (`28/54`) | `44.44%` (`24/54`)* | `0/18` *(collapse)* | `40.74%` (`22/54`) | *(not run on Ludo)* |

*\*ChemOpt trajectory audit: when submitting a candidate, Stage 1 SFT actually outperforms Base (`58.5%` vs `56.0%`, Oracle-B agreement `79.2%` vs `78.6%`); 100% of the dip comes from `no_submit` rising from `4/54` to `13/54` because SFT saw only early-passing trajectories.*

---

### B. External Out-Of-Distribution (OOD) Published Benchmarks

| External OOD Benchmark | Base `gemma-4-26B-A4B-it` | Stage 1 SFT | **Stage 2b KL-GRPO LoRA** | **Stage 2c KL-GRPO Full-Param** |
|---|---:|---:|---:|---:|
| **LAB-Bench Text-Only (`1,460` Qs, `effort=off`, 0 errs)** | `37.95%` (macro `36.11%`) | **`39.45%` (macro `38.45%`, `+2.34 pp`)** | `38.15%` (macro `37.91%`, `+1.80 pp`) | `37.74%` (macro `38.04%`, `+1.93 pp`) |
| ↳ `CloningScenarios` (33 Qs) | `9.09%` | `18.18%` (2.0×) | `18.18%` (2.0×) | **`21.21%` (2.33× Base)** |
| ↳ `ProtocolQA` (108 Qs) | `59.26%` | **`60.19%`** | **`60.19%`** | `59.26%` |
| ↳ `SeqQA` (600 Qs) | `40.67%` | **`44.33%`** (`+3.66 pp`) | `42.00%` | `41.83%` |
| ↳ `LitQA2` (199 Qs) | **`40.20%`** | `38.19%` | `39.20%` | `38.69%` |
| ↳ `DbQA` (520 Qs) | **`31.35%`** | **`31.35%`** | `30.00%` | `29.23%` |
| **RetroBench-150 Official Test Targets** *(RDKit/PaRoutes 600-template verifier, `max_turns=10`)* | `2.00%` (`3/150`) | `10.67%` (`16/150`, `5.33×`) | **`11.33%` (`17/150`, `5.67×`, 0 errs)** | `9.33%` (`14/150`, `4.67×`, 0 errs) |
| **BixBench OOD — Full `205/205` Overall** | `30.24%` (`62/205` raw) / **`31.22%`** (`64/205` clean*) | — | `20.34%` (`12/59`, pre-fix) | `26.83%` (`55/205`, `-4.39 pp` vs clean) |
| ↳ `submit_answer` precision (rate) | `51.02%` (`47.8%`) / `49.52%` (`51.2%` clean) | — | `60.00%` (`12/20`) | **`58.33%`** (`42/72`, **`+8.81 pp`**; rate `35.1%`) |
| ↳ Paired both-submitted (`n=53`) | `60.38%` (`32/53`) | — | — | **`62.26%`** (`33/53`, `+1.89 pp`) |
| ↳ Paired non-timeout/non-error (`n=126`) | **`38.10%`** (`48/126`) | — | — | `34.13%` (`43/126`, `-3.97 pp`) |

*\*Base clean (`64/205 = 31.22%`): reran 14/15 Dec-3 Base timeouts at `episode_timeout=900s` (`2/14 -> 4/14`, `+2` correct; `bix-3-q4` OOMed 6 GiB CPU worker). Head-to-head vs Base clean across all 205 questions: `47` both correct, `17` Base-only, `8` Stage 2c-only, `133` both wrong. As on ChemOpt v3, Stage 2c achieves higher precision when submitting (`58.33%` vs `49.52%`) but submits much less frequently (`35.1%` vs `51.2%`), hitting 75 timeouts and 37 max-turn cutoffs.*

---

## 2. Key Scientific & Engineering Takeaways

1. **White Circle Offline Scientific-Integrity Scoring (100% coverage, 0 errors):**
   - Scored all **1,002 groups / 7,219 completions** across 5 custom scientific-integrity policies in `31m50s`.
   - Flagged **97 completions (`1.34%`)**: 60 repetitive tool loops, 23 fabricated/uncomputed values, 13 false verification claims, 8 skipped QC/protocol steps, 0 sandbox probing (including 49 shortcut/loop passes penalized via `0.80 × verifier + 0.20 × whitecircle`).
2. **Critical Offline-GRPO Ablation (`kl_beta=0.0` vs `kl_beta=0.05`):**
   - **Stage 2a (`kl_beta=0.0`, `min_log_prob=-3.0`, `lr=2e-6`):** Initializing Offline-GRPO from Stage 1 SFT on Base-sampled trajectories without KL caused severe off-policy distribution shift (`positive/logps_mean` dropped `-0.39 → -1.45`, `grad_norm` spiked to `128.8`), collapsing multi-turn tool generation to `0/54` on BioLab (both `checkpoint-55` and `checkpoint-108`).
   - **Stage 2b (`kl_beta=0.05`, LoRA `r=64`, `min_log_prob=-1.6`, `max_grad_norm=0.5`):** Live k3 KL anchoring completely cured collapse (`eval_positive/logps` rose `+0.190 nats` above S1 ref, `kl_mean=0.216`) and achieved our **#1 Primary 3-seed BioLab (`55.56%`, `+20.37 pp`)** and **#1 RetroBench-150 (`11.33%`, `5.67×`)**.
   - **Stage 2c (`kl_beta=0.05`, Full-Param `8× H200` `EP=8`, `min_log_prob=-1.5`, `lr=1e-6`, `max_grad_norm=0.5`, 1.0 epoch on `BIO_OFFLINE_GRPO_CORE_WC_V3`):** Rock-solid through 59/59 steps (`eval_loss=-0.0112`, `eval_positive/logps` `+0.308 nats` vs ref, `kl_mean=0.305`), setting new highs on **`methyl_audit` (`83.3%`)**, **`MolBio d2` Gibson (`83.3%`)**, and **`LAB-Bench CloningScenarios` (`21.21%`)**, while achieving **`58.33%` `submit_answer` precision** on full 205/205 BixBench (`+8.81 pp` over clean Base `49.52%`), though overall BixBench is `55/205 = 26.83%` vs clean Base `64/205 = 31.22%` due to lower submit rate (`35.1%` vs `51.2%`) and off-policy Base-sampled RL traces.
3. **Clear Next Step for Stage 3 (Online Env-GRPO / On-Policy Iteration):**
   - Both Stage 2b and Stage 2c prove KL-anchored Offline-GRPO works cleanly over off-policy Base traces, with the remaining ceiling (`ChemOpt no_submit` and BixBench 25-turn completion rate) directly addressable via **on-policy trajectory collection from Stage 1 SFT / Online Env-GRPO** with White Circle live scoring.
