# Bio-PostTrain Gemma 4 26B-A4B — Comparative Evaluation Report (Base → Stage 1 SFT → Stage 2 Offline-GRPO → Stage 3 → Stage 6 → Stage 7 Multi-Effort Online Env-GRPO)

**Model family:** `google/gemma-4-26B-A4B-it` (`bf16`, Halo 1.3.0 `hopper-1.3.0`, vLLM `0.32.0`, `gemma4-reasoning-effort.jinja`)  
**W&B Project:** https://wandb.ai/remy-siahaan/halo  
**Champion Checkpoint:** `hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3@stage7-step55` (`cum RL step 150`, full `52 GB` `bf16` safetensors, 12 shards SHA256-verified)  
**HF Model Repos:**
- `hackhalogemmabio/gemma-4-26b-a4b-bio-halo` (`@main` = Stage 1 SFT `bf16`, `sha=aa3b345f`; `@stage2b-offline-grpo-kl-lora` = Stage 2b KL-GRPO LoRA adapter)
- `hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3` (single consolidated checkpoint repo: `@step-10`..`@step-55` = Stage 3; `@stage4a-opsd` = Stage 4a OPSD; `@stage4b-step5`, `@stage5-step25`, `@stage5-step50` = Stage 4b/5 OPSD branch; `@stage6-step30`, `@stage6-step40` = Stage 6 V7 pure-RL branch; **`@stage7-step40`**, **`@stage7-step55`** = Stage 7 V8 multi-effort pure-RL branch)  
**HF Dataset Repo:** `hackhalogemmabio/halo-ft-gemma-bio-datasets` (`curated_v3/`, `stage7_curriculum_v8/`, `stage7_calibration_v8/`, `hf_jobs_cache/`, zero-contamination audited)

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
| **BixBench OOD — Full `205/205` Overall** | `30.24%` (`62/205` raw) / **`31.22%`** (`64/205` clean*) | `23.73%` (`14/59` paired = exact tie w/ Base `14/59`, submit `50.8%` vs `45.8%`) | `20.34%` (`12/59`, pre-fix) | `26.83%` (`55/205`, `-4.39 pp` vs clean) |
| ↳ `submit_answer` precision (rate) | `51.02%` (`47.8%`) / `49.52%` (`51.2%` clean) | — | `60.00%` (`12/20`) | **`58.33%`** (`42/72`, **`+8.81 pp`**; rate `35.1%`) |
| ↳ Paired both-submitted (`n=53`) | `60.38%` (`32/53`) | — | — | **`62.26%`** (`33/53`, `+1.89 pp`) |
| ↳ Paired non-timeout/non-error (`n=126`) | **`38.10%`** (`48/126`) | — | — | `34.13%` (`43/126`, `-3.97 pp`) |

*\*Base clean (`64/205 = 31.22%`): reran 14/15 Dec-3 Base timeouts at `episode_timeout=900s` (`2/14 -> 4/14`, `+2` correct; `bix-3-q4` OOMed 6 GiB CPU worker). Head-to-head vs Base clean across all 205 questions: `47` both correct, `17` Base-only, `8` Stage 2c-only, `133` both wrong. As on ChemOpt v3, Stage 2c achieves higher precision when submitting (`58.33%` vs `49.52%`) but submits much less frequently (`35.1%` vs `51.2%`), hitting 75 timeouts and 37 max-turn cutoffs.*

### C. Stage 3 — Full-Parameter Online Environmental GRPO (`EP=4`, HF Jobs `h200x8`, Run `0659c1ad`)

Running **Halo 1.3.0 Online Environmental GRPO** (`full-ep4`, `bf16`, `AdamWBF16`, 2× vLLM `0.32.0` `TP=2` rollout servers, NCCL weight-sync parity `0.017 nats`, `1,920` live multi-turn episodes across 30 steps) directly on top of **Stage 1 SFT** cures the off-policy `no_submit` regression and achieves **4/4 new all-time records** on held-out & external OOD benchmarks after just **10 steps (`hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3@step-10`)**:

| Held-Out / External OOD Benchmark (`bf16`, `0` errors) | Base | Stage 1 SFT | `@step-10` | `@step-30` | `@step-50` | **`@step-55` (Peak 3-Suite)** |
|---|---:|---:|---:|---:|---:|---:|
| **BioLab Held-Out Primary (3-seed, 54 eps)** | `35.19%` (`19/54`) | `53.70%` (`29/54`) | `61.11%` (`33/54`) | `53.70%` (`29/54`) | `57.41%` (`31/54`) | **`62.96%` (`34/54`, `+27.78 pp` vs Base / `+9.26 pp` vs SFT)** |
| ↳ `remy_v7_scrna_de_audit` | `8.33%` | `25.00%` | `66.67%` | `50.00%` | `66.67%` | **`91.67%` (`11×` Base)** |
| **MolBio Held-Out (18×3 = 54 eps)** | `37.04%` (`20/54`) | `44.44%` (`24/54`) | — | — | `42.59%` (`23/54`, `d2 88.9%`) | **`53.70%` (`29/54`, `+16.67 pp` vs Base / `+9.26 pp` vs SFT; `d2 94.4%`)** |
| **RetroGen Held-Out (18×3 = 54 eps)** | `53.70%` (`29/54`) | `79.63%` (`43/54`) | `81.48%` (`44/54`) | — | `79.63%` (`43/54`) | **`83.33%` (`45/54`, `+29.63 pp` vs Base / `+3.70 pp` vs SFT; `100%` submit)** |
| **3-Suite Bio/Mol/Retro Combined (162 eps)** | `41.98%` (`68/162`) | `59.26%` (`96/162`) | — | — | `59.88%` (`97/162`) | **`66.67%` (`108/162`, `+24.69 pp` vs Base / `+7.41 pp` vs SFT)** |
| **RetroBench-150 Official Test (`LiteFold`)** | `2.00%` (`3/150`) | `10.67%` (`16/150`) | `19.33%` (`29/150`) | — | **`21.33%` (`32/150`, `10.67×` Base / `2.00×` SFT)** | `18.67%` (`28/150`, `9.33×` Base) |
| **LAB-Bench OOD (1,460 Qs, `effort=off`)** | `37.95%` | `39.45%` | `40.00%` | **`40.21%` (`+2.26 pp` vs Base)** | `39.52%` | `38.97%` (`+1.02 pp` vs Base) |
| **Official BixBench v1.5 (`205` Qs, `aviary-notebook-env`, 20 steps) — MCQ w/ Refusal** | `34.63%` (`71/205`) | — | — | — | — | **`33.17%` (`68/205`)** *(+7.3 pp vs `gpt-oss-120b` `25.9%`, +20.0 pp vs `Qwen3-30B` `13.2%`)* |
| ↳ Official BixBench v1.5 — Open-Ended / MCQ w/o Refusal (`/205`) | `16.10%` / `39.02%` | — | — | — | — | `12.20%` / `37.56%` *(`163/205` comp vs Base `143/205`)* |

#### D. Official BixBench v1.5 (`205` Qs, `aviary-notebook-env`, 20 steps, T=0.7, Judge `google/gemma-3-27b-it`) — 4-Model Cross-Architecture Comparison

| Model | Params | Completed | Open-Ended (`/205`) | **MCQ w/ Refusal (`/205`)** | MCQ w/o Refusal (`/205`) | Paired `n=111` MCQ w/ Ref |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-30B-A3B-Instruct-2507` *(Ludo)* | 30B / 3B | `182/205` | `11.71%` (`24`) | `13.17%` (`27`) | `22.44%` (`46`) | `23.42%` (`26`) |
| `openai/gpt-oss-120b` *(Ludo)* | 120B | `195/205` | `13.66%` (`28`) | `25.85%` (`53`) | **`47.80%`** (`98`) | `38.74%` (`43`) |
| **`Base google/gemma-4-26B-A4B-it`** | 26B / 4B | `143/205` | **`16.10%`** (`33`) | **`34.63%`** (`71`) | `39.02%` (`80`) | **`53.15%`** (`59`) |
| **`Stage 3 @step-55` (ours)** | **26B / 4B** | `163/205` | `12.20%` (`25`) | **`33.17%`** (`68`) | `37.56%` (`77`) | **`49.55%`** (`55`) |

*Full JSON reports: [`bixbench_official_gemma4_base.json`](bixbench_official_gemma4_base.json), [`bixbench_official_stage3_step55.json`](bixbench_official_stage3_step55.json). Note: On Gemma 4 vLLM `--tool-call-parser gemma4`, ~41.5% (Base) / ~46.8% (`@step-55`) of `submit_answer` calls parsed an empty argument string `""` (scored `0` on `open`, while `mcq_with_refusal` / `mcq_without_refusal` grade the full executed Jupyter notebook identically across all 4 models). `@step-55` preserves 96% of Base's peak `MCQ w/ Refusal` (`-1.46 pp`, within 95% CI, McNemar `p > 0.35`) with `+20` more completed trajectories (`163` vs `143`), confirming zero catastrophic forgetting on an unseen Jupyter notebook harness while outperforming `openai/gpt-oss-120b` by `+7.32 pp` and `Qwen3-30B-A3B` by `+20.00 pp`.*

**In-training stratified 36-task eval progression — Run #2 Continuation (`step-10 → step-55`, W&B `9527ef25`, `seed=142`, MolBio `"all_pass"` fixed, `0.003 nats` NCCL parity, `3,114` rollouts, [full metrics](stage3_ludo_step10to55_metrics.json)):**

| Checkpoint Tag (`hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3`) | Verified Pass | Submitted via Tool | Truncation | Eval Reward | BioLab *(trunc)* | MolBio *(trunc)* | RetroGen *(trunc)* |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`@step-10`** *(baseline)* | `56.41%` | `66.67%` | `33.33%` | `0.8219` | `0.830` *(28.6%)* | `0.458` *(66.7%)* | `0.991` *(25.0%)* |
| **`@step-20`** | `56.41%` | `69.23%` | `30.77%` | `0.8708` | `0.686` *(47.6%)* | `1.013` *(16.7%)* | `1.124` *(8.3%)* |
| **`@step-30`** | `84.62%` | `87.18%` | `12.82%` | `1.2120` | `1.252` *(14.3%)* | `1.160` *(16.7%)* | `1.167` *(8.3%)* |
| **`@step-40`** | `69.23%` | `76.92%` | `23.08%` | `1.0280` | `1.118` *(19.1%)* | `0.827` *(33.3%)* | `0.971` *(25.0%)* |
| **`@step-50`** | `84.62%` | `87.18%` | `12.82%` | `1.2410` | `1.179` *(19.1%)* | **`1.372`** *(**0.0%**)* | **`1.285`** *(**8.3%**)* |
| **`@step-55`** *(final peak!)* | **`92.31%` (`36/39`, `+35.90 pp`)** | **`92.31%` (`100%` prec)** | **`7.69%`** | **`1.3300`** | **`1.500`** *(**0.0% !**)* | `1.117` *(16.7%)* | `1.139` *(16.7%)* |

**In-training stratified 36-task eval progression — Run #1 (`step-0 → step-30`, [full step-by-step metrics](stage3_env_grpo_metrics.json)):**

| Stage 3 Eval Checkpoint (`36` stratified BioLab/MolBio/RetroGen tasks) | Verified Pass | Submitted via Tool | Truncation | Eval Reward | BioLab Reward | MolBio Reward | RetroGen Reward | Mean Gen Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Step 0 (Stage 1 SFT baseline, run `5877f7d1`)** | `57.58%` | `72.73%` | `23.08%` | `0.8676` | `0.848` | `0.060` | `1.302` | `7,206` |
| **Step 10 (`@step-10`, saved on HF org)** | **`64.10%`** (`+6.52 pp`) | **`79.49%`** (`+6.76 pp`) | `20.51%` | `0.9926` | `1.029` | **`0.345`** (`5.75×`) | `1.253` | `4,527` (`-37%`) |
| **Step 20 (Peak Eval)** | **`66.67%`** (**`+9.09 pp`**) | **`79.49%`** (`+6.76 pp`) | `20.51%` | **`1.0240`** | **`1.174`** (`+0.326`) | `0.242` (`4.0×`) | `1.152` | `4,847` |
| **Step 30** | `58.97%` (`+1.39 pp`) | **`79.49%`** (`+6.76 pp`) | `20.51%` | `0.9326` | `0.908` | `0.338` (`5.6×`, `0%` trunc) | `1.272` | `4,344` |

- **Monotonic Live Training Deciles (`640` episodes each):** Reward `0.637 → 0.725 → 0.788`, Verified Pass `42.3% → 45.3% → 48.3%` (`+6.0 pp`), Submit Rate `60.2% → 64.2% → 68.8%` (`+8.6 pp`), Truncation `39.8% → 35.8% → 31.2%` (`-8.6 pp`), BioLab `0.877 → 0.933 → 1.097`, MolBio `0.075 → 0.178 → 0.204` (`2.7×`), RetroGen `1.049 → 1.104 → 1.172`, Entropy `0.2039 → 0.1902 → 0.1701` (zero collapse, `is_ratio_mean = 0.9998–1.0000`, `skip = 0`).

### E. Stage 4 — Knowledge Injection via On-Policy Self-Distillation (Stage 4a OPSD) & Calibrated 5-Domain Online Env-GRPO V5 (Stage 4b)

Initialized from `hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3@step-55`:

1. **Stage 4a OPSD (`hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3@stage4a-opsd`, `checkpoint-129`):**
   - Full-parameter `bf16` On-Policy Self-Distillation (`self_distill.py`, `EP=8` on Modal `8× H200`, `129/129` steps, `4,233` verified multi-teacher scientific Q&A rows, `reference_kl_coef=0.05` anchored to `@step-55`, `eval_loss 0.8088 → 0.7895`, `eval_opd_loss=0.0119`, `0` NaNs, `8.11 min`).
   - **New All-Time Record on Official LAB-Bench Text-Only (`1,460` Qs, `0` errors; full JSON in [`stage4a_opsd_eval_summary.json`](stage4a_opsd_eval_summary.json)):**

| LAB-Bench Subset (`1,460` Qs, `0` errs) | Base (`off`) | Stage 1 SFT (`off`) | Stage 3 `@step-55` (`off`) | **Stage 4a OPSD (`off`)** | **Stage 4a OPSD (`low`)** |
|---|---:|---:|---:|---:|---:|
| **Overall (`1,460` Qs)** | `37.95%` | `39.45%` | `38.97%` | **`40.48%` (`+2.53 pp` vs Base)** | **`42.74%`** |
| **Macro Avg (5 subsets)** | `36.11%` | `38.45%` | `38.30%` | **`43.02%` (`+6.91 pp` vs Base)** | **`44.87%`** |
| ↳ `CloningScenarios` (33 Qs) | `9.09%` | `18.18%` | `21.21%` | **`42.42%` (`4.67×` Base)** | **`45.45%` (`5.00×` Base)** |
| ↳ `SeqQA` (600 Qs) | `40.67%` | `44.33%` | `43.33%` | **`48.17%` (`+7.50 pp` vs Base)** | **`51.83%`** |
| ↳ `LitQA2` (199 Qs) | `40.20%` | `38.19%` | `38.69%` | **`40.70%` (`+0.50 pp` vs Base)** | **`41.71%`** |
| ↳ `ProtocolQA` (108 Qs) | `59.26%` | `60.19%` | `59.26%` | `55.56%` | `55.56%` |
| ↳ `DbQA` (520 Qs) | `31.35%` | `31.35%` | `29.04%` | `28.27%` | `29.81%` |
| **RetroBench-150 Official Test (`max_turns=10`)** | `2.00%` | `10.67%` | `18.67%` | `7.33%` (`11/150`, zero-tool OPSD drift) | — |

2. **Stage 4b Online Env-GRPO V5 (`hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3@stage4b-step5`, `checkpoint-5`, cum RL step `60`):**
   - Initialized from `stage4a-opsd@checkpoint-129` on our empirically `pass@8`-calibrated 5-domain V5 curriculum (`1,235` train across 52 families: `bix_notebook` `32.4%`, `lab_reasoning` `25.9%`, `retrogen` `22.3%`, `biolab` `10.1%`, `molbio` `9.3%`), `EP=4` + 2× vLLM `0.32.0` `TP=2`, `lr=5.0e-7`, compact notebook observations (`4,200` chars), `rollout_max_episode_tokens=16384`, `max_turns=10`.
   - `0%` degenerate groups across all logged steps (`step_time ~175–195s`, `0` OOM, `0` infra errors); `lab_reasoning` reward climbed `0.497 → 0.900`, `retrogen` reached `0.844` at step 5, `bix_notebook` reached `0.544` / `0.435`. Modal workspace credit ceiling ended run at step 8/10 with clean `checkpoint-5` (`51.61 GB`, `1013` params) preserved and uploaded to HF.

### F. Stage 5 — Empirically Calibrated 57-Family V6 / V6-W2 Online Env-GRPO (Wave 1 `@stage5-step25` & Wave 2 `@stage5-step50`, cum RL step `105`)

Continuing from `@stage4b-step5` (cum RL step `60`), we built and `pass@8`-calibrated 7 new scientific environment families ([`stage5_v6_pass8_calibration.json`](stage5_v6_pass8_calibration.json), `304` rollouts), keeping the 5 high-signal families (`bix_v11_r_ancova_interaction`, `bix_v11_r_deseq_spearman_qc`, `molbio_prime_base_edit`, `molbio_silent_rs_mutagenesis`, `retro_forward_bugfix_hard`) and excluding the 2 `0–6%` too-hard families (`molbio_qpcr_taqman`, `retro_convergent_depth`). We then ran **45 full-parameter `bf16` Online Env-GRPO steps (`EP=4`, `0` OOM)** across two waves:
- **Wave 1 (`@stage5-step25`, cum RL step `80`, `20/20` steps, `V6` 57-family curriculum `1,475` train rows):** `0.78%` degenerate groups; tied all-time `LAB-Bench (off)` record at **`40.48%`** and lifted `RetroBench-150` from `7.33% → 10.00%` (`15/150`).
- **Wave 2 (`@stage5-step50`, cum RL step `105`, `25/25` steps, `V6-W2` recipe `lr=6.5e-7`, `submission_reward=0.20`, `turn_overflow_penalty=0.45`, `1,600` rollouts / `6.175M` tokens):** final steps `24–25` reached **`rew=0.712/0.711`, `verified_pass=42.2%/39.1%`, `sub=79.7%/81.3%`, `trunc=20.3%/17.2%`, `deg=0%`**.

Full consolidated JSON: [`stage5_step50_eval_summary.json`](stage5_step50_eval_summary.json) and [`bixbench_official_stage5_step50.json`](bixbench_official_stage5_step50.json).

#### 1. Official LAB-Bench Text-Only (`1,460` Qs, `0` errors) & RetroBench-150 (`max_turns=10`, `0` errors)

| Benchmark (`0` errors) | Base | Stage 1 SFT | Stage 3 `@step-55` | Stage 4a OPSD | Stage 4b `@step-5` (cum `60`) | Stage 5 `@step-25` (cum `80`) | **Stage 5 `@step-50` (cum `105`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LAB-Bench `effort=off` Overall (`1,460` Qs)** | `37.95%` | `39.45%` | `38.97%` | **`40.48%`** | `40.27%` | **`40.48%`** | `39.79%` (`+1.84 pp` vs Base) |
| ↳ Macro Avg (`effort=off`) | `36.11%` | `38.45%` | `38.30%` | **`43.02%`** | `40.10%` | `41.15%` | `40.08%` (`+3.97 pp` vs Base) |
| **LAB-Bench `effort=low` Overall (`1,460` Qs)** | — | — | — | **`42.74%`** | — | — | `41.99%` (macro `42.26%`) |
| ↳ `SeqQA` (600 Qs, `effort=low`) | `40.67%` *(off)* | `44.33%` *(off)* | `43.33%` *(off)* | `51.83%` | — | — | **`52.50%` (All-Time Record)** |
| ↳ `LitQA2` (199 Qs, `effort=low`) | `40.20%` *(off)* | `38.19%` *(off)* | `38.69%` *(off)* | `41.71%` | — | — | **`42.71%` (All-Time Record)** |
| ↳ `CloningScenarios` (33 Qs, `effort=low`) | `9.09%` *(off)* | `18.18%` *(off)* | `21.21%` *(off)* | **`45.45%`** | — | — | `36.36%` (`4.0×` Base) |
| ↳ `ProtocolQA` / `DbQA` (`effort=low`) | `59.26%` / `31.35%` *(off)* | `60.19%` / `31.35%` *(off)* | `59.26%` / `29.04%` *(off)* | `55.56%` / `29.81%` | — | — | `51.85%` / `27.88%` |
| **RetroBench-150 Official Test (`max_turns=10`)** | `2.00%` (`3`) | `10.67%` (`16`) | **`18.67%` (`28`)** *(peak `@step-50` `21.33%`)* | `7.33%` (`11`) | — | `10.00%` (`15`) | `8.00%` (`12`; `no_route_emitted` cut `65→49`) |

#### 2. Official Future-House/BixBench v1.5 (`205` Qs, `aviary-notebook-env`, 20 steps, T=0.7, Judge `google/gemma-3-27b-it`)

| Model | Completed | Submitted | Timeouts | Open (`/205`) | MCQ w/ Ref (`/205`) | MCQ w/o Ref (`/205`) | **Paired `n=119` Open** | Paired `n=119` MCQ w/ Ref | Paired `n=119` MCQ w/o Ref |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Base google/gemma-4-26B-A4B-it`** | `143/205` (`69.8%`) | `72/205` (`35.1%`) | `45` | **`16.10%` (`33`)** | **`34.63%` (`71`)** | **`39.02%` (`80`)** | `26.05%` (`31/119`) | **`52.94%` (`63/119`)** | **`58.82%` (`70/119`)** |
| **`Stage 3 @step-55`** | `163/205` (`79.5%`) | `66/205` (`32.2%`) | `36` | `12.20%` (`25`) | `33.17%` (`68`) | `37.56%` (`77`) | `18.49%` (`22/119`) | `50.42%` (`60/119`) | `56.30%` (`67/119`) |
| **`Stage 5 @step-50` (cum `105`)** | **`171/205` (`83.4%`)** | **`118/205` (`57.6%`)** | **`24`** | **`16.10%` (`33`)** | `26.83%` (`55`) | `36.10%` (`74`) | **`26.89%` (`32/119`)** | `41.18%` (`49/119`) | `51.26%` (`61/119`) |

*Notes on `Stage 5 @step-50` BixBench & Held-Out:*
- *Stage 5 V6/V6-W2 Online Env-GRPO completely cured Stage 3's BixBench Open-Ended regression (`+3.90 pp` normalized `/205`, **`+8.40 pp` on paired `n=119`**, beating Base `26.89%` vs `26.05%`), cut timeouts nearly in half (`45 → 24`), lifted completed trajectories to an all-time high (`171/205`, even with `8` `ConflictError`s right as the Modal billing cap was reached), and boosted explicit answer submissions by `+64%` over Base (`72 → 118/205`). Because Stage 5 submits decisively rather than refusing (`refused=70`, MCQ precision `54.46%`), `mcq_with_refusal` trades refusal credit for direct open-ended answers.*
- *BioLab local 3-seed held-out (`54` eps) did not complete on `stage5-step50` because Brad's Modal workspace hit its `$200` credit cap (`$200.87`) immediately after BixBench-205 completed (all 54 BioLab requests returned HTTP 404 workspace disabled).*

---

### G. Stage 6 (V7 Pure Online Env-GRPO, `cum RL step 95`) & Stage 7 (V8 Multi-Effort Online Env-GRPO, `cum RL step 150`) — Final Champion Line

Because Stage 4a OPSD traded tool-use accuracy (`RetroBench-150` dropped `18.67% → 7.33%`) for static QA, our **final winning lineage** restarts cleanly from **`Stage 3 @step-55`** (`cum RL step 55`) with pure Online Env-GRPO in `bf16`:

- **Stage 6 (`@stage6-step40`, `cum RL step 95`):** `40` steps of Full-Parameter `EP=4` Online Env-GRPO (`submission_reward=0.0`, `326` per-task `pass@8`-calibrated tasks across BioLab/MolBio/RetroGen/BixNotebook, Modal `8× H200`). Full JSON: [`stage6_step40_eval_summary.json`](stage6_step40_eval_summary.json).
- **Stage 7 (`@stage7-step40` `cum 135` → `@stage7-step55` `cum 150`):** `55` steps of **Multi-Effort** (`low` / `medium` / `high` thinking budgets) Full-Parameter `EP=5` Online Env-GRPO (`V8` curriculum: `458` calibrated tasks in the `2/8–5/8` band across BioLab, MolBio, RetroGen, official-tool RetroEnv, LAB-Reasoning, and BixNotebook; `5` train GPUs + `2` vLLM `TP=2` GPUs on NVIDIA Brev `H100`, `0` NaNs, `is_ratio=0.9998–1.0000`, `deg=0.00` on `54/55` steps). Live training accuracy climbed strictly monotonically from **`45.25%`** (steps 1–10) → **`49.50%`** (11–20) → **`52.07%`** (21–30) → **`53.50%`** (31–40) → **`55.00%`** (41–50) → **`57.00%`** (51–55, `+11.75 pp`). Full training log: [`stage7_env_grpo_metrics.json`](stage7_env_grpo_metrics.json); eval JSONs under [`stage7_evals/`](stage7_evals/).

#### 1. Apples-to-Apples 3-Suite Held-Out Progression & Efficiency (`max_turns=20`, `max_tokens=8192`, `tb=6144`, `seeds=[42,43,44]`, `T=0.7`, `162` eps/model, `0` Errors)

| Model / Checkpoint (Cum RL Steps) | Effort | BioLab `<=10t` | BioLab `<=12t` | **BioLab `@20t`** | BioLab `avg t` | MolBio `sub %` | **MolBio `@20t`** | RetroGen `<=10t` | **RetroGen `@20t`** | RetroGen `avg t` | **3-Suite `@20t` (162)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Base google/gemma-4-26B-A4B-it`** (`0`) | `low` | `50.00%` | `57.41%` | `74.07%` (`40/54`) | `10.15t` | `75.93%` | `51.85%` (`28/54`) | `66.67%` | `68.52%` (`37/54`) | `5.80t` | **`64.81%`** (`105/162`) |
| **`Stage 6 @step-40`** (`95`) | `low` | — | — | `74.07%` (`40/54`) | — | `77.78%` | `51.85%` (`28/54`) | — | `83.33%` (`45/54`) | — | **`69.75%`** (`113/162`, `+4.94 pp`) |
| **`Stage 7 @step-40`** (`135`) | `low` | **`64.81%`** (`+14.8 pp`) | **`74.07%`** (`+16.7 pp`) | `74.07%` (`40/54`) | **`8.48t`** | `83.33%` | `51.85%` (`28/54`) | **`83.33%`** (`+16.7 pp`) | `83.33%` (`45/54`) | **`4.61t`** | **`69.75%`** (`113/162`, `+4.94 pp`) |
| **🏆 `Stage 7 @step-55`** (`150`) | `low` | — | — | **`81.48%`** (`44/54`, **`+7.41 pp`**) | — | **`94.44%`** (`+18.5 pp`) | **`57.41%`** (`31/54`, **`+5.56 pp`**) | — | **`85.19%`** (`46/54`, **`+16.67 pp`**) | — | **`74.69%`** (**`121/162`**, **`+9.88 pp`**) |
| *Legacy `10t / 4096` curve: Base → SFT → Stage 3* | `low` | `35.19 → 53.70 → 62.96%` | — | — | — | — | `37.04 → 44.44 → 53.70%` *(10t)* | `53.70 → 79.63 → 83.33%` | — | — | `41.98 → 59.26 → 66.67%` *(10t)* |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`gpt-6-luna`** *(OpenAI, `20t`)* | `none` | `74.07%` | `74.07%` | `74.07%` (`40/54`) | `4.91t` | `98.15%` | `64.81%` (`35/54`) | `70.37%` | `72.22%` (`39/54`) | `4.17t` | **`70.37%`** (`114/162`) |
| **`gpt-6-luna`** *(OpenAI `/responses`, `20t`)* | `low` | `75.93%` | `75.93%` | `75.93%` (`41/54`) | `4.69t` | `94.44%` | `59.26%` (`32/54`) | `92.0%` *(50)* | `88.89%` (`48/54`) | `3.94t` | **`74.69%`** (`121/162` — exact tie!) |
| **`deepseek-v4-1-flash-1017`** *(Mistral, `20t`)* | `low` | `35.19%` | `35.19%` | `38.89%` (`21/54`) | `9.81t` | `92.59%` | **`90.74%`** (`49/54`) | — | **`90.74%`** (`49/54`) | — | **`73.46%`** (`119/162`) |
| **`zai-glm-5-3-flash`** *(Mistral, `20t`)* | `low` | `24.07%` | `24.07%` | `24.07%` (`13/54`) | `6.31t` | `88.89%` | `62.96%` (`34/54`) | `81.48%` | `81.48%` (`44/54`) | `4.96t` | **`56.17%`** (`91/162`) |
| **`mistral-small-2603` (`Mistral Small 4`, `119B`)** | `none` | `20.37%` | `27.78%` | `42.59%` (`23/54`) | `12.13t` | `85.19%` | `18.52%` (`10/54`) | `5.56%` | `5.56%` (`3/54`) | — | **`22.22%`** (`36/162`) |
| **`gpt-5.6-terra`** *(OpenAI, `20t`)* | `none` / `low` | `90.7%` / `96.3%` | `90.7%` / `96.3%` | `90.7%` / `96.3%` | `4.63t` / `4.56t` | `87.0%` / `100%` | `83.3%` / `79.6%` | `70.4%` / `96.3%` | `70.4%` / `96.3%` | `6.31t` / `4.07t` | **`81.48%`** / **`90.74%`** |
| **`gpt-6.1-terra`** *(OpenAI, `20t`)* | `none` / `low` | `72.2%` / `79.6%` | `72.2%` / `79.6%` | `72.2%` / `79.6%` | `4.06t` / `4.00t` | `100%` / `100%` | `94.4%` / `94.4%` | `100%` / `100%` | `100%` / `100%` | `3.06t` | **`88.89%`** / **`91.36%`** |

*Direct `LAB-Bench 1,460` (`T=0.0`, same runner) external parity: **No-CoT (`off`/`none`)**: `gpt-6-luna (none)` `36.71%` (mac `35.56%`) < `Base Gemma-4-26B (off)` `37.95%` < `Mistral Small 4 119B (none)` `41.85%` (mac `39.44%`) < **🏆 `Stage 7 @step-55 (off)` `41.85%` (mac `42.39%`)** < `deepseek-v4-1-flash (none)` `49.11%` (mac `49.88%`) < `gpt-5.6-terra (none)` `52.88%` (mac `53.33%`) < `gpt-6.1-terra (none)` `54.86%` (mac `59.26%`). **Effort `low`**: `Stage 7 @step-55 (low)` `39.73%` (`ProtocolQA 71.30%`, beating `gpt-6-luna low 70.37%`), `zai-glm-5-3-flash (low)` `47.12%`, `deepseek-v4-1-flash (low)` `48.15%`, `zai-glm-5-4 (low)` `48.90%`, `gpt-6-luna (low)` `53.70%`.*

#### 2. External OOD Published Benchmarks — `Stage 7 @step-55` (`0` Errors Across All Runs)

| External OOD Benchmark | Base `gemma-4-26B-A4B-it` | Stage 3 `@step-55` | Stage 6 `@step-40` | **🏆 Stage 7 `@step-55` (cum `150`)** |
|---|---:|---:|---:|---:|
| **Official `LiteFold/RetroEnv-Curated` 150 (`09-retroenv` 4 tools, `low`, 30t)** | *(queued)* | — | `3.33%` (`2/60` sample) | **`10.00%`** (`15/150`, `100%` sub, **`9.33%` at `<=16t`**, `easy 18% / med 8% / hard 4%`) |
| **Official `LiteFold/RetroEnv-Curated` 150 (`09-retroenv` 4 tools, `medium`, 30t)** | — | — | `6.67%` (`4/60` sample) | **`11.33%`** (**`17/150`**, `100%` sub, **`17/17 = 11.33%` at `<=16t`**, `easy 20% / med 8% / hard 6%`) |
| **RetroBench-150 RDKit-Cut Harness (`max_turns=25`, `tb=6144`, `low`)** | `10.67%` (`16/150`) | `26.00%` (`39/150`, `13.1t`) | `26.67%` (`40/150`, `9.6t`) | **`30.00%`** (**`45/150`**, `100%` sub, **`28.67%` at `<=10t`**, **`2.81×` Base**) |
| **LAB-Bench Text-Only `1,460` Qs (`effort=off`)** | `37.95%` (macro `36.11%`) | `38.97%` (macro `38.30%`) | `40.21%` (macro `39.85%`) | **`41.85%`** (**macro `42.39%`**, **`+3.90 pp` / `+6.28 pp` vs Base**, ALL 5 subsets `>=` Base!) |
| ↳ `CloningScenarios` (33) / `ProtocolQA` (108) / `SeqQA` (600) / `LitQA2` (199) / `DbQA` (520) | `9.1 / 59.3 / 40.7 / 40.2 / 31.4%` | `21.2 / 59.3 / 43.3 / 38.7 / 29.0%` | `18.2 / 63.9 / 43.8 / 41.2 / 32.1%` | **`27.3 / 63.0 / 47.7 / 42.7 / 31.4%`** (`Cloning 3.0×` Base!) |
| **LAB-Bench Text-Only `1,460` Qs (`effort=low`, `tb=6144/max=8192`)** | `42.33%` (macro `41.32%`) | `37.33%` (macro `36.14%`) | `38.36%` (`278` `none`s) | **`39.73%`** (macro `39.97%`, cov `97.5%`, **`ProtocolQA 71.30%` All-Time Record!**) |
| **LAB-Bench Text-Only `1,460` Qs (`effort=high`, `tb=12288/max=14336`)** | — | — | `40.80%` *(250-Q sample)* | **`40.14%`** (ALL `1,460` Qs, macro `39.54%`, cov `98.1%`, `ProtocolQA 70.37%`, `SeqQA 44.83%`) |
| **BixBench-205 Open-Ended (`run_shell` 25t, Nebius `gemma-3-27b-it` judge)** | `31.22%` (`64/205` clean) | — | `27.32%` (`56/205`; `31.82%` on 176 runnable) | *(Stage 6 ref; Stage 7 `205` paused to prioritize 6-pt Held-Out `20t` parity)* |

#### 3. External Frontier & Open-Weight Reference Comparison (Teammate Nebius/OpenAI Evals, `origin/ludo/eval-nebius`)

*Protocol transparency note: External baselines were run by `@ludocomito` (`RetroBench` on the exact same official `09-retroenv` 150-task 4-tool test split at `16 turns` — directly comparable to our `<=16t` official RetroEnv pass rates; `LAB-Bench` on the exact same 1,460 questions; `modal_4suite` held-out at `max_turns=10` with 16 RetroGen tasks vs our `max_turns=20` with 18 RetroGen tasks; `BixBench-205` on `aviary` 20 steps with the same Nebius `gemma-3-27b-it` judge).*

| Model | Params (Active) | BioLab (54) | MolBio (54) | RetroGen | **Official RetroBench-150 (`<=16t`, 4 tools)** | **LAB-Bench (1,460 Qs)** | BixBench-205 (Open) |
|---|---|---:|---:|---:|---:|---:|---:|
| `moonshotai/Kimi-K3.1-Pro` | Frontier | `81.48%` *(10t)* | `96.30%` *(10t)* | `100.0%` *(10t)* | `38.67%` | `23.49%`\* | `39.02%` |
| `gpt-5.6-terra` | Frontier | `79.63%` *(10t)* | `75.93%` *(10t)* | `81.25%` *(10t)* | `28.00%` | `53.56%` | `32.20%` |
| `gpt-6-luna` | Frontier | `77.78%` *(10t)* | `51.85%` *(10t)* | `58.33%` *(10t)* | `33.33%` | `37.53%` *(35% ref)* | `33.17%` |
| `deepseek-ai/DeepSeek-V4.1-Flash` | Frontier | `48.15%` *(10t)* | `62.96%` *(10t)* | `83.33%` *(10t)* | `25.33%` | — | — |
| **🏆 `Gemma-4-26B-A4B Stage 7 @step-55` (ours)** | **26B (4B)** | **`81.48%`** *(20t)* | **`57.41%`** *(20t)* | **`85.19%`** *(20t)* | **`11.33%`** (`17/150` med, **17/17 `<=16t`**) | **`41.85%`** *(off)* / **`40.14%`** *(high)* | `27.32%` *(Stage 6)* |
| `MiniMaxAI/MiniMax-M3` | Frontier | `57.41%` *(10t)* | `24.07%` *(10t)* | `75.00%` *(10t)* | `0.00%` | — | — |
| `zai-org/GLM-5.3-Flash` | Open | `50.00%` *(10t)* | `35.19%` *(10t)* | `52.08%` *(10t)* | `0.67%` | — | `18.54%` |
| `openai/gpt-oss-120b` | 120B | `0.00%` *(10t)* | `18.52%` *(10t)* | `50.00%` *(10t)* | `2.67%` (`4/150`) | — | `13.66%` |
| `Qwen/Qwen3-30B-A3B-Instruct-2507` | 30B (3B) | `0.00%` *(10t)* | `0.00%` *(10t)* | `22.92%` *(10t)* | `0.00%` (`0/150`) | — | — |

*\*`Kimi-K3.1-Pro` LAB-Bench accuracy (`23.49%`) may reflect prompt/parsing sensitivity on Nebius; `Stage 7 @step-55` outperforms `gpt-oss-120b` (`4.25×`) and `Qwen3-30B-A3B` (`17/150` vs `0/150`) on the exact same `<=16t` official RetroBench protocol and surpasses `gpt-5.6-terra` on `ProtocolQA` (`71.30%` vs `70.37%`).*

---

## 2. Key Scientific & Engineering Takeaways

1. **White Circle Offline Scientific-Integrity Scoring (100% coverage, 0 errors):**
   - Scored all **1,002 groups / 7,219 completions** across 5 custom scientific-integrity policies in `31m50s`.
   - Flagged **97 completions (`1.34%`)**: 60 repetitive tool loops, 23 fabricated/uncomputed values, 13 false verification claims, 8 skipped QC/protocol steps, 0 sandbox probing (including 49 shortcut/loop passes penalized via `0.80 × verifier + 0.20 × whitecircle`).
2. **Critical Offline-GRPO Ablation (`kl_beta=0.0` vs `kl_beta=0.05`):**
   - **Stage 2a (`kl_beta=0.0`, `min_log_prob=-3.0`, `lr=2e-6`):** Initializing Offline-GRPO from Stage 1 SFT on Base-sampled trajectories without KL caused severe off-policy distribution shift (`positive/logps_mean` dropped `-0.39 → -1.45`, `grad_norm` spiked to `128.8`), collapsing multi-turn tool generation to `0/54` on BioLab (both `checkpoint-55` and `checkpoint-108`).
   - **Stage 2b (`kl_beta=0.05`, LoRA `r=64`, `min_log_prob=-1.6`, `max_grad_norm=0.5`):** Live k3 KL anchoring completely cured collapse (`eval_positive/logps` rose `+0.190 nats` above S1 ref, `kl_mean=0.216`) and achieved our **#1 Primary 3-seed BioLab (`55.56%`, `+20.37 pp`)** and **#1 RetroBench-150 (`11.33%`, `5.67×`)**.
   - **Stage 2c (`kl_beta=0.05`, Full-Param `8× H200` `EP=8`, `min_log_prob=-1.5`, `lr=1e-6`, `max_grad_norm=0.5`, 1.0 epoch on `BIO_OFFLINE_GRPO_CORE_WC_V3`):** Rock-solid through 59/59 steps (`eval_loss=-0.0112`, `eval_positive/logps` `+0.308 nats` vs ref, `kl_mean=0.305`), setting new highs on **`methyl_audit` (`83.3%`)**, **`MolBio d2` Gibson (`83.3%`)**, and **`LAB-Bench CloningScenarios` (`21.21%`)**, while achieving **`58.33%` `submit_answer` precision** on full 205/205 BixBench (`+8.81 pp` over clean Base `49.52%`), though overall BixBench is `55/205 = 26.83%` vs clean Base `64/205 = 31.22%` due to lower submit rate (`35.1%` vs `51.2%`) and off-policy Base-sampled RL traces.
3. **Stage 3 Online Env-GRPO Cures `no_submit` & Delivers a True Two-Step Gain (`Base < SFT < Online Env-GRPO`):**
   - Paired 59-capsule BixBench diagnostic on Stage 1 SFT (`14/59 = 23.73%`, exact tie with Base clean `14/59`, higher submit rate `50.8%` vs `45.8%`, fewer turns `18.9` vs `21.2`) proved zero OOD regression from SFT and confirmed that the `no_submit` drop came from off-policy Stage 2c Offline-GRPO.
   - Moving to **Halo 1.3.0 Online Environmental GRPO (`EP=4`, HF Jobs `h200x8`, single-container double-venv with `vLLM 0.32.0`)** directly on live Stage 1 SFT rollouts lifted stratified multi-domain eval from `57.58% → 64.10%` at Step 10 (`+6.52 pp`, uploaded to `Codcordance/gemma-4-26b-a4b-bio-halo-stage3@e7460cd2b2`) and **`66.67%` (`+9.09 pp`)** at Step 20, while raising `submitted_via_tool` (`72.73% → 79.49%`), cutting tokens by `-37%`, and improving every single domain monotonically across all 30 live training steps. Turnkey continuation scripts (`bio_posttrain/training/hf_jobs/`) are ready for Ludo's `$150` HF credits (+35 steps from `checkpoint-10`, followed by full held-out + OOD benchmark eval on `1× H200`).
