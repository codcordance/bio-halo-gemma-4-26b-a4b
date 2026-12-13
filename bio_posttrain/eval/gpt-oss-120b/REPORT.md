# Complete Bio & Chem Benchmark Report — `openai/gpt-oss-120b`

- **Generated:** `2026-12-08 23:25 UTC`
- **Model:** `openai/gpt-oss-120b`
- **Provider:** Nebius Token Factory (`https://api.tokenfactory.nebius.com/v1`)
- **BixBench Open-Ended Judge:** `google/gemma-3-27b-it` (Nebius Token Factory)
- **Folder Contents:** `REPORT.md`, [`bixbench.json`](bixbench.json), [`retrobench.json`](retrobench.json), [`biolab.json`](biolab.json), [`molbio.json`](molbio.json), [`retrogen.json`](retrogen.json), [`chemopt.json`](chemopt.json)

---

## 1. Executive Summary Across All 6 Benchmarks

| Benchmark | Mode / Split | Tasks | Primary Metric | Score | Secondary Metric | JSON |
|---|---|---:|---|---:|---|---|
| **BixBench** | Agentic (Docker, 20 steps) | 205 *(195 completed)* | Open-Ended Acc | **13.7%** (`28/205`) | MCQ w/ Refusal: **25.9%** (76.8% prec) · MCQ w/o Refusal: **47.8%** | [`bixbench.json`](bixbench.json) |
| **RetroBench (`09-retroenv`)** | `test` (16 turns, full tools) | 150 | Pass@1 | **2.7%** (`4/150`) | Exact Route: 0.0% · Mean Reward: **0.305** · No-Emit: 24.7% | [`retrobench.json`](retrobench.json) |
| **BioLab** *(halo-private)* | Held-out (`>=90000`, 3 rollouts) | 18 | Pass@1 / Pass@3 | **0.0% / 0.0%** | `0/54` rollouts · `0/18` tasks · avg `10.00` turns | [`biolab.json`](biolab.json) |
| **MolBio** *(halo-private)* | Held-out (`>=91000`, 3 rollouts) | 18 | Pass@1 / Pass@3 | **18.5% / 38.9%** | `10/54` rollouts · `7/18` tasks · avg `9.89` turns | [`molbio.json`](molbio.json) |
| **RetroGen** *(halo-private)* | Held-out (`>=180`, 3 rollouts) | 16 | Pass@1 / Pass@3 | **50.0% / 50.0%** | `24/48` rollouts · `8/16` tasks · avg `6.50` turns | [`retrogen.json`](retrogen.json) |
| **ChemOpt** *(halo-private)* | Held-out (`>=150`, 3 rollouts) | 16 | Pass@1 / Pass@3 | **29.2% / 43.8%** | `14/48` rollouts · `7/16` tasks · avg `9.21` turns | [`chemopt.json`](chemopt.json) |

---

## 2. BixBench Agentic (205 Questions / 60 Capsules)

- **Environment:** Native `linux/amd64` Docker (`bixbench-amd64:latest`) on Hetzner (`max_steps=20`, `temperature=0.7`, `max_tokens=8192`, `avoid_images=true`, `tool_choice=auto`, `900s` per-task cap).
- **Completion:** `195/205` completed (`64` explicitly called `submit_answer`; mean `16.57` actions/task). Errors: `9` `TimeoutError`, `1` `BadRequestError` (counted as `0` in the `205`-question denominator).

| View | Denominator | Open-Ended Acc (95% CI) | MCQ w/ Refusal Acc (95% CI) | MCQ Prec / Cov | MCQ w/o Refusal Acc (95% CI) |
|---|---:|---:|---:|---:|---:|
| **Paper Protocol** | 205 | **13.7%** [9.6%, 19.0%] (`28/205`) | **25.9%** [20.3%, 32.2%] (`53/205`) | 76.8% / 33.7% | **47.8%** [41.1%, 54.6%] (`98/205`) |
| **Completed Only** | 195 | 14.4% [10.1%, 20.0%] (`28/195`) | 27.2% [21.4%, 33.8%] (`53/195`) | 76.8% / 35.4% | 50.3% [43.3%, 57.2%] (`98/195`) |

---

## 3. RetroBench (`09-retroenv`, `test` Split — 150 Tasks)

| Tasks | Pass@1 (95% CI) | Exact Route | Mean Reward | Parse / Struct / Constraints | Steps / Stock | Avg Tool Calls | No-Emit | Tokens (Prompt / Comp) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 150/150 | **2.7%** [1.0%, 6.7%] | 0.0% | **0.305** | 0.75 / 0.67 / 0.72 | 0.17 / 0.66 | 15.3 | 24.7% | 4,911,424 / 2,836,959 |

### Breakdown by Difficulty Tier

| Tier | Tasks | Pass@1 | Exact Route | Mean Reward | Avg Tool Calls |
|---|---:|---:|---:|---:|---:|
| `easy` | 50 | 6.0% | 0.0% | 0.360 | 15.2 |
| `medium` | 50 | 2.0% | 0.0% | 0.266 | 15.1 |
| `hard` | 50 | 0.0% | 0.0% | 0.289 | 15.6 |

---

## 4. Halo-Private 4-Domain Held-Out Suites (`BioLab`, `MolBio`, `RetroGen`, `ChemOpt`)

- **Settings:** Modal backend (`bio_posttrain/eval/run_heldout_eval.py --backend modal`), `n_rollouts=3` (`--seeds 42,43,44`), `temperature=0.7`, `max_turns=10`, `reasoning_effort=low`.

| Suite | Tasks | Pass@1 (Rollouts) | Pass@3 (Tasks) | Avg Turns | API Errors | Prompt Tokens | Completion Tokens | Est. Modal Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BioLab** | 18 | 0/54 (0.0%) | 0/18 (0.0%) | 10.00 | 0 | 1,445,587 | 211,558 | \$0.0114 |
| **MolBio** | 18 | 10/54 (18.5%) | 7/18 (38.9%) | 9.89 | 0 | 1,811,227 | 338,114 | \$0.0314 |
| **RetroGen** | 16 | 24/48 (50.0%) | 8/16 (50.0%) | 6.50 | 0 | 347,593 | 307,298 | \$0.0153 |
| **ChemOpt** | 16 | 14/48 (29.2%) | 7/16 (43.8%) | 9.21 | 0 | 1,267,972 | 150,375 | \$0.0704 |
| **Total (4/4)** | **68** | **48/204 (23.5%)** | **22/68 (32.4%)** | — | **0** | **4,872,379** | **1,007,345** | **\$0.1285** |

### Per-Family Breakdown (18 Families)

| Suite | Family | Tasks | Pass@1 (Rollouts) | Pass@3 (Tasks) |
|---|---|---:|---:|---:|
| BioLab | `remy_v5_flow_audit` | 3 | 0/9 (0.0%) | 0/3 (0.0%) |
| BioLab | `remy_v5_methyl_audit` | 3 | 0/9 (0.0%) | 0/3 (0.0%) |
| BioLab | `remy_v6_hic_audit` | 3 | 0/9 (0.0%) | 0/3 (0.0%) |
| BioLab | `remy_v6_paired_splicing` | 3 | 0/9 (0.0%) | 0/3 (0.0%) |
| BioLab | `remy_v7_flow_comp_v2` | 3 | 0/9 (0.0%) | 0/3 (0.0%) |
| BioLab | `remy_v7_scrna_de_audit` | 3 | 0/9 (0.0%) | 0/3 (0.0%) |
| MolBio | `amp_peptide_design` | 3 | 2/9 (22.2%) | 1/3 (33.3%) |
| MolBio | `codon_optimization_cloning` | 3 | 3/9 (33.3%) | 3/3 (100.0%) |
| MolBio | `crispr_grna_hdr_design` | 3 | 0/9 (0.0%) | 0/3 (0.0%) |
| MolBio | `gibson_four_fragment_remy_v3` | 3 | 5/9 (55.6%) | 3/3 (100.0%) |
| MolBio | `multiplex_pcr_remy_v5` | 3 | 0/9 (0.0%) | 0/3 (0.0%) |
| MolBio | `pcr_primer_design` | 3 | 0/9 (0.0%) | 0/3 (0.0%) |
| RetroGen | `retro_green_multi_excl_hard` | 8 | 0/24 (0.0%) | 0/8 (0.0%) |
| RetroGen | `retro_partner_blind_hard` | 8 | 24/24 (100.0%) | 8/8 (100.0%) |
| ChemOpt | `cns_bbb_safety` | 4 | 6/12 (50.0%) | 3/4 (75.0%) |
| ChemOpt | `cns_herg_bbb` | 4 | 6/12 (50.0%) | 3/4 (75.0%) |
| ChemOpt | `detox_ames_cyp3a4` | 4 | 0/12 (0.0%) | 0/4 (0.0%) |
| ChemOpt | `metab_shield_scaffoldhop` | 4 | 2/12 (16.7%) | 1/4 (25.0%) |

### Finish Reasons & Failure Diagnosis

- **BioLab** (54 rollouts, 0 API errors): `max_turns`: 51, `prose_final`: 3
- **MolBio** (54 rollouts, 0 API errors): `max_turns`: 42, `submit_design`: 12
- **RetroGen** (48 rollouts, 0 API errors): `emit_route`: 25, `max_turns`: 20, `no_emit`: 3
- **ChemOpt** (48 rollouts, 0 API errors): `max_turns`: 34, `submit_candidate`: 14
