# Unified Bio & Chem Benchmark Report — `Qwen/Qwen3-30B-A3B-Instruct-2507`

- **Generated:** `2026-12-08 20:16 UTC`
- **Model:** `Qwen/Qwen3-30B-A3B-Instruct-2507` (`Qwen3-30B-A3B`)
- **Provider:** Nebius Token Factory (`https://api.tokenfactory.nebius.com/v1`)
- **BixBench Open-Ended Judge:** `google/gemma-3-27b-it` (Nebius Token Factory)
- **Per-Benchmark JSON Outputs:** [`results/per_benchmark/`](per_benchmark/) (`bixbench.json`, `retrobench.json`, `biolab.json`, `molbio.json`, `retrogen.json`, `chemopt.json`)

---

## 1. Executive Summary Across All 6 Benchmarks

| Benchmark | Mode / Split | Tasks | Primary Metric | Score | Secondary Metric | JSON |
|---|---|---:|---|---:|---|---|
| **BixBench** | Agentic (Docker, 20 steps) | 205 *(182 completed)* | Open-Ended Acc | **11.7%** (`24/205`) | MCQ w/ Refusal: 13.2% · MCQ w/o Refusal: 22.4% | [`bixbench.json`](per_benchmark/bixbench.json) |
| **BixBench** | Zero-Shot Baseline | 205 | Open-Ended Acc | **6.8%** (`14/205`) | MCQ w/ Refusal: 14.6% · MCQ w/o Refusal: 36.6% | [`bixbench.json`](per_benchmark/bixbench.json) |
| **RetroBench (`09-retroenv`)** | `test` (16 turns, full tools) | 150 | Pass@1 | **0.0%** (`0/150`) | Exact Route: 0.0% · Mean Reward: `0.110` | [`retrobench.json`](per_benchmark/retrobench.json) |
| **BioLab** *(halo-private)* | Held-out (`>=90000`, 3 rollouts) | 18 | Pass@1 / Pass@3 | **0.0% / 0.0%** | `0/54` rollouts · `0/18` tasks · avg `9.85` turns | [`biolab.json`](per_benchmark/biolab.json) |
| **MolBio** *(halo-private)* | Held-out (`>=91000`, 3 rollouts) | 18 | Pass@1 / Pass@3 | **0.0% / 0.0%** | `0/54` rollouts · `0/18` tasks · avg `9.83` turns | [`molbio.json`](per_benchmark/molbio.json) |
| **RetroGen** *(halo-private)* | Held-out (`>=180`, 3 rollouts) | 16 | Pass@1 / Pass@3 | **22.9% / 25.0%** | `11/48` rollouts · `4/16` tasks · avg `7.21` turns | [`retrogen.json`](per_benchmark/retrogen.json) |
| **ChemOpt** *(halo-private)* | Held-out (`>=150`, 3 rollouts) | 16 | Pass@1 / Pass@3 | **10.4% / 18.8%** | `5/48` rollouts · `3/16` tasks · avg `9.75` turns | [`chemopt.json`](per_benchmark/chemopt.json) |

---

## 2. BixBench (Computational Biology — 205 Questions / 60 Capsules)

- **Agentic environment:** Native `linux/amd64` Docker (`bixbench-amd64:latest`, matching `futurehouse/bixbench:aviary-notebook-env` Python/R/Bioconductor packages) on Hetzner (`max_steps=20`, `temperature=0.7`, `avoid_images=true`, `tool_choice=auto`, `900s` per-task cap).
- **Completion:** `182/205` trajectories saved (`71` explicitly called `submit_answer`, `111` reached the 20-step budget; mean `15.13` actions/task). The remaining `23` tasks errored (`22` `TimeoutError` at 15 min, `1` `BadRequestError` from image output) and are counted as `0` in the `205`-question denominator per BixBench paper convention.

| Mode | Denominator | Open-Ended Acc (95% CI) | MCQ w/ Refusal Acc (95% CI) | MCQ w/ Refusal Prec / Cov | MCQ w/o Refusal Acc (95% CI) |
|---|---:|---:|---:|---:|---:|
| **Agentic (Paper Protocol)** | 205 | **11.7%** [8.0%, 16.8%] (`24/205`) | **13.2%** [9.2%, 18.5%] (`27/205`) | 39.7% / 33.2% | **22.4%** [17.3%, 28.6%] (`46/205`) |
| **Agentic (Completed Only)** | 182 | 13.2% [9.0%, 18.9%] (`24/182`) | 14.8% [10.4%, 20.7%] (`27/182`) | 39.7% / 37.4% | 25.3% [19.5%, 32.0%] (`46/182`) |
| **Zero-Shot Baseline** | 205 | **6.8%** [4.1%, 11.1%] (`14/205`) | **14.6%** [10.4%, 20.1%] (`30/205`) | 49.2% / 29.8% | **36.6%** [30.3%, 43.4%] (`75/205`) |

---

## 3. RetroBench (`09-retroenv`, `LiteFold/RetroEnv-Curated` `test` Split — 150 Tasks)

- **Settings:** `attempts=1`, `max_turns=16`, `max_tool_calls=32`, `toolset=full`, `temperature=0.0`, `tool_choice=auto`, `thinking=default`.

| Tasks | Pass@1 (95% CI) | Exact Route | Mean Reward | Parse / Struct / Constraints | Steps / Stock | Avg Tool Calls | No-Emit Rate | Refused | Tokens (Prompt / Comp) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 150/150 | **0.0%** [0.0%, 2.5%] | 0.0% | **0.110** | 0.30 / 0.29 / 0.29 | 0.06 / 0.19 | 15.1 | 70.0% | 0.0% | 14,286,517 / 237,051 |

### RetroBench Breakdown by Difficulty Tier

| Tier | Tasks | Pass@1 | Exact Route | Mean Reward | Avg Tool Calls |
|---|---:|---:|---:|---:|---:|
| `easy` | 50 | 0.0% | 0.0% | 0.135 | 15.2 |
| `medium` | 50 | 0.0% | 0.0% | 0.097 | 14.9 |
| `hard` | 50 | 0.0% | 0.0% | 0.097 | 15.1 |

---

## 4. Halo-Private 4-Domain Held-Out Suites (`BioLab`, `MolBio`, `RetroGen`, `ChemOpt`)

- **Settings:** Modal backend (`bio_posttrain/eval/run_heldout_eval.py --backend modal`), `n_rollouts=3` (`--seeds 42,43,44`), `temperature=0.7`, `max_turns=10`, strictly held-out evaluation ranges (0 contamination).

### Suite Summary

| Suite | Tasks | Pass@1 (Rollouts) | Pass@3 (Tasks) | Avg Turns | API Errors | Prompt Tokens | Completion Tokens | Est. Modal Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BioLab** | 18 | 0/54 (0.0%) | 0/18 (0.0%) | 9.85 | 0 | 1,167,537 | 49,556 | \$0.0315 |
| **MolBio** | 18 | 0/54 (0.0%) | 0/18 (0.0%) | 9.83 | 0 | 3,622,406 | 706,122 | \$0.2613 |
| **RetroGen** | 16 | 11/48 (22.9%) | 4/16 (25.0%) | 7.21 | 0 | 653,146 | 42,376 | \$0.0183 |
| **ChemOpt** | 16 | 5/48 (10.4%) | 3/16 (18.8%) | 9.75 | 0 | 1,593,840 | 52,807 | \$0.1681 |
| **Total (4/4)** | **68** | **16/204 (7.8%)** | **7/68 (10.3%)** | — | **0** | **7,036,929** | **850,861** | **\$0.4792** |

### Per-Family Breakdown (18 Families)

| Suite | Family | Tasks | Pass@1 (Rollouts) | Pass@3 (Tasks) |
|---|---|---:|---:|---:|
| BioLab | `remy_v5_flow_audit` | 3 | 0/9 (0.0%) | 0/3 (0.0%) |
| BioLab | `remy_v5_methyl_audit` | 3 | 0/9 (0.0%) | 0/3 (0.0%) |
| BioLab | `remy_v6_hic_audit` | 3 | 0/9 (0.0%) | 0/3 (0.0%) |
| BioLab | `remy_v6_paired_splicing` | 3 | 0/9 (0.0%) | 0/3 (0.0%) |
| BioLab | `remy_v7_flow_comp_v2` | 3 | 0/9 (0.0%) | 0/3 (0.0%) |
| BioLab | `remy_v7_scrna_de_audit` | 3 | 0/9 (0.0%) | 0/3 (0.0%) |
| MolBio | `amp_peptide_design` | 3 | 0/9 (0.0%) | 0/3 (0.0%) |
| MolBio | `codon_optimization_cloning` | 3 | 0/9 (0.0%) | 0/3 (0.0%) |
| MolBio | `crispr_grna_hdr_design` | 3 | 0/9 (0.0%) | 0/3 (0.0%) |
| MolBio | `gibson_four_fragment_remy_v3` | 3 | 0/9 (0.0%) | 0/3 (0.0%) |
| MolBio | `multiplex_pcr_remy_v5` | 3 | 0/9 (0.0%) | 0/3 (0.0%) |
| MolBio | `pcr_primer_design` | 3 | 0/9 (0.0%) | 0/3 (0.0%) |
| RetroGen | `retro_green_multi_excl_hard` | 8 | 5/24 (20.8%) | 2/8 (25.0%) |
| RetroGen | `retro_partner_blind_hard` | 8 | 6/24 (25.0%) | 2/8 (25.0%) |
| ChemOpt | `cns_bbb_safety` | 4 | 0/12 (0.0%) | 0/4 (0.0%) |
| ChemOpt | `cns_herg_bbb` | 4 | 3/12 (25.0%) | 2/4 (50.0%) |
| ChemOpt | `detox_ames_cyp3a4` | 4 | 0/12 (0.0%) | 0/4 (0.0%) |
| ChemOpt | `metab_shield_scaffoldhop` | 4 | 2/12 (16.7%) | 1/4 (25.0%) |

### Finish Reasons & Failure Diagnosis

- **BioLab** (54 rollouts, 0 API errors): `prose_final`: 23, `max_turns`: 22, `submit_answer`: 9
- **MolBio** (54 rollouts, 0 API errors): `submit_design`: 37, `max_turns`: 11, `no_submit`: 6
- **RetroGen** (48 rollouts, 0 API errors): `emit_route`: 33, `max_turns`: 15
- **ChemOpt** (48 rollouts, 0 API errors): `submit_candidate`: 26, `max_turns`: 22

---

## 5. Key Cross-Benchmark Takeaways

1. **BixBench Open-Ended Lift:** Agentic notebook execution nearly doubled open-ended accuracy over zero-shot (`6.8%` → `11.7%`, and `33.8%` conditional on submitting an answer), though `111/182` completed runs exhausted the 20-step budget without calling `submit_answer` and `22` hit the 15-minute timeout.
2. **Retrosynthesis Gap (`RetroGen` vs `RetroBench`):** On the 10-turn `RetroGen` held-out suite, `Qwen3-30B-A3B` solved `22.9%` pass@1 (`25.0%` pass@3) and emitted routes in `68.8%` (`33/48`) of rollouts. On the stricter `09-retroenv` (`RetroBench`, 150 tasks, PaRoutes library + 102k stock verification), it hit `0.0%` pass@1 (`0.110` mean reward) primarily because `70.0%` of episodes never called `emit_routes` before the 16-turn budget.
3. **Multi-Turn Bio / Design Struggles:** Across `BioLab` (`0/54`) and `MolBio` (`0/54`), the model frequently stopped with prose (`23/54` in BioLab) or failed strict verifier checks (`37/54` submitted designs in MolBio), while showing partial traction on medicinal chemistry optimization (`ChemOpt`: `10.4%` pass@1, `18.8%` pass@3, led by `cns_herg_bbb` at `50.0%` pass@3).
