# Combined Bio-Chem Benchmark Report (Modal 4-Suite + RetroBench + BixBench)

- **Date:** 2026-12-12
- **Modal 4-Suite Held-Out Split:** 68 tasks × 3 rollouts = 204 rollouts per model (`BioLab >= 90000`, `MolBio >= 91000`, `RetroGen >= 180`, `ChemOpt >= 150`; 0 contamination).
- **RetroBench (`test`, 150 tasks):** OpenEnv v2, 16 model turns, full toolset, tool budget 32.
- **BixBench Agentic (205 tasks):** Docker `bixbench-amd64:latest`, `max_steps=20`, open-answer graded with `google/gemma-3-27b-it`.

## Unified Leaderboard (All 8 Models)

| Model | Provider | BioLab (54) | MolBio (54) | RetroGen (48) | ChemOpt (48) | **Modal Total (204)** | **RetroBench Pass@1 (150)** | **BixBench Agentic (205)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`moonshotai/Kimi-K3.1-Pro`** | Nebius | 44 (81.5%) | **52 (96.3%)** | **48 (100.0%)** | **29 (60.4%)** | **173 (84.8%)** | **38.7%** (150/150, 8.7% exact) | **39.0%** (80/205, 153 graded; MCQ 50.7%) |
| **`gpt-5.6-terra`** | OpenAI | 43 (79.6%) | 41 (75.9%) | 39 (81.2%) | 12 (25.0%) | **135 (66.2%)** | **28.0%** (150/150, 3.3% exact) | **32.2%** (66/205, 199 graded) |
| **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** | Nebius | 26 (48.1%) | 34 (63.0%) | 40 (83.3%) | 19 (39.6%) | **119 (58.3%)** | **25.3%** (150/150, 2.7% exact) | 1.5% *(18/205 partial; queued)* |
| **`gpt-6-luna`** | OpenAI | 42 (77.8%) | 28 (51.9%) | 28 (58.3%) | 10 (20.8%) | **108 (52.9%)** | **33.3%** (150/150, 5.3% exact) | **33.2%** (68/205, 197 graded) |
| **`MiniMaxAI/MiniMax-M3`** | Nebius | 31 (57.4%) | 13 (24.1%) | 36 (75.0%) | 13 (27.1%) | **93 (45.6%)** | 0.0% (150/150) | 8.8% *(80/205 partial)* |
| **`zai-org/GLM-5.3-Flash`** | Nebius | 27 (50.0%) | 19 (35.2%) | 25 (52.1%) | 17 (35.4%) | **88 (43.1%)** | 0.7% (150/150) | **18.5%** (38/205, 109 graded) |
| **`openai/gpt-oss-120b`** | Nebius | 0 (0.0%) | 10 (18.5%) | 24 (50.0%) | 14 (29.2%) | **48 (23.5%)** | 2.7% (150/150) | **13.7%** (195/205) |
| **`Qwen/Qwen3-30B-A3B-Instruct-2507`** | Nebius | 0 (0.0%) | 0 (0.0%) | 11 (22.9%) | 5 (10.4%) | **16 (7.8%)** | 0.0% (150/150) | — |

## Notes & Blockers
- `Qwen3.8-2.4T-A95B` was not available on Nebius Token Factory (`https://api.tokenfactory.nebius.com/v1/models`).
- **Nebius budget exhausted (`402 Payment Required`)** during `kimi-k3.1-pro` BixBench Agentic and `gemma-3-27b-it` grading.
- **OpenAI BixBench (`gpt-5.6-terra`, `gpt-6-luna`):** `scripts/run_bixbench.py` on Hetzner #1 sends `max_tokens` in `litellm_params`, which OpenAI rejects (`Use 'max_completion_tokens' instead`).
- Raw pulled Hetzner summaries are stored locally under `/tmp/hetzner-bio-bench-results/` (`h1/` and `h2/`).
