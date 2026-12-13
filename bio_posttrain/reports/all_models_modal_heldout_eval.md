# 4-Domain Held-Out Evaluation Leaderboard (Modal)

- **Date:** 2026-12-12
- **Evaluation Split:** Strictly held-out ranges (`BioLab >= 90000`, `MolBio >= 91000`, `RetroGen >= 180`, `ChemOpt >= 150`; 68 tasks × 3 rollouts = 204 rollouts per model; 0 contamination)
- **Settings:** `n_rollouts=3` (`--seeds 42,43,44`), `temperature=0.7`, `max_turns=10` (`reasoning_effort=none` for OpenAI `gpt-6-luna` and `gpt-5.6-terra` on `/v1/chat/completions`)

## Overall Pass@1 Leaderboard (204 Rollouts Across 4 Suites)

| Rank | Model | Provider | BioLab (54) | MolBio (54) | RetroGen (48) | ChemOpt (48) | **Total (204)** | Est. Modal Cost |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | **`moonshotai/Kimi-K3.1-Pro`** | Nebius | 44 (81.5%) | **52 (96.3%)** | **48 (100.0%)** | **29 (60.4%)** | **173 (84.8%)** | \$0.3140 |
| 2 | **`gpt-5.6-terra`** (`eff=none`) | OpenAI | 43 (79.6%) | 41 (75.9%) | 39 (81.2%) | 12 (25.0%) | **135 (66.2%)** | \$0.1066 |
| 3 | **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** | Nebius | 26 (48.1%) | 34 (63.0%) | 40 (83.3%) | 19 (39.6%) | **119 (58.3%)** | \$0.9468 |
| 4 | **`gpt-6-luna`** (`eff=none`) | OpenAI | 42 (77.8%) | 28 (51.9%) | 28 (58.3%) | 10 (20.8%) | **108 (52.9%)** | \$0.1013 |
| 5 | **`MiniMaxAI/MiniMax-M3`** | Nebius | 31 (57.4%) | 13 (24.1%) | 36 (75.0%) | 13 (27.1%) | **93 (45.6%)** | \$0.1863 |
| 6 | **`zai-org/GLM-5.3-Flash`** | Nebius | 27 (50.0%) | 19 (35.2%) | 25 (52.1%) | 17 (35.4%) | **88 (43.1%)** | \$0.6912 |
| 7 | **`openai/gpt-oss-120b`** | Nebius | 0 (0.0%) | 10 (18.5%) | 24 (50.0%) | 14 (29.2%) | **48 (23.5%)** | \$0.1284 |
| 8 | **`Qwen/Qwen3-30B-A3B-Instruct-2507`** | Nebius | 0 (0.0%) | 0 (0.0%) | 11 (22.9%) | 5 (10.4%) | **16 (7.8%)** | \$0.4792 |

## Notes

- `Qwen3.8-2.4T-A95B` was not available on Nebius Token Factory (`https://api.tokenfactory.nebius.com/v1/models`) and was skipped.
- Individual per-task reports for the earlier baselines are in [qwen3_30b_nebius_heldout_eval.md](qwen3_30b_nebius_heldout_eval.md) and [gpt_oss_120b_nebius_heldout_eval.md](gpt_oss_120b_nebius_heldout_eval.md).
