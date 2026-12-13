# Benchmark Report: `deepseek-ai/DeepSeek-V4.1-Flash-1017`

- **Provider:** Nebius Token Factory (https://api.tokenfactory.nebius.com/v1)
- **Generated:** 2026-12-13T19:36:31.109622+00:00

## 4-Domain Held-Out Suites (Modal, 3 Rollouts)

| Suite | Pass@1 (Rollouts) | Pass@3 (Tasks) |
|---|---:|---:|
| **BioLab** | 26/54 (48.1%) | 13/18 (72.2%) |
| **MolBio** | 34/54 (63.0%) | 17/18 (94.4%) |
| **RetroGen** | 40/48 (83.3%) | 14/16 (87.5%) |
| **ChemOpt** | 19/48 (39.6%) | 9/16 (56.2%) |
| **Total (4/4)** | **119/204 (58.3%)** | **53/68 (77.9%)** |

## External Benchmarks

- **RetroBench (`test`, 150 tasks):** **25.3% Pass@1** (2.7% exact route, mean reward `0.394`)
