# Benchmark Report: `MiniMaxAI/MiniMax-M3`

- **Provider:** Nebius Token Factory (https://api.tokenfactory.nebius.com/v1)
- **Generated:** 2026-12-13T19:36:31.109622+00:00

## 4-Domain Held-Out Suites (Modal, 3 Rollouts)

| Suite | Pass@1 (Rollouts) | Pass@3 (Tasks) |
|---|---:|---:|
| **BioLab** | 31/54 (57.4%) | 14/18 (77.8%) |
| **MolBio** | 13/54 (24.1%) | 8/18 (44.4%) |
| **RetroGen** | 36/48 (75.0%) | 14/16 (87.5%) |
| **ChemOpt** | 13/48 (27.1%) | 6/16 (37.5%) |
| **Total (4/4)** | **93/204 (45.6%)** | **42/68 (61.8%)** |

## External Benchmarks

- **RetroBench (`test`, 150 tasks):** **0.0% Pass@1** (0.0% exact route, mean reward `0.0007`)
