# Benchmark Report: `zai-org/GLM-5.3-Flash`

- **Provider:** Nebius Token Factory (https://api.tokenfactory.nebius.com/v1)
- **Generated:** 2026-12-13T19:36:31.109622+00:00

## 4-Domain Held-Out Suites (Modal, 3 Rollouts)

| Suite | Pass@1 (Rollouts) | Pass@3 (Tasks) |
|---|---:|---:|
| **BioLab** | 27/54 (50.0%) | 15/18 (83.3%) |
| **MolBio** | 19/54 (35.2%) | 11/18 (61.1%) |
| **RetroGen** | 25/48 (52.1%) | 10/16 (62.5%) |
| **ChemOpt** | 17/48 (35.4%) | 8/16 (50.0%) |
| **Total (4/4)** | **88/204 (43.1%)** | **44/68 (64.7%)** |

## External Benchmarks

- **RetroBench (`test`, 150 tasks):** **0.7% Pass@1** (0.0% exact route, mean reward `0.0166`)
- **BixBench Agentic (205 tasks):** **18.5% open-answer accuracy** (`38/205`, `109` graded, `mean_actions=16.77`)
