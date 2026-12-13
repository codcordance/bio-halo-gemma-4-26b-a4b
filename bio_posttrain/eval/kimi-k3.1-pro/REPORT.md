# Benchmark Report: `moonshotai/Kimi-K3.1-Pro`

- **Provider:** Nebius Token Factory (https://api.tokenfactory.nebius.com/v1)
- **Generated:** 2026-12-13T19:36:31.109622+00:00

## 4-Domain Held-Out Suites (Modal, 3 Rollouts)

| Suite | Pass@1 (Rollouts) | Pass@3 (Tasks) |
|---|---:|---:|
| **BioLab** | 44/54 (81.5%) | 17/18 (94.4%) |
| **MolBio** | 52/54 (96.3%) | 18/18 (100.0%) |
| **RetroGen** | 48/48 (100.0%) | 16/16 (100.0%) |
| **ChemOpt** | 29/48 (60.4%) | 13/16 (81.2%) |
| **Total (4/4)** | **173/204 (84.8%)** | **64/68 (94.1%)** |

## External Benchmarks

- **RetroBench (`test`, 150 tasks):** **38.7% Pass@1** (8.7% exact route, mean reward `0.5484`)
- **BixBench Agentic (205 tasks):** **39.0% open-answer accuracy** (`80/205`, `153` graded, `mean_actions=12.52`)
- **LAB-Bench Text-Only (1,460 Qs):** **23.5% accuracy** (`343/1460`, precision `23.5%`, coverage `99.9%`)
