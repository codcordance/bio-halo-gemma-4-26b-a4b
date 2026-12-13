# Benchmark Report: `gpt-6-luna`

- **Provider:** OpenAI (https://api.openai.com/v1)
- **Generated:** 2026-12-13T19:36:31.109622+00:00

## 4-Domain Held-Out Suites (Modal, 3 Rollouts)

| Suite | Pass@1 (Rollouts) | Pass@3 (Tasks) |
|---|---:|---:|
| **BioLab** | 42/54 (77.8%) | 15/18 (83.3%) |
| **MolBio** | 28/54 (51.9%) | 14/18 (77.8%) |
| **RetroGen** | 28/48 (58.3%) | 12/16 (75.0%) |
| **ChemOpt** | 10/48 (20.8%) | 6/16 (37.5%) |
| **Total (4/4)** | **108/204 (52.9%)** | **47/68 (69.1%)** |

## External Benchmarks

- **RetroBench (`test`, 150 tasks):** **33.3% Pass@1** (5.3% exact route, mean reward `0.5813`)
- **BixBench Agentic (205 tasks):** **33.2% open-answer accuracy** (`68/205`, `197` graded, `mean_actions=8.05`)
- **LAB-Bench Text-Only (1,460 Qs):** **37.5% accuracy** (`548/1460`, precision `57.5%`, coverage `65.3%`)
