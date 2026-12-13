# Benchmark Report: `gpt-5.6-terra`

- **Provider:** OpenAI (https://api.openai.com/v1)
- **Generated:** 2026-12-13T19:36:31.109622+00:00

## 4-Domain Held-Out Suites (Modal, 3 Rollouts)

| Suite | Pass@1 (Rollouts) | Pass@3 (Tasks) |
|---|---:|---:|
| **BioLab** | 43/54 (79.6%) | 17/18 (94.4%) |
| **MolBio** | 41/54 (75.9%) | 16/18 (88.9%) |
| **RetroGen** | 39/48 (81.2%) | 14/16 (87.5%) |
| **ChemOpt** | 12/48 (25.0%) | 7/16 (43.8%) |
| **Total (4/4)** | **135/204 (66.2%)** | **54/68 (79.4%)** |

## External Benchmarks

- **RetroBench (`test`, 150 tasks):** **28.0% Pass@1** (3.3% exact route, mean reward `0.6025`)
- **BixBench Agentic (205 tasks):** **32.2% open-answer accuracy** (`66/205`, `199` graded, `mean_actions=6.77`)
- **LAB-Bench Text-Only (1,460 Qs):** **53.6% accuracy** (`782/1460`, precision `54.1%`, coverage `99.0%`)
