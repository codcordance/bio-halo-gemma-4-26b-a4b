# Halo `ft-gemma` Bio-Posttrain — Unified Team `curated_v3` Dataset Summary

Combines all 3 teammates' verified work (**Rémy** BioLab-Broad & MolBio-Design v3–v6, **Ludo** hardened RetroGen, **Brad** recalibrated ChemOpt v3) plus the audited baseline & `RetroEnv-SFT` chemist corpus.

## 1. Headline Inventory

| File | Rows | Scope & Hygiene |
|---|---:|---|
| `ALL_CALIBRATED_TASKS_TEAM_V3.jsonl` | **2,173** | All deduplicated 4-domain tasks (`1,335` in 2/8–6/8 band, `850` in 3/8–5/8 core) |
| `BALANCED_RL_POOL_TEAM_V3.jsonl` | **763** | Family-capped, SMILES/lead-deduplicated 4-domain RL pool (strictly Oracle-B-validated ChemOpt) |
| `CLEAN_ONPOLICY_GEMMA4_SFT_TEAM_V3.jsonl` | **3,503** | Clean on-policy Gemma 4 passing trajectories (0 double-user, 0 FINAL-TURN, 0 Syntax/EOF) |
| `COMBINED_TEACHER_NEBIUS_SFT_TEAM_V3.jsonl` | **799** | Clean DeepSeek-V4-Pro teacher trajectories (BioLab + MolBio + RetroGen + ChemOpt) |
| `COMBINED_KICKSTART_SFT_TEAM_V3.jsonl` | **5,602** | Stage 1 SFT mix: on-policy (`3,503`) + teacher (`799`) + RetroEnv-SFT (`1,300`) |
| `BIO_OFFLINE_GRPO_TEAM_V3.jsonl` | **1,002 groups** (`7,219` completions) | Halo 1.3.0 Stage 2 Offline-GRPO (`prompt`, `completions`, `rewards`, `verifier_rewards`, `grades`, `tools`) |

## 2. Four-Domain Balance Breakdown

| Domain | All Calibrated | 2/8–6/8 Band | Balanced RL Pool | On-Policy SFT | Teacher SFT | Kickstart SFT | Offline-GRPO Groups (Completions) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **biolab** | 1,075 | 791 | **348** | 1,125 | 388 | **1,513** | **429** (3,194) |
| **molbio** | 357 | 200 | **184** | 651 | 44 | **695** | **222** (1,550) |
| **retrogen** | 516 | 187 | **140** | 934 | 330 | **2,564** | **170** (1,051) |
| **chemopt** | 225 | 157 | **91** | 793 | 37 | **830** | **181** (1,424) |

## 3. Contributor Attribution (Balanced RL Pool & Offline-GRPO)

| Contributor | Balanced RL Pool | On-Policy SFT | Offline-GRPO Groups |
|---|---:|---:|---:|
| `remy` | 449 | 2,060 | 517 |
| `ludo` | 110 | 712 | 137 |
| `brad` | 82 | 731 | 165 |
| `baseline` | 122 | 0 | 183 |

## 4. Independent Hygiene & Schema Verification

- **Held-out violations (`seed >= 90000`, `lead_idx >= 150`, `task_idx >= 180`, `eval_only`):** `0`
- **Brad `harvest`/`marginal` or out-of-range (`lead_idx` not in `50..99`) rows:** `0`
- **Brad Oracle-B-unreliable families (`cns_bbb_safety`, `cns_herg_bbb`, `pareto_tri_admet`) in RL/SFT/GRPO:** `0`
- **Double-user turns in SFT / Offline-GRPO:** `0`
- **FINAL-TURN nudges or SyntaxError/EOFError in SFT:** `0`
- **Arrow-safe OpenAI wire-form `arguments` & JSON-string `tools`:** `100%`
- **Gemma 4 Jinja rendering check (`gemma4-reasoning-effort.jinja`):** `100` SFT samples + `80` GRPO groups (`593` completions verified for exact prefix invariant)
- **Secret / API-key scan across all files:** `0` hits
