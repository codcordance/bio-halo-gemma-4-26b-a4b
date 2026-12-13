---
base_model: google/gemma-4-26B-A4B-it
tags:
  - white-circle-halo-competition
  - halo
  - gemma4
  - biology
  - chemistry
  - retrosynthesis
  - rl
  - grpo
  - tool-use
license: gemma
---

# Gemma-4-26B-A4B Bio-Chem Multi-Turn Agent (`Stage 7 @step-55`)

> **Built for the White Circle Halo Competition (`ft-gemma` track).**  
> Team: `@codcordance` (lead), `@ludocomito`, `@thecolorblue`, `@Just1777`.

Full-parameter `bf16` post-training of **`google/gemma-4-26B-A4B-it`** (26B total / 4B active MoE) using **Halo 1.3.0** (`hopper-1.3.0`) across verifiable multi-turn computational biology, synthetic biology, retrosynthesis, and scientific reasoning environments.

## Checkpoint Lineage & Branches

All full `52 GB` `bf16` checkpoints are hosted in this repository under dedicated branches/tags:

| Revision | Stage | Cumulative Online RL Steps | Notes |
|---|---|---:|---|
| **`stage7-step55`** *(Champion)* | Stage 7 V8 Multi-Effort Online Env-GRPO (`EP=5`, 55 steps) | **150** | Final recommended checkpoint (12 safetensors shards, SHA256-verified) |
| `stage7-step40` | Stage 7 V8 intermediate checkpoint | 135 | Pre-final surge checkpoint |
| `stage6-step40` | Stage 6 V7 Pure Online Env-GRPO (`EP=4`, 40 steps) | 95 | Parent of Stage 7 |
| `step-55` | Stage 3 Online Env-GRPO (`EP=4`, 55 steps) | 55 | Parent of Stage 6 |
| `stage4a-opsd` / `stage5-step50` | Stage 4a OPSD & Stage 5 V6 ablation branch | — | Documented ablation (higher static QA, lower tool-use transfer) |

*(Stage 1 Full-Param SFT parent checkpoint is hosted at `hackhalogemmabio/gemma-4-26b-a4b-bio-halo@main`.)*

## Benchmark Summary (`stage7-step55`, `bf16`, `0` Errors)

| Benchmark (100% apples-to-apples, `0` Errors) | Base `gemma-4-26B-A4B-it` | Stage 6 `@step-40` (cum `95`) | **Stage 7 `@step-55` (cum `150`)** |
|---|---:|---:|---:|
| **BioLab Held-Out (Primary, 54 eps, 3 seeds, `20t`)** | `74.07%` (`50.0%` `<=10t`) | `74.07%` (`40/54`) | **`81.48%`** (`44/54`, **`+7.41 pp`**; `100%` flow/splicing/scrna_de, `44.4%` hic) |
| **MolBio Held-Out (54 eps, 3 seeds, `20t`)** | `51.85%` (`sub 75.9%`) | `51.85%` (`sub 77.8%`) | **`57.41%`** (`31/54`, **`+5.56 pp`**; **`94.4%` sub**, `100%` d2 Gibson) |
| **RetroGen Held-Out (54 eps, 3 seeds, `20t`)** | `68.52%` (`66.7%` `<=10t`) | `83.33%` (`45/54`) | **`85.19%`** (`46/54`, **`+16.67 pp`**; `100%` sub) |
| **3-Suite Held-Out Combined (`162` eps, `20t`)** | `64.81%` (`105/162`) | `69.75%` (`113/162`) | **`74.69%`** (**`121/162`**, **`+9.88 pp`** vs Base, exact tie w/ `gpt-6-luna low`) |
| **RetroBench-150 RDKit-Cut (`25t`, `tb=6144`)** | `10.67%` (`16/150`) | `26.67%` (`40/150`) | **`30.00%`** (**`45/150`**, `2.81×` Base) |
| **Official `LiteFold/RetroEnv-Curated` 150 (4 tools, `low` / `med`)** | — | `3.33%` / `6.67%` *(60-task)* | **`10.00%`** (`15/150`) / **`11.33%`** (**`17/150`**, `17/17` `<=16t`, `4.25×` `gpt-oss-120b`) |
| **LAB-Bench `1,460` OOD (no-CoT `effort=off`)** | `37.95%` (macro `36.11%`) | `40.21%` (macro `39.85%`) | **`41.85%`** (**macro `42.39%`**, **`+3.90 pp`**, `Cloning 3.0×`, beats `gpt-6-luna none 36.71%`) |
| **LAB-Bench `1,460` OOD (`effort=low` / `high`)** | `42.33%` *(low)* / — | `38.36%` / `40.80%` *(250-Q)* | `39.73%` (**`ProtocolQA 71.30%`**) / **`40.14%`** *(all 1,460 Qs)* |

## Serving with vLLM

```bash
vllm serve hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3 \
  --revision stage7-step55 \
  --dtype bfloat16 \
  --tensor-parallel-size 2 \
  --max-model-len 65536 \
  --enable-auto-tool-choice \
  --tool-call-parser gemma4 \
  --reasoning-parser gemma4 \
  --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja
```

## Training Data & Reproducibility

- Full training datasets & calibrated RL task pools: `hackhalogemmabio/halo-ft-gemma-bio-datasets`
- Code, recipes, environments, and evaluation harnesses: `bio_posttrain/` in our White Circle Halo Competition repository.

## Limitations & Safety

- Trained for research and educational computational biology/chemistry workflows; outputs must be verified experimentally before wet-lab execution.
- Subject to the Gemma Terms of Use.
