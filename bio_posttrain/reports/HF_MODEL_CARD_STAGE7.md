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

# Bio-Halo 26B-A4B

> **Built for the White Circle Halo Competition (`ft-gemma` track), post-trained with Halo 1.3.0.**  
> **Writeup:** [`https://huggingface.co/spaces/hackhalogemmabio/bio-halo`](https://huggingface.co/spaces/hackhalogemmabio/bio-halo) · **Code:** [`https://github.com/codcordance/halo`](https://github.com/codcordance/halo) · **Datasets:** [`hackhalogemmabio/halo-ft-gemma-bio-datasets`](https://huggingface.co/datasets/hackhalogemmabio/halo-ft-gemma-bio-datasets)  
> **Team lead:** `@codcordance` (with `@ludocomito`, `@thecolorblue`, `@Just1777`).

Full-parameter `bf16` post-training of **`google/gemma-4-26B-A4B-it`** (`26B` total / `4B` active parameters) with **Halo 1.3.0** (`hopper-1.3.0`) on multi-turn biology, sequence design, retrosynthesis, and scientific QA environments (`150` cumulative steps of online environmental GRPO after supervised fine-tuning).

## Checkpoints & Branches

The default **`main`** branch holds the final release weights (**`stage7-step55`**, `51.64 GB` `bf16`, `12` safetensors shards). Intermediate checkpoints and the separate offline GRPO ablation are hosted on branches in this repository:

| Branch | Phase | Cumulative Online RL Steps | Size | Notes |
|---|---|---:|---:|---|
| **`main`** / **`stage7-step55`** | Phase 7 · Multi-effort online GRPO (`DP=5 FSDP2, EP=1`, 55 steps) | **150** | 51.64 GB | Final released weights |
| `stage7-step40` | Phase 7 · intermediate checkpoint | 135 | 51.64 GB | Intermediate Phase 7 checkpoint |
| `stage6-step40` | Phase 6 · Online GRPO (`EP=4`, 40 steps) | 95 | 51.64 GB | Parent of Phase 7 |
| `stage3-step55` *(tag `step-55`)* | Phase 3 · Online GRPO (`EP=4`, 55 steps) | 55 | 51.64 GB | Parent of Phase 6 |
| `stage1-sft` | Phase 1 · Full-parameter SFT (`EP=8`, 2 epochs) | 0 | 82.10 GB | Parent of Phase 3 (`eval_acc 93.62%`) |
| `stage2b-offline-grpo-kl-lora` | Phase 2b · Offline GRPO (`kl_beta=0.05` LoRA) | — | 82.19 GB | Separate ablation (not in final lineage) |

## Benchmark Results

### Held-out Suites (`20` turns, `max_tokens=8192`, `3` seeds, `low` effort)

| Model | Params (Active) | BioLab (54) | MolBio (54) | RetroGen (54) | Combined (162) |
|---|---:|---:|---:|---:|---:|
| **Bio-Halo 26B-A4B** | **26B (4B)** | **81.48%** | **57.41%** | **85.19%** | **74.69%** |
| Base Gemma-4-26B-A4B-it | 26B (4B) | 74.07% | 51.85% | 68.52% | 64.81% |
| GPT-6-Luna | Closed | 75.93% | 59.26% | 88.89% | 74.69% |
| DeepSeek-V4.1-Flash | 552B (16B) | 38.89% | 90.74% | 90.74% | 73.46% |
| GLM-5.3-Flash | 320B (18B) | 24.07% | 62.96% | 81.48% | 56.17% |
| Mistral Small 4\* | 119B (6B) | 42.59% | 18.52% | 5.56% | 22.22% |
| Qwen4-35B-A3B | 35B (3B) | 70.37% | 85.19% | 96.30% | 83.95% |
| GPT-5.6-Terra | Closed | 96.30% | 79.63% | 96.30% | 90.74% |
| GPT-6.1-Terra | Closed | 79.63% | 94.44% | 100.00% | 91.36% |

### External Benchmarks

| Model | Params (Active) | RetroBench-150 (25t, low) | Official RetroEnv-150 (30t, low) | LAB-Bench 1,460 (no-CoT, overall / macro) |
|---|---:|---:|---:|---:|
| **Bio-Halo 26B-A4B** | **26B (4B)** | **30.00%** | **10.00%** *(11.33% med)* | **41.85% / 42.39%** |
| Base Gemma-4-26B-A4B-it | 26B (4B) | 10.67% | 0.67% | 37.95% / 36.11% |
| GPT-6-Luna | Closed | 22.67% | 12.00% | 36.71% / 35.56% |
| DeepSeek-V4.1-Flash | 552B (16B) | 51.33% | 25.33%† | 49.11% / 49.88% |
| GLM-5.3-Flash | 320B (18B) | 28.67% | 0.67%† | 47.12%‡ / 44.24%‡ |
| Mistral Small 4 | 119B (6B) | — | — | 41.85% / 39.44% |
| Qwen4-35B-A3B | 35B (3B) | 42.67% | 32.00%§ *(40/125)* | 44.04% / 42.93% |
| GPT-5.6-Terra | Closed | 39.33% | 36.67% | 52.88% / 53.33% |
| GPT-6.1-Terra | Closed | 54.00% | 62.00% | 54.86% / 59.26% |

*\*Mistral Small 4 evaluated with reasoning off. †DeepSeek-V4.1-Flash and GLM-5.3-Flash used 16 turns on RetroEnv. ‡GLM-5.3-Flash used low effort on LAB-Bench. §Qwen4-35B-A3B completed 40/125 targets before the 45-minute job limit.*

## Serving with vLLM

```bash
vllm serve hackhalogemmabio/bio-halo-gemma-4-26b-a4b \
  --dtype bfloat16 \
  --tensor-parallel-size 2 \
  --max-model-len 65536 \
  --enable-auto-tool-choice \
  --tool-call-parser gemma4 \
  --reasoning-parser gemma4 \
  --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja
```

## Training Data & Code

- **Writeup & full metrics:** [`https://huggingface.co/spaces/hackhalogemmabio/bio-halo`](https://huggingface.co/spaces/hackhalogemmabio/bio-halo)
- **Datasets & RL curricula:** [`hackhalogemmabio/halo-ft-gemma-bio-datasets`](https://huggingface.co/datasets/hackhalogemmabio/halo-ft-gemma-bio-datasets)
- **Training, environments, and evaluation code:** [`https://github.com/codcordance/halo`](https://github.com/codcordance/halo) (`bio_posttrain/`)

## Limitations & License

- Built for computational research and evaluation; outputs must be verified before any wet-lab use.
- Subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
