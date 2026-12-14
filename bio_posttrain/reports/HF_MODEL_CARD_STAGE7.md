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

# Bio-Halo 26B-A4B (`google/gemma-4-26B-A4B-it` Post-Trained with Halo 1.3.0)

> **Built for the White Circle Halo Competition (`ft-gemma` track) — trained with Halo 1.3.0.**  
> **Writeup:** [`https://huggingface.co/spaces/hackhalogemmabio/bio-halo`](https://huggingface.co/spaces/hackhalogemmabio/bio-halo) · **Code:** [`https://github.com/codcordance/halo`](https://github.com/codcordance/halo)  
> **Team lead:** `@codcordance` (with `@ludocomito`, `@thecolorblue`, `@Just1777`).

Full-parameter `bf16` post-training of **`google/gemma-4-26B-A4B-it`** (`26B` total / `4B` active MoE) using **Halo 1.3.0** (`hopper-1.3.0`) across verifiable multi-turn computational biology, synthetic biology, retrosynthesis, and scientific reasoning environments (`150` cumulative pure Online Env-GRPO steps on top of Stage 1 Full-Param SFT).

## Checkpoint Lineage & Branches

The **`main`** branch holds our final champion (**`stage7-step55`**, full `51.64 GB` `bf16`, `12` safetensors shards, SHA256-verified). Clean milestone checkpoints are hosted as branches:

| Revision | Stage | Cumulative Online RL Steps | Notes |
|---|---|---:|---|
| **`main`** / **`stage7-step55`** *(Champion)* | Stage 7 V8 Multi-Effort Online Env-GRPO (`EP=5`, 55 steps) | **150** | **Default `main` branch** — final recommended checkpoint |
| `stage7-step40` | Stage 7 V8 intermediate checkpoint | 135 | Pre-final surge checkpoint |
| `stage6-step40` | Stage 6 V7 Pure Online Env-GRPO (`EP=4`, 40 steps) | 95 | Parent of Stage 7 |
| `stage3-step55` *(tag `step-55`)* | Stage 3 Online Env-GRPO (`EP=4`, 55 steps) | 55 | Parent of Stage 6 |
| `stage2b-offline-grpo-kl-lora` | Stage 2b Offline-GRPO KL LoRA (`kl_beta=0.05`) | — | Ablation: KL recovery after `kl=0` collapse (`92 MB` LoRA adapter on `stage1-sft`) |
| `stage1-sft` | Stage 1 Full-Parameter `bf16` SFT (`EP=8`, `5,602` traces) | 0 | Parent of Stage 3 (`eval_acc 93.62%`) |

## Main Benchmark Results (100% Apples-to-Apples Parity)

| Model | Params (Active) | BioLab (54) | MolBio (54) | RetroGen (54) | **3-Suite Held-Out** | ┃ | RetroBench-150 (RDKit-cut) | Official RetroEnv-150 | LAB-Bench 1,460 (no-CoT) |
|---|---:|---:|---:|---:|---:|:-:|---:|---:|---:|
| **Bio-Halo 26B-A4B (Ours)** | **26B (4B)** | **81.48%** | **57.41%** | **85.19%** | **74.69%** | ┃ | **30.00%** | **10.00%** *(11.33% med)* | **41.85%** *(42.39% mac)* |
| Base Gemma-4-26B-A4B-it | 26B (4B) | 74.07% | 51.85% | 68.52% | 64.81% | ┃ | 10.67% | 0.67% | 37.95% *(36.11% mac)* |
| *Δ vs. Base* | — | *+7.41 pp* | *+5.56 pp* | *+16.67 pp* | ***+9.88 pp*** | ┃ | ***2.81×*** | ***15.0×*** | ***+3.90 pp*** |
| Qwen4-35B-A3B | 35B (3B) | 70.37% | 85.19% | 96.30% | 83.95% | ┃ | 42.67% | 32.00%\* *(40/125)* | 44.04% *(42.93% mac)* |
| GLM-5.3-Flash | 320B (18B) | 24.07% | 62.96% | 81.48% | 56.17% | ┃ | 28.67% | 0.67%\* | 47.12%\* *(44.24% mac)* |
| DeepSeek-V4.1-Flash | 552B (16B) | 38.89% | 90.74% | 90.74% | 73.46% | ┃ | 51.33% | 25.33%\* | 49.11% *(49.88% mac)* |
| GPT-6-Luna (`low`) | Closed | 75.93% | 59.26% | 88.89% | 74.69% | ┃ | 22.67% | 12.00% | 36.71% *(35.56% mac)* |
| GPT-5.6-Terra (`low`) | Closed | 96.30% | 79.63% | 96.30% | 90.74% | ┃ | 39.33% | 36.67% | 52.88% *(53.33% mac)* |
| GPT-6.1-Terra (`low`) | Closed | 79.63% | 94.44% | 100.00% | 91.36% | ┃ | 54.00% | 62.00% | 54.86% *(59.26% mac)* |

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

## Training Data & Reproducibility

- Full training datasets & calibrated RL task pools: [`hackhalogemmabio/halo-ft-gemma-bio-datasets`](https://huggingface.co/datasets/hackhalogemmabio/halo-ft-gemma-bio-datasets)
- Code, recipes, environments, and evaluation harnesses: `bio_posttrain/` in our White Circle Halo Competition repository.

## Limitations & Safety

- Trained for research and educational computational biology/chemistry workflows; outputs must be verified experimentally before wet-lab execution.
- Subject to the Gemma Terms of Use.
