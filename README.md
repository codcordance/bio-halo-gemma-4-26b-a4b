# Bio-Halo 26B-A4B

**Post-trained Gemma 4 26B-A4B for biology, built during White Circle’s Halo Competition (`ft-gemma` track).**

With only **4B active parameters per token** (`26B` total MoE), Bio-Halo ties **GPT-6-Luna** on our combined held-out biology suites (`74.69%`, `121/162`), beats GPT-6-Luna on **BioLab** (`81.48%` vs. `75.93%`), **RetroBench-150** (`30.00%` vs. `22.67%`), and **LAB-Bench** (`42.39%` vs. `35.56%` macro), and jumps **15×** over base Gemma 4 on official **RetroEnv-150** (`0.67% → 10.00%` at low effort, `11.33%` at medium effort).

- **Writeup & Interactive Replays:** [`https://huggingface.co/spaces/hackhalogemmabio/bio-halo`](https://huggingface.co/spaces/hackhalogemmabio/bio-halo)
- **Model & Checkpoints:** [`hackhalogemmabio/bio-halo-gemma-4-26b-a4b`](https://huggingface.co/hackhalogemmabio/bio-halo-gemma-4-26b-a4b)
- **Datasets & Curricula:** [`hackhalogemmabio/halo-ft-gemma-bio-datasets`](https://huggingface.co/datasets/hackhalogemmabio/halo-ft-gemma-bio-datasets)
- **Release Thread (X):** [`@Just1_rbr`](https://x.com/Just1_rbr/status/2132288151813063102)

![Bio-Halo Benchmark Results](https://hackhalogemmabio-bio-halo.static.hf.space/assets/benchmarks.png)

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

*\*Mistral Small 4 used reasoning off. †DeepSeek-V4.1-Flash and GLM-5.3-Flash used 16 turns on RetroEnv. ‡GLM-5.3-Flash used low effort on LAB-Bench. §Qwen4-35B-A3B completed 40/125 targets before the 45-minute job limit.*

## Method Summary

Built on **White Circle Halo 1.3.0** (`hopper-1.3.0`), we fine-tuned all weights of `google/gemma-4-26B-A4B-it` in `bf16` for less than **$2,000** in total competition credits:

1. **Phase 1 — SFT (`stage1-sft`):** `5,602` multi-turn traces across BioLab, MolBio, RetroGen, and ChemOpt (`8× H200 EP=8`, 2 epochs, `eval_acc 93.62%`).
2. **Phase 3 — Online Env-GRPO (`stage3-step55`):** `55` steps on `636` calibrated tasks (`8× H200`, `EP=4` + `2× TP=2 vLLM`).
3. **Phase 6 — Recalibrated Online Env-GRPO (`stage6-step40`):** `40` steps (`95` cumulative) on `326` harder tasks recalibrated on the Phase 3 checkpoint (`submission_reward=0.0`).
4. **Phase 7 — Multi-Effort Online Env-GRPO (`main` / `stage7-step55`):** `55` steps (`150` cumulative) on `491` rows calibrated across `low`, `medium`, and `high` reasoning efforts (`7× H100`, `DP=5 FSDP2 ZeRO-3, EP=1` + `1× TP=2 vLLM`).

Two discarded branches (Phase 2 offline GRPO with White Circle integrity scoring, and Phases 4–5 OPSD + RL) are also documented in the [full writeup](https://huggingface.co/spaces/hackhalogemmabio/bio-halo) and [`bio_posttrain/training/README.md`](bio_posttrain/training/README.md).

## Quickstart

### 1. Serve Bio-Halo with vLLM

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

### 2. Run the 3-Seed BioLab Held-Out Evaluation

```bash
python3 bio_posttrain/eval/run_heldout_eval.py \
  --model hackhalogemmabio/bio-halo-gemma-4-26b-a4b \
  --backend local \
  --seeds 42,43,44 \
  --reasoning-effort low \
  --max-turns 20 \
  --max-tokens 8192 \
  --concurrency 27 \
  --output-dir /tmp/halo_biolab_eval
```

### 3. Reproduce Post-Training

Inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`:

```bash
bash bio_posttrain/training/reproduce_pipeline.sh
```

See [`bio_posttrain/training/README.md`](bio_posttrain/training/README.md) for per-stage options (`START_STAGE=1|3|6|7`), seeds, and recipes.

## Repository Layout

- [`bio_posttrain/envs/`](bio_posttrain/envs/README.md) — Verifiable multi-turn environments (`biolab/`, `molbio/`, `retrogen/`, `chemopt/`).
- [`bio_posttrain/calibration/`](bio_posttrain/calibration/) — `pass@8` task calibration and dataset builders.
- [`bio_posttrain/recipes/`](bio_posttrain/recipes/) — Halo 1.3.0 YAML configs for all phases + White Circle integrity policies.
- [`bio_posttrain/training/`](bio_posttrain/training/README.md) — Ray `BioChemEnvironment`, `reproduce_pipeline.sh`, and Modal / HF Jobs / Brev launchers.
- [`bio_posttrain/eval/`](bio_posttrain/eval/README.md) — Held-out, LAB-Bench, RetroBench, RetroEnv, and API evaluation runners.
- [`bio_posttrain/reports/`](bio_posttrain/reports/) — Raw evaluation JSONs, summary reports, and Hugging Face model/dataset cards.
- [`competition/`](competition/) — Competition manifest (`submission.yaml`) and summary (`SUBMISSION.md`).
- `halo/`, `scripts/`, `jinja-templates/` — Upstream [White Circle Halo 1.3.0](https://github.com/whitecircle/halo) post-training framework.

## Team & Acknowledgments

Built by [@codcordance](https://github.com/codcordance), [@ludocomito](https://github.com/ludocomito), [@thecolorblue](https://github.com/thecolorblue), and [@Just1777](https://github.com/Just1777) for the [White Circle Halo Competition](https://whitecircle.com/halo/competition).

Compute, infrastructure, and model access provided by White Circle, Modal, Hugging Face, NVIDIA Brev, Nebius Token Factory, OpenRouter, and Baseten.

## License & Safety

- Model weights are subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
- Original environments, datasets, and scripts under `bio_posttrain/` are released under Apache-2.0; upstream Halo 1.3.0 code and third-party datasets retain their original licenses.
- Built for computational research and evaluation; outputs must be verified experimentally before any wet-lab execution.
