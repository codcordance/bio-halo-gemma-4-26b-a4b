# Halo 1.3.0 Training Recipes (`ft-gemma`)

Validated `bf16` training recipes for `google/gemma-4-26B-A4B-it` across our four calibrated multi-turn tool-use bio-chem suites (`BioLab-Broad`, `RetroGen`, `ChemOpt-MoLFormer`, `MolBio-Design`).

All recipes follow Halo 1.3.0's Gemma 4 MoE constraints (`agent-docs/models/gemma4.md`):
- **Precision:** `bf16` (never `lowp_precision: fp8`, which is QAT-only and slower on H200); `fp32_experts: true` on full-parameter EP runs; no `fp32_non_ep_params` (refused under EP).
- **Attention & Balancing:** `attn_implementation: sdpa` (global `head_dim=512`), `moe_balancing: none`, `packing: true` (never `padding_free`), `per_device_train_batch_size: 1`.
- **Chat Template:** `jinja-templates/gemma4/gemma4-reasoning-effort.jinja` with `force_chat_template: true` (exact match to Modal vLLM calibration).
- **Parallelism:** Validated against `halo/distributed/parallelism_rules.py` — `EP=8` on 8 GPUs (1 NVLink domain) or plain FSDP2 `EP=1` on 1/2/4/8 GPUs (no TP/CP/PP, no `EP=4` on 8 GPUs).

## Recipes

| File | Stage | Mode | GPUs | Entrypoint |
| --- | --- | --- | --- | --- |
| `stage1_sft_gemma4_26b_ep8.yaml` | Stage 1 Kickstart SFT | Full-param, `EP=8` | 8× H200/B200 | `scripts/training/sft.py` |
| `stage1_sft_gemma4_26b_lora_fsdp.yaml` | Stage 1 Kickstart SFT | LoRA `r=64`, FSDP2 `EP=1` | 2–8× H200/B200 | `scripts/training/sft.py` |
| `stage2_offline_grpo_gemma4_26b_ep8.yaml` | Stage 2 Offline GRPO | Full-param, `EP=8` | 8× H200/B200 | `scripts/training/grpo/offline.py` |
| `stage2_offline_grpo_gemma4_26b_lora_fsdp.yaml` | Stage 2 Offline GRPO | LoRA `r=64`, FSDP2 `EP=1` | 2–8× H200/B200 | `scripts/training/grpo/offline.py` |
| `stage2_env_grpo_gemma4_26b_lora_ep1.yaml` | Stage 2 Online Env-GRPO | LoRA `r=64`, `EP=1` + 2× vLLM | 8× H200/B200 (4 train + 4 vLLM) | `scripts/training/grpo/environmental.py` |

## Quickstart

### 1. Validate all recipes locally (no GPU required)

```bash
python3 bio_posttrain/recipes/validate_recipes.py
```

### 2. Prepare Offline GRPO groups from calibrated pass@8 trajectories

```bash
python3 bio_posttrain/recipes/prepare_offline_grpo_dataset.py \
  /data/bio_posttrain/MASTER_ALL_TRAJECTORIES.jsonl \
  -o /data/bio_posttrain/BIO_OFFLINE_GRPO_TRAIN.jsonl
```

### 3. Launch Stage 1 Kickstart SFT (inside Halo Docker image)

```bash
# 8x H200/B200 full fine-tune (EP=8):
torchrun --nproc_per_node=8 scripts/training/sft.py \
  bio_posttrain/recipes/stage1_sft_gemma4_26b_ep8.yaml \
  --dataset=/data/bio_posttrain/COMBINED_KICKSTART_SFT_V2.jsonl \
  --output_dir=$HALO_SCRATCH/checkpoints/gemma4-26b-bio-sft-ep8

# 4x H200 LoRA fine-tune (FSDP2 EP=1):
torchrun --nproc_per_node=4 scripts/training/sft.py \
  bio_posttrain/recipes/stage1_sft_gemma4_26b_lora_fsdp.yaml \
  --dataset=/data/bio_posttrain/COMBINED_KICKSTART_SFT_V2.jsonl \
  --output_dir=$HALO_SCRATCH/checkpoints/gemma4-26b-bio-sft-lora
```

### 4. Launch Stage 2 Offline GRPO (from Stage 1 checkpoint)

```bash
torchrun --nproc_per_node=8 scripts/training/grpo/offline.py \
  bio_posttrain/recipes/stage2_offline_grpo_gemma4_26b_ep8.yaml \
  --model_name_or_path=$HALO_SCRATCH/checkpoints/gemma4-26b-bio-sft-ep8/checkpoint-<step> \
  --dataset=/data/bio_posttrain/BIO_OFFLINE_GRPO_TRAIN.jsonl \
  --output_dir=$HALO_SCRATCH/checkpoints/gemma4-26b-bio-offline-grpo-ep8
```

### 5. Merge LoRA adapters before serving (LoRA runs only)

```bash
python scripts/after_training/merge_peft_adapters.py \
  --base_model google/gemma-4-26B-A4B-it \
  --adapter_path $HALO_SCRATCH/checkpoints/gemma4-26b-bio-sft-lora/checkpoint-<step> \
  --output_dir $HALO_SCRATCH/checkpoints/gemma4-26b-bio-sft-merged
```
