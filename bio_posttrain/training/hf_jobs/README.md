# Reproducible Online Environmental GRPO & Eval on Hugging Face Jobs (`h200x8` / `h200`)

Self-contained, teammate-reproducible pipeline (works identically with Rémy's, Ludo's, or Brad's `$150` HF credits) running **Halo 1.3.0 Online Environmental GRPO (`full-ep4`, `bf16`, `AdamWBF16`)** inside a single `h200x8` (`$40/h`, 184 vCPU, 2 TB RAM) HF Job container.

## Architecture (Single-Container Double-Venv on `127.0.0.1` + NVLink)

- **Base image:** `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`torch 2.11+cu130`, `transformers 5.24.1`, `ray 2.58`, `whitecircle`).
- **Cached rollout engine venv:** `/data/hf_jobs_cache/vllm_0320_halo_venv.tar.gz` (`4.25 GB`) — isolated `/opt/vllm-venv` (`vllm==0.32.0`, `transformers==5.19.0`, `nvidia-nccl-cu13==2.31.2`, all 10 Halo source patches + 6 runtime `sitecustomize` patches + `/opt/nccl_compat`), verified 14/14 with Halo's official `docker/vllm/verify_image.py release 0.32.0`. Extracts in ~15 seconds.
- **Fast local NVMe model loading:** Downloads the starting checkpoint (`snapshot_download(..., max_workers=16)`) to `/tmp/stage1_local` in `~30–40s` (never mmap over HF FUSE).
- **GPU split on `h200x8`:**
  - `GPUs 0–3`: Halo Full-Param `EP=4` ZeRO-2 trainer (`bio_posttrain/training/run_env_grpo_bio.py`, `fp32_experts: false` = `AdamWBF16` freeing 50+ GiB/GPU, `rollout_max_episode_tokens: 20480`, `HALO_WEIGHT_SYNC_CHUNK_MB=256`).
  - `GPUs 4–5` & `GPUs 6–7`: 2× vLLM `0.32.0` `TP=2` rollout servers (`127.0.0.1:8000` & `127.0.0.1:8001`, NCCL weight sync over NVLink at `0.017 nats` parity).
  - `184 vCPU / 2 TB RAM`: Native Halo `BioChemEnvironment` (`bio_posttrain/training/halo_bio_env.py`) serving BioLab + MolBio + RetroGen deterministically with anti-`no_submit` reward shaping (`submission_reward=+0.15`, `turn_overflow_penalty=0.35`, `no_tool_use_penalty=0.20`).
- **Free-tier 100 GB HF Storage Safe Watcher:** Every `save_steps`, the background watcher uploads weights-only safetensors (`~48.1 GB`, excluding optimizer shards), logs directly to `hf jobs logs`, and runs `super_squash_history` (`SUPER_SQUASH_AFTER_UPLOAD=1`, default) so the repo stays at `48.1 GB / 100 GB` across multiple checkpoints. (Ensure the target personal HF account has `< 3 GB` of other private repos, or use HF PRO with `SUPER_SQUASH_AFTER_UPLOAD=0`.)

## Verified Run #1 Results (Rémy — Run `0659c1ad`, 30 steps, 1,920 live episodes)

- **W&B:** `https://wandb.ai/remy-siahaan/halo/runs/0659c1ad` (Step 0 SFT baseline: `5877f7d1`)
- **Uploaded HF Checkpoint (Step 10):** `Codcordance/gemma-4-26b-a4b-bio-halo-stage3` (`commit e7460cd2b2`, `48.10 GB`, private)
- **Stratified Eval Progression (`36` tasks across BioLab / MolBio / RetroGen):**
  - **Step 0 (Stage 1 SFT):** `57.58%` verified pass, `72.73%` submit rate, `0.8676` reward (`BioLab 0.848`, `MolBio 0.060`, `RetroGen 1.302`)
  - **Step 10 (`checkpoint-10`, on HF):** `64.10%` (`+6.52 pp`), `79.49%` submit (`+6.76 pp`), `0.9926` reward (`BioLab 1.029`, `MolBio 0.345` `5.75×`, `RetroGen 1.253`)
  - **Step 20 (Peak):** `66.67%` (`+9.09 pp`), `79.49%` submit (`+6.76 pp`), `1.0240` reward (`BioLab 1.174`, `MolBio 0.242` `4.0×`, `RetroGen 1.152`)
  - **Step 30:** `58.97%` (`+1.39 pp`), `79.49%` submit (`+6.76 pp`), `0.9326` reward (`BioLab 0.908`, `MolBio 0.338` `5.6×`, `RetroGen 1.272`)
- **Monotonic Train Deciles (`640` episodes each):** Reward `0.637 → 0.725 → 0.788`, Verified Pass `42.3% → 45.3% → 48.3%`, Submit `60.2% → 64.2% → 68.8%`, BioLab `0.877 → 0.933 → 1.097`, MolBio `0.075 → 0.178 → 0.204`, RetroGen `1.049 → 1.104 → 1.172`.

## Prerequisites (for Ludo or any teammate)

1. Export secrets (never commit!):
   ```bash
   export HF_TOKEN="hf_..."            # your personal HF write token (with $150 HF Jobs credits)
   export WANDB_API_KEY="..."          # team W&B key (remy-siahaan/halo)
   export NEBIUS_API_KEY="..."         # Nebius key (only needed for BixBench eval)
   ```
2. Verify HF CLI access:
   ```bash
   uvx --from huggingface_hub hf auth whoami
   uvx --from huggingface_hub hf jobs ls
   ```

## Quickstart Commands

### 1. Continue Training on Ludo's `$150` HF Credits (RECOMMENDED NEXT STEP)
Continues directly from Rémy's `checkpoint-10` (`64.10%` verified pass, `+6.52 pp` over SFT) for `+35` steps (`~2h25m` wall, `~$95–$105`, leaving `~$45` for full `1× H200` evals!).
Ask Rémy for a read-only HF token scoped to `Codcordance/gemma-4-26b-a4b-bio-halo-stage3` and pass it as `MODEL_HF_TOKEN`:
```bash
MODEL_HF_TOKEN="hf_readonly_for_codcordance" \
bash bio_posttrain/training/hf_jobs/launch_env_grpo_hf.sh \
  --mode train \
  --model-repo Codcordance/gemma-4-26b-a4b-bio-halo-stage3 \
  --out-repo <LUDO_HF_USER>/gemma-4-26b-a4b-bio-halo-stage3-v2 \
  --max-steps 35 \
  --save-steps 10 \
  --eval-steps 10 \
  --timeout 180m \
  -- --learning_rate=3e-7 --run_name=stage3-env-grpo-biochem-ep4-ludo-cont
```
*(Or start fresh from Stage 1 SFT by omitting `--model-repo` and `MODEL_HF_TOKEN` and using `--max-steps 40 --timeout 195m`.)*

### 2. Smoke Test Online Env-GRPO (3 steps, ~20m, ~$12–$15)
```bash
bash bio_posttrain/training/hf_jobs/launch_env_grpo_hf.sh --mode smoke
```

### 3. Full Held-Out Benchmark Suite on `1× H200` (`$5/h`, ~1h30–2h = ~$8–$10, `$0` Modal)
Runs BioLab (54 eps), MolBio (54 eps), RetroGen (54 eps), RetroBench-150, LAB-Bench (1,460 Qs), and BixBench (59 or 205 capsules):
```bash
bash bio_posttrain/training/hf_jobs/launch_eval_hf.sh \
  --model-repo <LUDO_HF_USER>/gemma-4-26b-a4b-bio-halo-stage3-v2 \
  --run-tag stage3_env_grpo_final \
  --bix-suite bixbench205
```

### 4. (Already Cached) Rebuild vLLM 0.32.0 Halo venv on `cpu-xl` (~$0.13)
Only needed if Halo's vLLM patches change:
```bash
uvx --from huggingface_hub hf jobs run \
  --name build-vllm-0320-halo-venv --flavor cpu-xl --timeout 30m --secrets HF_TOKEN \
  -v hf://datasets/hackhalogemmabio/halo-ft-gemma-bio-datasets:/data:ro \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
  -- bash /data/hf_jobs_code/halo_docker_src/build_vllm_venv.sh
```
