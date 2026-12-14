# Post-Training Rounds & Reproduction Guide (`bio_posttrain/training/`)

All runs use **Halo 1.3.0** (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`, full-parameter `bf16`, `vLLM 0.32.0`, `jinja-templates/gemma4/gemma4-reasoning-effort.jinja`) on **`google/gemma-4-26B-A4B-it`**.

## End-to-End Reproduction (`reproduce_pipeline.sh`)

Run inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on an `8× H200` / `8× H100` node for the full Phase 1–7 pipeline (Phase 7 alone via `START_STAGE=7` also runs on `7× H100` with `STAGE7_NPROC=5`). The script requires download-only internet access (no private caches, no Docker-in-Docker, no HF/W&B logins):

```bash
# Full end-to-end lineage (Phase 1 SFT -> Phase 3 55 steps -> Phase 6 40 steps -> Phase 7 55 steps):
bash bio_posttrain/training/reproduce_pipeline.sh

# Or reproduce only Phase 7 (55 steps, seed=701) starting from the public Phase 6 checkpoint:
START_STAGE=7 STAGE7_NPROC=5 bash bio_posttrain/training/reproduce_pipeline.sh
```

What `reproduce_pipeline.sh` automates:
1. Installs missing bio/chem packages (`biopython`, `rdkit`, `statsmodels`, `lifelines`, `r-base-core`, `r-cran-survival`, `r-cran-ape`) and builds `/opt/vllm-venv` (`vllm==0.32.0`, `transformers==5.19.0`, pinned NCCL from `uv.lock`, Halo patches from `docker/`) in-place without rebuilding or restarting the image.
2. Downloads the public training datasets from `hackhalogemmabio/halo-ft-gemma-bio-datasets` and `LiteFold/RetroEnv-Curated` (train/stock/library only).
3. Executes the exact 4-stage released lineage with explicit `--max_steps`, seeds, and checkpoint handoffs:
   - **Phase 1 SFT:** `stage1_sft_gemma4_26b_ep8.yaml` (`8× GPU EP=8`, `2.0` epochs / `138` steps, `seed=42`).
   - **Phase 3 Online Env-GRPO:** `stage3_env_grpo_gemma4_26b_biochem_ep4.yaml` (`EP=4` + `2× TP=2 vLLM`, `--max_steps 55`, `seed=42`, from Phase 1 checkpoint).
   - **Phase 6 Online Env-GRPO:** `stage6_env_grpo_gemma4_26b_v7_ep4.yaml` (`EP=4` + `2× TP=2 vLLM`, `--max_steps 40`, `seed=601`, from Phase 3 `checkpoint-55`).
   - **Phase 7 Multi-Effort Online Env-GRPO:** `stage7_env_grpo_gemma4_26b_v8_6train_2vllm.yaml` (`DP=5` or `DP=6` FSDP2 ZeRO-3, `EP=1` + `1× TP=2 vLLM`, `max_steps=55`, `seed=701`, from Phase 6 `checkpoint-40`).

### Exact Historical Execution Notes (Continuations & Internal Splits)

For full transparency on how the released weights were originally trained under per-account credit limits:
- **Phase 3 continuation:** The initial run ran 10 kept steps (`seed=42`, `lr=5e-7`). After fixing a verifier bug, we resumed from `checkpoint-10` for 45 additional steps to cumulative RL step `55` with `seed=142` and `lr=3.5e-7` (`reports/stage3_ludo_step10to55_metrics.json`).
- **Phase 6 stopping point:** The YAML sets `max_steps: 60`; we stopped and selected `checkpoint-40` (cumulative RL step `95`, just over 1 epoch).
- **Phase 7 multi-account continuations on Brev:** The YAML sets `max_steps: 100` and `seed: 701`. Because Brev credits were split across three accounts (`$400` total on `7× H100`, `5train_2vllm`), the 55 updates were executed as three consecutive resumed segments: offset `0` (`seed=701`, steps 0–20), offset `20` (`seed=702`, steps 20–40), and offset `40` (`seed=704`, steps 40–55), reconstructing bit-exact `bf16` checkpoints between accounts via `brev/delta_checkpoint.py`.
- **Phase 7 internal validation split (`test_size: 0.067`):** `stage7_env_grpo_gemma4_26b_v8_6train_2vllm.yaml` loads the combined 491-row file `stage7_v8_all.jsonl` with `test_size: 0.067`. Halo's dataset loader (`halo/data/sources/loading.py`) applies its fixed-seed internal split over those 491 rows (yielding 33 internal micro-eval rows that differ from the standalone `eval_stage7_v8_stratified.jsonl` file). All 491 rows remain strictly disjoint from our 3 held-out suites and external OOD benchmarks.

## Stage-by-Stage Summary

| Stage | Method & Parallelism | Hardware / Platform | Steps (Cum. RL) | Seed(s) | Recipe YAML | Metrics & Checkpoint |
|---|---|---|---:|---|---|---|
| **Stage 1** | Full-parameter `bf16` SFT (`EP=8`, `5,602` traces) | `8× H200` (Modal) | `2` epochs (`0`) | `42` | `recipes/stage1_sft_gemma4_26b_ep8.yaml` | `eval_acc 93.62%` · `reports/stage1_sft_metrics.json` · HF `bio-halo-gemma-4-26b-a4b@stage1-sft` |
| **Stage 2a/2b/2c** *(Ablation)* | Offline GRPO + 5 White Circle policies (`1,002` groups / `7,219` completions) | `4×/8× H200` (Modal) | `1` epoch (`—`) | `42` | `recipes/stage2_offline_grpo_gemma4_26b_{lora_fsdp,ep8}.yaml` | `reports/stage2*_metrics.json`, `reports/WHITE_CIRCLE_OFFLINE_SCORING_REPORT.json` · HF `...@stage2b-offline-grpo-kl-lora` |
| **Stage 3** *(Released lineage)* | Online Env-GRPO (`EP=4` + `2× vLLM TP=2`, `636` train tasks) | `8× H200` (HF Jobs `h200x8`) | `55` (`55`) | `42` → `142` | `recipes/stage3_env_grpo_gemma4_26b_biochem_ep4.yaml` | `reports/stage3_*_metrics.json` · HF `...@stage3-step55` |
| **Stage 4a/4b/5** *(Ablation)* | OPSD self-distillation (`EP=8`) + Online Env-GRPO | `8× H200` (Modal) | `50` (`—`) | `42` | `recipes/stage4a_opsd_*.yaml`, `recipes/stage5_env_grpo_*.yaml` | Higher static LAB-Bench, dropped RetroBench: `reports/stage4a_opsd_eval_summary.json`, `reports/stage5_step50_eval_summary.json` |
| **Stage 6** *(Released lineage)* | Online Env-GRPO (`EP=4`, `326` recalibrated tasks, `submission_reward=0.0`) | `8× H200` (Modal) | `40` (`95`) | `601` | `recipes/stage6_env_grpo_gemma4_26b_v7_ep4.yaml` | `69.75%` 3-suite `20t`, `26.67%` RetroBench-150 · `reports/stage6_step40_eval_summary.json` · HF `...@stage6-step40` |
| **Stage 7** *(Final release)* | Multi-Effort Online Env-GRPO (`DP=5 FSDP2 ZeRO-3, EP=1` + `1× vLLM TP=2`, `491` rows / `test_size=0.067`) | `7× H100` (NVIDIA Brev) | `55` (`150`) | `701, 702, 704` | `recipes/stage7_env_grpo_gemma4_26b_v8_6train_2vllm.yaml` | `74.69%` 3-suite `20t`, `81.48%` BioLab, `30.00%` RetroBench-150, `10.0%/11.33%` RetroEnv-150, `41.85%` LAB-Bench no-CoT · HF **`bio-halo-gemma-4-26b-a4b@main`** (`stage7-step55`) |

## Key Components

- **`reproduce_pipeline.sh`:** Self-contained 4-stage reproduction script for the public Halo 1.3.0 Hopper image.
- **`halo_bio_env.py` & `run_env_grpo_bio.py`:** Ray `BioChemEnvironment` executing multi-turn BioLab, MolBio, RetroGen, RetroEnv, LAB-Reasoning, and BixNotebook rollouts inside Halo 1.3.0 Online Env-GRPO.
- **`brev/delta_checkpoint.py`:** Bit-exact `bf16` delta checkpointing (`SHA256`-verified across all 12 safetensors shards) used between Brev accounts.
- **Unit tests:** `pytest bio_posttrain/training/test_bio_env_cpu.py bio_posttrain/training/test_stage4_envs.py`.
