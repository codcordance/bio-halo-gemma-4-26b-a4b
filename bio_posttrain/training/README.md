# Post-Training Rounds & Reproduction Guide (`bio_posttrain/training/`)

All runs use **Halo 1.3.0** (`hopper-1.3.0`, full-parameter `bf16`, `vLLM 0.32.0`, `jinja-templates/gemma4/gemma4-reasoning-effort.jinja`) on **`google/gemma-4-26B-A4B-it`**.

## Stage-by-Stage Lineage

| Stage | Method & Parallelism | Hardware / Platform | Steps (Cum. RL) | Recipe YAML | Launcher / Script | Metrics & Checkpoint |
|---|---|---|---:|---|---|---|
| **Stage 1** | Full-parameter `bf16` SFT (`EP=8`, `5,602` traces) | `8× H200` (Modal) | `2` epochs (`0`) | `recipes/stage1_sft_gemma4_26b_ep8.yaml` | `training/run_halo_modal.py` | `eval_acc 93.62%` · `reports/stage1_sft_metrics.json` · HF `bio-halo-gemma-4-26b-a4b@stage1-sft` |
| **Stage 2a/2b/2c** *(Ablation)* | Offline GRPO + 5 White Circle policies (`1,002` groups / `7,219` completions): `kl=0` collapse vs `kl=0.05` recovery | `4×/8× H200` (Modal) | `1` epoch (`—`) | `recipes/stage2_offline_grpo_gemma4_26b_{lora_fsdp,ep8}.yaml` | `recipes/whitecircle/` + `training/run_halo_modal.py` | `reports/stage2*_metrics.json`, `reports/WHITE_CIRCLE_OFFLINE_SCORING_REPORT.json` · HF `...@stage2b-offline-grpo-kl-lora` |
| **Stage 3** *(Released lineage)* | Online Env-GRPO (`EP=4` + `2× vLLM TP=2`, `636` train tasks) | `8× H200` (HF Jobs `h200x8`) | `55` (`55`) | `recipes/stage3_env_grpo_gemma4_26b_biochem_ep4.yaml` | `training/run_env_grpo_bio.py`, `training/hf_jobs/launch_env_grpo_hf.sh` | `reports/stage3_*_metrics.json` · HF `...@stage3-step55` |
| **Stage 4a/4b/5** *(Ablation)* | OPSD self-distillation (`EP=8`) + Online Env-GRPO | `8× H200` (Modal) | `50` (`—`) | `recipes/stage4a_opsd_*.yaml`, `recipes/stage5_env_grpo_*.yaml` | `training/run_stage4b_grpo_modal.py` | Higher static LAB-Bench, dropped RetroBench: `reports/stage4a_opsd_eval_summary.json`, `reports/stage5_step50_eval_summary.json` |
| **Stage 6** *(Released lineage)* | Online Env-GRPO (`EP=4`, `326` recalibrated tasks, `submission_reward=0.0`) | `8× H200` (Modal) | `40` (`95`) | `recipes/stage6_env_grpo_gemma4_26b_v7_ep4.yaml` | `training/run_env_grpo_bio.py` | `69.75%` 3-suite `20t`, `26.67%` RetroBench-150 · `reports/stage6_step40_eval_summary.json` · HF `...@stage6-step40` |
| **Stage 7** *(Final release)* | Multi-Effort Online Env-GRPO (`EP=5` + `2× vLLM TP=2`, `458` `low`/`med`/`high` tasks, `0` NaNs, live pass `45.25% → 57.00%`) | `7× H100` (NVIDIA Brev) | `55` (`150`) | `recipes/stage7_env_grpo_gemma4_26b_v8_6train_2vllm.yaml` | `training/brev/run_stage7_brev.sh` | `74.69%` 3-suite `20t`, `81.48%` BioLab, `30.00%` RetroBench-150, `10.0%/11.33%` Official RetroEnv-150, `41.85%` LAB-Bench no-CoT · `reports/stage7_env_grpo_metrics.json` · HF **`bio-halo-gemma-4-26b-a4b@main`** (`stage7-step55`) |

## Key Components

- **`halo_bio_env.py` & `run_env_grpo_bio.py`:** Ray `BioChemEnvironment` executing multi-turn BioLab, MolBio, RetroGen, RetroEnv, LAB-Reasoning, and BixNotebook rollouts inside Halo 1.3.0 Online Env-GRPO.
- **`brev/delta_checkpoint.py`:** Bit-exact `bf16` delta checkpointing (`SHA256`-verified across all 12 safetensors shards) used to save intermediate Stage 7 checkpoints and reconstruct full `51.64 GB` checkpoints.
- **`hf_jobs/`:** Single-container double-venv training (`run_env_grpo_in_container.sh`), multi-effort `pass@8` calibration (`calibrate_stage7_hf_local.py`), and `1× H200` evaluation (`run_eval_in_container.sh`, `run_qwen4_eval_in_container.sh`, `run_all_evals_local.py`).
- **Unit tests:** `pytest bio_posttrain/training/test_bio_env_cpu.py bio_posttrain/training/test_stage4_envs.py`.
