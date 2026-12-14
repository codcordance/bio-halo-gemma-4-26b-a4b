# Post-Training Rounds & Reproduction Guide (`bio_posttrain/training/`)

All post-training runs use **Halo 1.3.0** (`hopper-1.3.0`, full-parameter `bf16`, `vLLM 0.32.0`, `jinja-templates/gemma4/gemma4-reasoning-effort.jinja`) on top of **`google/gemma-4-26B-A4B-it`**.

## Complete Stage-by-Stage Lineage

| Stage | Method & Parallelism | Hardware / Platform | Steps (Cum. RL) | Recipe YAML | Launcher / Script | Metrics & Checkpoint |
|---|---|---|---:|---|---|---|
| **Stage 1** | Full-Param `bf16` SFT (`EP=8`, `5,602` traces) | `8× H200` (Modal) | `2` epochs (`0`) | `recipes/stage1_sft_gemma4_26b_ep8.yaml` | `training/run_halo_modal.py` | `eval_acc 93.62%` · `reports/stage1_sft_metrics.json` · HF `bio-halo-gemma-4-26b-a4b@stage1-sft` |
| **Stage 2a/2b/2c** *(Ablation)* | Offline-GRPO + 5 White Circle policies (`1,002` groups / `7,219` completions): `kl=0` collapse vs `kl=0.05` recovery | `4×/8× H200` (Modal) | `1` epoch (`—`) | `recipes/stage2_offline_grpo_gemma4_26b_{lora_fsdp,ep8}.yaml` | `recipes/whitecircle/` + `training/run_halo_modal.py` | `reports/stage2*_metrics.json`, `reports/WHITE_CIRCLE_OFFLINE_SCORING_REPORT.json` |
| **Stage 3** *(Winning Path)* | Online Env-GRPO (`EP=4` + `2× vLLM TP=2`, `0.017 nats` NCCL parity) | `8× H200` (HF Jobs `h200x8`) | `55` (`55`) | `recipes/stage3_env_grpo_gemma4_26b_biochem_ep4.yaml` | `training/run_env_grpo_bio.py`, `training/hf_jobs/launch_env_grpo_hf.sh` | `reports/stage3_*_metrics.json` · HF `...@stage3-step55` |
| **Stage 4a/4b/5** *(Ablation)* | OPSD knowledge distillation (`EP=8`) + V4/V6 Online Env-GRPO | `8× H200` (Modal) | `50` (`—`) | `recipes/stage4a_opsd_*.yaml`, `recipes/stage5_env_grpo_*.yaml` | `training/run_stage4b_grpo_modal.py` | Documented trade-off (higher static QA, lower tool-use transfer): `reports/stage4a_opsd_eval_summary.json`, `reports/stage5_step50_eval_summary.json` |
| **Stage 6** *(Winning Path)* | V7 Pure Online Env-GRPO (`EP=4`, `326` re-calibrated tasks, `submission_reward=0.0`) | `8× H200` (Modal) | `40` (`95`) | `recipes/stage6_env_grpo_gemma4_26b_v7_ep4.yaml` | `training/run_env_grpo_bio.py` | `69.75%` 3-Suite `20t`, `26.67%` RetroBench-150 · `reports/stage6_step40_eval_summary.json` · HF `...@stage6-step40` |
| **Stage 7** *(🏆 Champion)* | **V8 Multi-Effort Online Env-GRPO** (`EP=5` + `2× vLLM TP=2`, `458` `low`/`med`/`high` calibrated tasks, `0` NaNs, live pass `45.25% → 57.00%`) | `7× H100` (NVIDIA Brev) | `55` (`150`) | `recipes/stage7_env_grpo_gemma4_26b_v8_6train_2vllm.yaml` | `training/brev/run_stage7_brev.sh` | **`74.69%` 3-Suite `20t`, `81.48%` BioLab, `30.00%` RetroBench-150, `10.0%/11.33%` Official RetroEnv-150 (`15×` Base), `41.85%` LAB-Bench no-CoT** · `reports/stage7_env_grpo_metrics.json` · HF **`bio-halo-gemma-4-26b-a4b@main`** (`stage7-step55`) |

## Key Engineering Components

- **`halo_bio_env.py` & `run_env_grpo_bio.py`:** Native Ray `BioChemEnvironment` executing live multi-turn BioLab, MolBio, RetroGen, Official RetroEnv, LAB-Reasoning, and BixNotebook rollouts inside Halo 1.3.0 Online Env-GRPO.
- **`brev/delta_checkpoint.py`:** Bit-exact BF16 delta checkpointing (`SHA256`-verified across all 12 safetensors shards) used to save every 5-step milestone during Stage 7 on Brev and reconstruct full `51.64 GB` Hugging Face checkpoints.
- **`hf_jobs/`:** Turnkey single-container double-venv training (`run_env_grpo_in_container.sh`), multi-effort `pass@8` calibration (`calibrate_stage7_hf_local.py`), and `1× H200` evaluation (`run_eval_in_container.sh`, `run_qwen4_eval_in_container.sh`, `run_all_evals_local.py`).
- **Unit tests:** `pytest bio_posttrain/training/test_bio_env_cpu.py bio_posttrain/training/test_stage4_envs.py`.
