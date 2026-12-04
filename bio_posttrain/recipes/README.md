# Halo 1.3.0 Training Recipes (`ft-gemma`)

Place SFT, offline-GRPO, and online/environmental GRPO YAML recipes for `google/gemma-4-26B-A4B-it` here.

- **Stage 1 (Kickstart SFT / Offline-GRPO):** Train on `hackhalogemmabio/halo-ft-gemma-bio-datasets` (`datasets/MASTER_ONPOLICY_GEMMA4_SFT.jsonl`, `datasets/MASTER_COMBINED_KICKSTART_SFT.jsonl`, or `datasets/MASTER_ALL_TRAJECTORIES.jsonl`).
- **Stage 2 (Calibrated GRPO):** Train on the calibrated `[25%, 75%]` RL task pool (targeting 800–1,200+ tasks across the 4 suites, strictly excluding the reserved held-out eval ranges in `../AGENTS.md`).
