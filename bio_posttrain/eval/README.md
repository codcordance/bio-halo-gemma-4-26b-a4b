# Reproducible Evaluation (`eval/`)

Place the single-command evaluation runner (`finetune.eval_command` in `competition/submission.yaml`) here.

- Must score both the unmodified base model (`google/gemma-4-26B-A4B-it`) and the Halo post-trained checkpoint across **3 seeds** on strictly disjoint public evaluation data (BixBench / RetroEnv `test` / reserved held-out seeds `>= 90000`, `lead_offset >= 150`, `task_offset >= 180`).
- Must run cleanly without private API keys or package installs inside the Halo 1.3.0 rerun environment (or document any public HF dataset/model downloads).
