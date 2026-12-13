# Reproducible 3-Seed Held-Out Evaluation (`eval/`)

Single-command, 3-seed evaluation runner (`finetune.eval_command` in `competition/submission.yaml`) comparing base `google/gemma-4-26B-A4B-it` against our Halo 1.3.0 post-trained checkpoint.

## Strictly Held-Out Split (Zero Contamination)

Defined immutably in `bio_posttrain/eval/heldout_manifest.py` (72 held-out tasks, 18 per suite), strictly inside the reserved ranges from `bio_posttrain/AGENTS.md` and tuned to non-ceiling, Oracle-validated dynamic ranges:
- **BioLab:** `seed >= 90000` (`90000..90017`, 5 pure-stdlib families calibrated in `13%–75%`, 18 tasks runnable locally in Halo Docker & on Modal; excludes 94–100% ceiling v7 families)
- **MolBio:** `seed >= 91000` (`91000..91017`, 6 families calibrated at `d=1..3` in `18%–50%` base range × 3 seeds)
- **RetroGen:** `task_offset >= 180` (`180..197`, 5 hardened families across `d=1..3`, 18 tasks)
- **ChemOpt:** `lead_offset >= 110` on `solvable_leads_v3.json` (`110..167`, strictly Brad's 3 Oracle-B-validated families `detox_ames_cyp3a4`, `leadopt_herg_sol`, `metab_shield_scaffoldhop` × 6 leads each across verified solvable difficulties)

Every run executes a mandatory zero-contamination preflight audit against `bio_posttrain/reports/BALANCED_RL_POOL_TEAM_V3.jsonl`, `BALANCED_RL_POOL_V2.jsonl`, and `CALIBRATED_*.jsonl` (checking `seed >= 90000`, `lead_idx >= 150` including `_L###`, and `task_idx >= 180`) before launching any episode.

## Commands

### 1. Deterministic Zero-GPU Self-Test & Contamination Audit

```bash
python3 bio_posttrain/eval/run_heldout_eval.py --backend selftest
```

### 2. Local Token-Free 3-Seed Eval (Halo Rerun Environment)

Serve the model locally on port 8000 with vLLM 0.32.0:

```bash
vllm serve hackhalogemmabio/bio-halo-gemma-4-26b-a4b \
  --dtype bfloat16 --tensor-parallel-size 2 --max-model-len 65536 \
  --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
  --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja
```

Then run (honors `VLLM_SERVER_URL` automatically if set by the evaluation harness, defaulting to `http://127.0.0.1:8000/v1`):

```bash
# Base model:
python3 bio_posttrain/eval/run_heldout_eval.py \
  --model google/gemma-4-26B-A4B-it \
  --backend local \
  --seeds 42,43,44 --max-turns 20 --max-tokens 8192 --concurrency 27 \
  --output-dir /tmp/halo-bio-eval/base

# Final Champion (Bio-Halo 26B-A4B, main = stage7-step55):
python3 bio_posttrain/eval/run_heldout_eval.py \
  --model hackhalogemmabio/bio-halo-gemma-4-26b-a4b \
  --backend local \
  --seeds 42,43,44 --max-turns 20 --max-tokens 8192 --concurrency 27 \
  --output-dir /tmp/halo-bio-eval/bio_halo

# Alternative with explicit local base-url:
python3 bio_posttrain/eval/run_heldout_eval.py \
  --model hackhalogemmabio/bio-halo-gemma-4-26b-a4b \
  --base-url http://localhost:8000/v1 \
  --backend local \
  --seeds 42,43,44 \
  --output-dir /tmp/halo-bio-eval/posttrained
```

### 3. Full 4-Suite 3-Seed Eval on Modal

```bash
python3 bio_posttrain/eval/run_heldout_eval.py \
  --model hackhalogemmabio/bio-halo-gemma-4-26b-a4b \
  --base-url https://<your-vllm-endpoint>.modal.run/v1 \
  --backend modal \
  --seeds 42,43,44 \
  --output-dir /tmp/halo-bio-eval/modal_posttrained
```

### 4. Generate Base-vs-Posttrained Comparison & `submission.yaml` Block

```bash
python3 bio_posttrain/eval/compare_eval_results.py \
  --baseline /tmp/halo-bio-eval/base/eval_summary.json \
  --candidate /tmp/halo-bio-eval/posttrained/eval_summary.json
```

### 5. External OOD Benchmark Runners

- **LAB-Bench (1,460 text Qs):** `python3 bio_posttrain/eval/run_labbench_eval.py --base-url <url> --model <model>`
- **RetroBench-150 Official Test (`LiteFold/RetroEnv-Curated`):** `modal run bio_posttrain/eval/run_retrobench_test_modal.py --base-url <url> --model <model>`
- **BixBench Real Bioinformatics Capsules:** `modal run bio_posttrain/eval/run_bixbench_eval_modal.py --base-url <url> --model <model> --split-per-question` (includes 32k context guard, `enable_thinking=False` final extraction, and Nebius `google/gemma-3-27b-it` open-answer judge).

See [`../reports/POSTTRAIN_EVAL_SUMMARY.md`](../reports/POSTTRAIN_EVAL_SUMMARY.md) for all comparative results across Base, Stage 1 SFT, Stage 2a (`kl=0` ablation), Stage 2b KL LoRA, and Stage 2c KL Full-Param EP=8.
