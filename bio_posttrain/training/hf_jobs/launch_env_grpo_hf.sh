#!/usr/bin/env bash
set -euo pipefail

# One-command reproducible launcher for Halo 1.3.0 Online Environmental GRPO on HF Jobs (`h200x8`).
# Works identically for any teammate (Remy, Ludo, Brad) using their own HF_TOKEN ($150 HF credits).
#
# Usage:
#   # 1. Smoke test (3 steps, ~20m, ~$12-15):
#   bash bio_posttrain/training/hf_jobs/launch_env_grpo_hf.sh --mode smoke
#
#   # 2. Full Online Env-GRPO run from Stage 1 SFT (30 steps, ~2h15m, ~$90):
#   bash bio_posttrain/training/hf_jobs/launch_env_grpo_hf.sh --mode train --max-steps 30 --timeout 155m
#
#   # 3. Continue from Remy's Stage 3 checkpoint-10 (e.g., Ludo's $150 HF credits, +35 steps):
#   MODEL_HF_TOKEN="<read_token_for_codcordance>" \
#   bash bio_posttrain/training/hf_jobs/launch_env_grpo_hf.sh \
#     --mode train \
#     --model-repo Codcordance/gemma-4-26b-a4b-bio-halo-stage3 \
#     --out-repo <LUDO_HF_USER>/gemma-4-26b-a4b-bio-halo-stage3-cont \
#     --max-steps 35 --save-steps 10 --eval-steps 10 --timeout 180m
#
# Required env vars (or sourced from ~/.env.bixbench & ~/.cache/huggingface/token):
#   HF_TOKEN, WANDB_API_KEY
# Optional env vars:
#   MODEL_HF_TOKEN (if --model-repo is private under another HF account), WHITECIRCLE_API_KEY

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

MODE="smoke"
MAX_STEPS=""
SAVE_STEPS="10"
EVAL_STEPS="10"
TIMEOUT=""
FLAVOR="h200x8"
MODEL_REPO="${MODEL_REPO:-hackhalogemmabio/gemma-4-26b-a4b-bio-halo}"
MODEL_REV="${MODEL_REV:-main}"
HF_OUT_REPO=""
HF_OUT_BRANCH="main"
SUPER_SQUASH="${SUPER_SQUASH_AFTER_UPLOAD:-0}"
TAG_STEP_OFFSET="${TAG_STEP_OFFSET:-0}"
SKIP_SYNC=0
DETACH=0
EXTRA_TRAINER_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --max-steps) MAX_STEPS="$2"; shift 2 ;;
    --save-steps) SAVE_STEPS="$2"; shift 2 ;;
    --eval-steps) EVAL_STEPS="$2"; shift 2 ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    --flavor) FLAVOR="$2"; shift 2 ;;
    --model-repo) MODEL_REPO="$2"; shift 2 ;;
    --model-rev) MODEL_REV="$2"; shift 2 ;;
    --out-repo) HF_OUT_REPO="$2"; shift 2 ;;
    --out-branch) HF_OUT_BRANCH="$2"; shift 2 ;;
    --super-squash) SUPER_SQUASH="$2"; shift 2 ;;
    --tag-offset) TAG_STEP_OFFSET="$2"; shift 2 ;;
    --skip-sync) SKIP_SYNC=1; shift ;;
    --detach|-d) DETACH=1; shift ;;
    --) shift; EXTRA_TRAINER_ARGS+=("$@"); break ;;
    *) EXTRA_TRAINER_ARGS+=("$1"); shift ;;
  esac
done

if [ -f "${HOME}/.env.bixbench" ]; then
  set -a
  # shellcheck disable=SC1090
  source "${HOME}/.env.bixbench"
  set +a
fi

if [ -z "${HF_TOKEN:-}" ] && [ -f "${HOME}/.cache/huggingface/token" ]; then
  HF_TOKEN="$(cat "${HOME}/.cache/huggingface/token")"
  export HF_TOKEN
fi

: "${HF_TOKEN:?HF_TOKEN must be set (or present in ~/.cache/huggingface/token)}"
: "${WANDB_API_KEY:?WANDB_API_KEY must be set}"

HF_USER=$(uvx --from huggingface_hub hf auth whoami 2>/dev/null | head -n 1 | awk '{print $1}' | sed 's/^user=//')
HF_USER="${HF_USER:-Codcordance}"

if [ "${MODE}" = "smoke" ]; then
  MAX_STEPS="${MAX_STEPS:-3}"
  TIMEOUT="${TIMEOUT:-35m}"
  JOB_NAME="stage3-env-grpo-smoke"
  HF_OUT_REPO="${HF_OUT_REPO:-${HF_USER}/gemma-4-26b-a4b-bio-halo-stage3-smoke}"
  SKIP_UPLOAD_ENV="1"
  EXTRA_TRAINER_ARGS+=(--max_steps="${MAX_STEPS}" --save_strategy=no --eval_on_start=false --eval_strategy=no --run_name="stage3-env-grpo-smoke-hf")
else
  MAX_STEPS="${MAX_STEPS:-30}"
  TIMEOUT="${TIMEOUT:-155m}"
  JOB_NAME="stage3-env-grpo-biochem-ep4"
  HF_OUT_REPO="${HF_OUT_REPO:-hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3}"
  SKIP_UPLOAD_ENV="0"
  EXTRA_TRAINER_ARGS+=(--max_steps="${MAX_STEPS}" --save_steps="${SAVE_STEPS}" --eval_steps="${EVAL_STEPS}")
fi

if [ "${SKIP_SYNC}" -eq 0 ]; then
  echo "Syncing bio_posttrain/ code to hackhalogemmabio/halo-ft-gemma-bio-datasets/hf_jobs_code/bio_posttrain..."
  cd "${REPO_ROOT}"
  uv run --no-project --with huggingface_hub python3 - <<'PY'
import os, shutil, tempfile
from pathlib import Path
from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
with tempfile.TemporaryDirectory() as td:
    dst = Path(td) / "bio_posttrain"
    shutil.copytree(
        "bio_posttrain",
        dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "runs", "trajectories", "*.tar.gz", "*.jsonl"),
    )
    # BALANCED_RL_POOL_TEAM_V3.jsonl is already mounted at /data/curated_v3/
    api.upload_folder(
        folder_path=str(dst),
        path_in_repo="hf_jobs_code/bio_posttrain",
        repo_id="hackhalogemmabio/halo-ft-gemma-bio-datasets",
        repo_type="dataset",
        commit_message="Sync bio_posttrain code for HF Jobs Online Env-GRPO",
    )
print("CODE_SYNC_OK")
PY
fi

DETACH_FLAG=()
if [ "${DETACH}" -eq 1 ]; then
  DETACH_FLAG=(-d)
fi

OPTIONAL_SECRETS=()
if [ -n "${WHITECIRCLE_API_KEY:-}" ]; then
  export WHITECIRCLE_API_KEY
  OPTIONAL_SECRETS+=(--secrets WHITECIRCLE_API_KEY)
fi
if [ -n "${MODEL_HF_TOKEN:-}" ]; then
  export MODEL_HF_TOKEN
  OPTIONAL_SECRETS+=(--secrets MODEL_HF_TOKEN)
fi

echo "Submitting HF Job '${JOB_NAME}' (flavor=${FLAVOR}, timeout=${TIMEOUT}, model=${MODEL_REPO}@${MODEL_REV}, out=${HF_OUT_REPO}@${HF_OUT_BRANCH})..."
export HF_TOKEN WANDB_API_KEY
exec uvx --from huggingface_hub hf jobs run \
  "${DETACH_FLAG[@]}" \
  --name "${JOB_NAME}" \
  --flavor "${FLAVOR}" \
  --timeout "${TIMEOUT}" \
  --secrets HF_TOKEN \
  --secrets WANDB_API_KEY \
  "${OPTIONAL_SECRETS[@]}" \
  --env "MODEL_REPO=${MODEL_REPO}" \
  --env "MODEL_REV=${MODEL_REV}" \
  --env "HF_OUT_REPO=${HF_OUT_REPO}" \
  --env "HF_OUT_BRANCH=${HF_OUT_BRANCH}" \
  --env "SKIP_UPLOAD=${SKIP_UPLOAD_ENV}" \
  --env "SUPER_SQUASH_AFTER_UPLOAD=${SUPER_SQUASH}" \
  --env "TAG_STEP_OFFSET=${TAG_STEP_OFFSET}" \
  --env "WANDB_ENTITY=${WANDB_ENTITY:-remy-siahaan}" \
  --env "WANDB_PROJECT=${WANDB_PROJECT:-halo}" \
  -v hf://datasets/hackhalogemmabio/halo-ft-gemma-bio-datasets:/data:ro \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 \
  -- bash /data/hf_jobs_code/bio_posttrain/training/hf_jobs/run_env_grpo_in_container.sh "${EXTRA_TRAINER_ARGS[@]}"
