#!/usr/bin/env bash
set -euo pipefail

# One-command full benchmark suite launcher on HF Jobs `h200` (`$5/h`, 1x H200, 23 vCPU, 256 GB RAM).
# Evaluates any HF model repo on BioLab (54 eps), MolBio (54 eps), RetroGen (54 eps),
# RetroBench-150, LAB-Bench (1,460 Qs), and BixBench (59 or 205 capsules).
#
# Usage:
#   bash bio_posttrain/training/hf_jobs/launch_eval_hf.sh \
#     --model-repo Codcordance/gemma-4-26b-a4b-bio-halo-stage3 \
#     --run-tag stage3_env_grpo_step60 \
#     --bix-suite bixbench59

MODEL_REPO=""
MODEL_REV="main"
RUN_TAG="stage3_env_grpo"
BIX_SUITE="none"
SUITES_TO_RUN="biolab,labbench_low,molbio,retrogen,retrobench150"
LAB_MAX_TOKENS="8192"
HELD_MAX_TURNS="20"
RETRO_MAX_TURNS="25"
TURN_MAX_TOKENS="8192"
THINKING_TOKEN_BUDGET="6144"
TIMEOUT="180m"
IMAGE="${IMAGE:-nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04}"
DETACH=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-repo) MODEL_REPO="$2"; shift 2 ;;
    --model-rev) MODEL_REV="$2"; shift 2 ;;
    --run-tag) RUN_TAG="$2"; shift 2 ;;
    --bix-suite) BIX_SUITE="$2"; shift 2 ;;
    --suites) SUITES_TO_RUN="$2"; shift 2 ;;
    --lab-max-tokens) LAB_MAX_TOKENS="$2"; shift 2 ;;
    --held-max-turns) HELD_MAX_TURNS="$2"; shift 2 ;;
    --retro-max-turns) RETRO_MAX_TURNS="$2"; shift 2 ;;
    --turn-max-tokens) TURN_MAX_TOKENS="$2"; shift 2 ;;
    --thinking-token-budget) THINKING_TOKEN_BUDGET="$2"; shift 2 ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --detach|-d) DETACH=1; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

: "${MODEL_REPO:?--model-repo is required (e.g. Codcordance/gemma-4-26b-a4b-bio-halo-stage3)}"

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
: "${HF_TOKEN:?HF_TOKEN must be set}"
OPT_SECRETS=()
if [ "${BIX_SUITE}" != "none" ]; then
  : "${NEBIUS_API_KEY:?NEBIUS_API_KEY must be set (for BixBench grading)}"
  export NEBIUS_API_KEY
  OPT_SECRETS+=(--secrets NEBIUS_API_KEY)
fi

DETACH_FLAG=()
[ "${DETACH}" -eq 1 ] && DETACH_FLAG=(-d)

export HF_TOKEN
exec uvx --from huggingface_hub hf jobs run \
  "${DETACH_FLAG[@]}" \
  --name "eval-${RUN_TAG}" \
  --flavor h200 \
  --timeout "${TIMEOUT}" \
  --secrets HF_TOKEN \
  "${OPT_SECRETS[@]}" \
  --env "MODEL_REPO=${MODEL_REPO}" \
  --env "MODEL_REV=${MODEL_REV}" \
  --env "SERVED_NAME=${RUN_TAG}" \
  --env "RUN_TAG=${RUN_TAG}" \
  --env "BIX_SUITE=${BIX_SUITE}" \
  --env "SUITES_TO_RUN=${SUITES_TO_RUN}" \
  --env "LAB_MAX_TOKENS=${LAB_MAX_TOKENS}" \
  --env "HELD_MAX_TURNS=${HELD_MAX_TURNS}" \
  --env "RETRO_MAX_TURNS=${RETRO_MAX_TURNS}" \
  --env "TURN_MAX_TOKENS=${TURN_MAX_TOKENS}" \
  --env "THINKING_TOKEN_BUDGET=${THINKING_TOKEN_BUDGET}" \
  -v "hf://datasets/hackhalogemmabio/halo-ft-gemma-bio-datasets:/data:ro" \
  "${IMAGE}" \
  -- bash /data/hf_jobs_code/bio_posttrain/training/hf_jobs/run_eval_in_container.sh
