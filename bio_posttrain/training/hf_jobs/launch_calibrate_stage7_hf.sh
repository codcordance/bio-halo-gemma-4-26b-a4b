#!/usr/bin/env bash
set -euo pipefail

# Launch N parallel HF Jobs `h200` shards (`$5/h` each) for Stage 7 multi-effort pass@8 calibration.
# Uses `~/.env.hf_justin` by default (override via HF_TOKEN env var).
#
# Usage:
#   bash bio_posttrain/training/hf_jobs/launch_calibrate_stage7_hf.sh \
#     --num-shards 3 --timeout 210m --hf-subdir stage7_calibration_v8

MODEL_REPO="hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3"
MODEL_REV="stage6-step40"
CANDIDATES_PATH="/data/stage7_candidates/candidates_stage7_v8.jsonl"
HF_SUBDIR="stage7_calibration_v8"
NUM_SHARDS=3
START_SHARD=0
END_SHARD=""
K_SCOUT=4
K_FULL=8
MIN_PROMOTE=1
MAX_PROMOTE=3
MAX_TURNS=16
CONCURRENCY=64
TIMEOUT="210m"
IMAGE="${IMAGE:-nvidia/cuda:13.0.3-cudnn-devel-ubuntu24.04}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-repo) MODEL_REPO="$2"; shift 2 ;;
    --model-rev) MODEL_REV="$2"; shift 2 ;;
    --candidates-path) CANDIDATES_PATH="$2"; shift 2 ;;
    --hf-subdir) HF_SUBDIR="$2"; shift 2 ;;
    --num-shards) NUM_SHARDS="$2"; shift 2 ;;
    --start-shard) START_SHARD="$2"; shift 2 ;;
    --end-shard) END_SHARD="$2"; shift 2 ;;
    --k-scout) K_SCOUT="$2"; shift 2 ;;
    --k-full) K_FULL="$2"; shift 2 ;;
    --min-promote) MIN_PROMOTE="$2"; shift 2 ;;
    --max-promote) MAX_PROMOTE="$2"; shift 2 ;;
    --max-turns) MAX_TURNS="$2"; shift 2 ;;
    --concurrency) CONCURRENCY="$2"; shift 2 ;;
    --timeout) TIMEOUT="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

if [ -z "${END_SHARD}" ]; then
  END_SHARD=$((NUM_SHARDS - 1))
fi

if [ -z "${HF_TOKEN:-}" ] && [ -f "${HOME}/.env.hf_justin" ]; then
  # shellcheck disable=SC1090
  source "${HOME}/.env.hf_justin"
  export HF_TOKEN="${HF_JUSTIN_TOKEN}"
fi
: "${HF_TOKEN:?HF_TOKEN must be set (or ~/.env.hf_justin present)}"

for S in $(seq "${START_SHARD}" "${END_SHARD}"); do
  echo "Launching Stage 7 calibration shard ${S}/${NUM_SHARDS} on HF Jobs h200 (timeout=${TIMEOUT})..."
  uvx --from huggingface_hub hf jobs run \
    -d \
    --name "cal-s7-s${S}of${NUM_SHARDS}" \
    --flavor h200 \
    --timeout "${TIMEOUT}" \
    --secrets HF_TOKEN \
    --env "MODEL_REPO=${MODEL_REPO}" \
    --env "MODEL_REV=${MODEL_REV}" \
    --env "CANDIDATES_PATH=${CANDIDATES_PATH}" \
    --env "HF_SUBDIR=${HF_SUBDIR}" \
    --env "SHARD_IDX=${S}" \
    --env "NUM_SHARDS=${NUM_SHARDS}" \
    --env "K_SCOUT=${K_SCOUT}" \
    --env "K_FULL=${K_FULL}" \
    --env "MIN_PROMOTE=${MIN_PROMOTE}" \
    --env "MAX_PROMOTE=${MAX_PROMOTE}" \
    --env "MAX_TURNS=${MAX_TURNS}" \
    --env "CONCURRENCY=${CONCURRENCY}" \
    -v "hf://datasets/hackhalogemmabio/halo-ft-gemma-bio-datasets:/data:ro" \
    "${IMAGE}" \
    -- bash /data/hf_jobs_code/bio_posttrain/training/hf_jobs/run_calibrate_stage7_in_container.sh
done
