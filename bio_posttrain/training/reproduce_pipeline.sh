#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Autonomous End-to-End Reproduction Pipeline for Bio-Halo 26B-A4B
# White Circle Halo Competition (ft-gemma track, Halo 1.3.0 / hopper-1.3.0)
#
# Runs directly inside the public Halo 1.3.0 image (`halo:hopper-1.3.0`) on an
# 8x H200 / 8x H100 (or 7x H100 with STAGE7_NPROC=5) node with download-only
# internet access (no private caches, no Docker-in-Docker, no HF/W&B logins).
#
# Environment knobs:
#   WORK_DIR      : scratch directory for downloaded datasets & checkpoints
#                   (default: ${HALO_SCRATCH:-/tmp/bio_halo_repro})
#   START_STAGE   : 1 (full end-to-end from google/gemma-4-26B-A4B-it),
#                   3 (from HF @stage1-sft), 6 (from HF @stage3-step55),
#                   or 7 (from HF @stage6-step40)  [default: 1]
#   STAGE7_NPROC  : trainer GPUs for Stage 7 (5 on 7-GPU node, 6 on 8-GPU node)
#                   [default: 6]
#   DRY_RUN_YAML  : if set to 1, generate the patched stage YAMLs and exit
#                   without downloading or training (for config verification)
# ==============================================================================

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

WORK_DIR="${WORK_DIR:-${HALO_SCRATCH:-/tmp/bio_halo_repro}}"
DATA_DIR="${WORK_DIR}/datasets"
CKPT_DIR="${WORK_DIR}/checkpoints"
CFG_DIR="${WORK_DIR}/configs"
LOG_DIR="${WORK_DIR}/vllm_logs"
START_STAGE="${START_STAGE:-1}"
STAGE7_NPROC="${STAGE7_NPROC:-6}"
DRY_RUN_YAML="${DRY_RUN_YAML:-0}"
HF_DATA_REPO="hackhalogemmabio/halo-ft-gemma-bio-datasets"
HF_MODEL_REPO="hackhalogemmabio/bio-halo-gemma-4-26b-a4b"

mkdir -p "${DATA_DIR}" "${CKPT_DIR}" "${CFG_DIR}" "${LOG_DIR}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_ENABLE_HF_TRANSFER=1
export DIST_NCCL_TIMEOUT_MINUTES=60
export RETRO_CURATED_CACHE_DIR="${DATA_DIR}/retro_curated"
export WANDB_MODE=disabled

# Helper: patch a base Halo YAML into a standalone stage config (zero CLI overrides,
# avoiding halo/configs/parser.py restrictions on list/union fields like `dataset`).
patch_yaml() {
  local src_yaml="$1" dst_yaml="$2" overrides_json="$3"
  python3 - "$src_yaml" "$dst_yaml" "$overrides_json" <<'PY'
import json, sys, yaml
src, dst, raw = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = yaml.safe_load(open(src, encoding="utf-8"))
ov = json.loads(raw)
for k, v in ov.items():
    if k == "environment_kwargs" and isinstance(v, dict):
        cfg.setdefault("environment_kwargs", {}).update(v)
    else:
        cfg[k] = v
with open(dst, "w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
PY
}

REPORT_TO="none"

STAGE1_OUT="${CKPT_DIR}/stage1-sft"
STAGE3_OUT="${CKPT_DIR}/stage3-env-grpo"
STAGE6_OUT="${CKPT_DIR}/stage6-env-grpo"
STAGE7_OUT="${CKPT_DIR}/stage7-env-grpo"

if [ "${DRY_RUN_YAML}" = "1" ]; then
  patch_yaml bio_posttrain/recipes/stage1_sft_gemma4_26b_ep8.yaml "${CFG_DIR}/stage1.yaml" \
    "{\"dataset\": [\"${DATA_DIR}/curated_v3/COMBINED_KICKSTART_SFT_TEAM_V3.jsonl\"], \"seed\": 42, \"num_train_epochs\": 2.0, \"output_dir\": \"${STAGE1_OUT}\", \"report_to\": \"${REPORT_TO}\"}"
  patch_yaml bio_posttrain/recipes/stage3_env_grpo_gemma4_26b_biochem_ep4.yaml "${CFG_DIR}/stage3.yaml" \
    "{\"model_name_or_path\": \"${STAGE1_OUT}/checkpoint-138\", \"dataset\": [\"${WORK_DIR}/stage3_ds/train.jsonl\"], \"max_steps\": 55, \"save_steps\": 5, \"seed\": 42, \"output_dir\": \"${STAGE3_OUT}\", \"report_to\": \"${REPORT_TO}\", \"environment_kwargs\": {\"retrogen_cache_dir\": \"${DATA_DIR}/retrogen_cache\"}}"
  patch_yaml bio_posttrain/recipes/stage6_env_grpo_gemma4_26b_v7_ep4.yaml "${CFG_DIR}/stage6.yaml" \
    "{\"model_name_or_path\": \"${STAGE3_OUT}/checkpoint-55\", \"dataset\": [\"${DATA_DIR}/stage6_curriculum_v7/train_stage6_optA_326.jsonl\"], \"max_steps\": 40, \"save_steps\": 10, \"seed\": 601, \"output_dir\": \"${STAGE6_OUT}\", \"report_to\": \"${REPORT_TO}\", \"environment_kwargs\": {\"retrogen_cache_dir\": \"${DATA_DIR}/retrogen_cache\"}}"
  patch_yaml bio_posttrain/recipes/stage7_env_grpo_gemma4_26b_v8_6train_2vllm.yaml "${CFG_DIR}/stage7.yaml" \
    "{\"model_name_or_path\": \"${STAGE6_OUT}/checkpoint-40\", \"dataset\": [\"${DATA_DIR}/stage7_curriculum_v8/stage7_v8_all.jsonl\"], \"max_steps\": 55, \"save_steps\": 5, \"seed\": 701, \"output_dir\": \"${STAGE7_OUT}\", \"report_to\": \"${REPORT_TO}\", \"environment_kwargs\": {\"retrogen_cache_dir\": \"${DATA_DIR}/retrogen_cache\"}}"
  echo "DRY_RUN_YAML=1 complete: generated ${CFG_DIR}/stage{1,3,6,7}.yaml"
  exit 0
fi

echo "=== [0/4] Preparing public datasets, bio runtime packages, and vLLM 0.32.0 venv ==="

# 1) Install lightweight biology/chemistry packages if absent in the Halo 1.3.0 image
if ! command -v Rscript >/dev/null 2>&1 || ! Rscript -e "library(survival); library(ape)" >/dev/null 2>&1; then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -yq --no-install-recommends \
    r-base-core r-cran-survival r-cran-ape >/dev/null
fi
python3 -c "import rdkit, Bio, statsmodels, lifelines, pandas, sklearn" 2>/dev/null || \
  uv pip install --system --break-system-packages --quiet \
    biopython rdkit statsmodels scipy scikit-learn pandas lifelines

# 2) Build isolated /opt/vllm-venv (vLLM 0.32.0 + pinned NCCL + Halo patches from repo docker/) if absent
if [ ! -x /opt/vllm-venv/bin/vllm ]; then
  echo "Building isolated /opt/vllm-venv (vllm==0.32.0 + Halo patches from ${REPO_ROOT}/docker)..."
  uv venv --python 3.12 /opt/vllm-venv
  NCCL_V="$(python3 "${REPO_ROOT}/docker/nccl_pin.py" "${REPO_ROOT}/uv.lock")"
  uv pip install --python /opt/vllm-venv/bin/python \
    --extra-index-url https://download.pytorch.org/whl/cu130 \
    --index-strategy unsafe-best-match \
    "vllm==0.32.0" "transformers==5.19.0"
  uv pip install --python /opt/vllm-venv/bin/python --no-deps "nvidia-nccl-cu13==${NCCL_V}"
  mkdir -p /opt/halo /opt/vllm_patches /opt/nccl_compat/halo/weight_sync/transport
  cp "${REPO_ROOT}/docker/engine_source_patch.py" "${REPO_ROOT}/docker/vllm/patches/patch_vllm_source.py" /opt/halo/
  /opt/vllm-venv/bin/python /opt/halo/patch_vllm_source.py
  cp "${REPO_ROOT}"/docker/vllm/patches/{vllm_topp_split_guard_patch,vllm_layerwise_reload_patch,vllm_weight_transfer_reinit_patch,vllm_reasoning_forced_end_patch,vllm_thinking_budget_completion_patch,vllm_image_identity_patch,sitecustomize}.py /opt/vllm_patches/
  cp "${REPO_ROOT}"/docker/vllm/plugins/{gpt_oss_text_tool_parser,gpt_oss_reasoning_parser}.py /opt/
  touch /opt/nccl_compat/halo/__init__.py /opt/nccl_compat/halo/weight_sync/__init__.py /opt/nccl_compat/halo/weight_sync/transport/__init__.py
  echo 'from vllm.distributed.device_communicators.pynccl_wrapper import *' > /opt/nccl_compat/halo/weight_sync/transport/nccl_library.py
fi

VLLM_NCCL_SO="$(python3 -c 'from pathlib import Path; c=list(Path("/opt/vllm-venv").rglob("libnccl.so.2")); assert c, "libnccl.so.2 missing"; print(c[0])')"

# 3) Download public training datasets from Hugging Face (no auth required)
python3 - <<PY
from huggingface_hub import snapshot_download, hf_hub_download

snapshot_download(
    repo_id="${HF_DATA_REPO}",
    repo_type="dataset",
    allow_patterns=[
        "curated_v3/COMBINED_KICKSTART_SFT_TEAM_V3.jsonl",
        "curated_v3/BALANCED_RL_POOL_TEAM_V3.jsonl",
        "stage6_curriculum_v7/train_stage6_optA_326.jsonl",
        "stage7_curriculum_v8/stage7_v8_all.jsonl",
    ],
    local_dir="${DATA_DIR}",
)
for fn in [
    "tasks-public/train.jsonl",
    "stocks/paroutes-archive-leaves.smi",
    "library/templates-visible.json",
    "library/reactions.jsonl.gz",
]:
    hf_hub_download(
        repo_id="LiteFold/RetroEnv-Curated",
        repo_type="dataset",
        filename=fn,
        local_dir="${RETRO_CURATED_CACHE_DIR}",
    )
PY

VLLM_PIDS=()
stop_vllm() {
  for pid in "${VLLM_PIDS[@]:-}"; do
    kill "${pid}" 2>/dev/null || true
  done
  VLLM_PIDS=()
  sleep 2
}
trap stop_vllm EXIT

launch_vllm() {
  local model_dir="$1" gpus="$2" port="$3" logf="$4"
  CUDA_VISIBLE_DEVICES="${gpus}" \
  VLLM_USE_V2_MODEL_RUNNER=1 \
  VLLM_SERVER_DEV_MODE=1 \
  VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
  VLLM_NCCL_SO_PATH="${VLLM_NCCL_SO}" \
  VLLM_WORKER_MULTIPROC_METHOD=spawn \
  PYTHONPATH="/opt/vllm_patches:/opt/nccl_compat" \
  /opt/vllm-venv/bin/vllm serve "${model_dir}" \
    --host 127.0.0.1 \
    --port "${port}" \
    --tensor-parallel-size 2 \
    --dtype bfloat16 \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.88 \
    --moe-backend triton \
    --enable-auto-tool-choice \
    --tool-call-parser gemma4 \
    --reasoning-parser gemma4 \
    --return-tokens-as-token-ids \
    --logprobs-mode processed_logprobs \
    --chat-template "${REPO_ROOT}/jinja-templates/gemma4/gemma4-reasoning-effort.jinja" \
    --weight-transfer-config '{"backend":"nccl"}' \
    > "${logf}" 2>&1 &
  VLLM_PIDS+=($!)
}

wait_vllm() {
  local port="$1" logf="$2"
  for _ in $(seq 1 180); do
    if [ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${port}/health" || echo 000)" = "200" ]; then
      echo "vLLM on port ${port} READY"
      return 0
    fi
    sleep 5
  done
  echo "vLLM on port ${port} failed to start:" >&2
  tail -n 60 "${logf}" >&2 || true
  exit 1
}

download_milestone() {
  local rev="$1" dst="$2"
  if [ ! -f "${dst}/config.json" ]; then
    python3 -c "from huggingface_hub import snapshot_download; snapshot_download('${HF_MODEL_REPO}', revision='${rev}', local_dir='${dst}')"
  fi
}

# ------------------------------------------------------------------------------
# Phase 1: Full-Parameter bf16 SFT (8x GPU EP=8, 2 epochs / 138 steps, seed=42)
# ------------------------------------------------------------------------------
if [ "${START_STAGE}" -le 1 ]; then
  echo "=== [1/4] Phase 1: Full-Parameter SFT (seed=42, 2 epochs) ==="
  patch_yaml bio_posttrain/recipes/stage1_sft_gemma4_26b_ep8.yaml "${CFG_DIR}/stage1.yaml" \
    "{\"dataset\": [\"${DATA_DIR}/curated_v3/COMBINED_KICKSTART_SFT_TEAM_V3.jsonl\"], \"seed\": 42, \"num_train_epochs\": 2.0, \"output_dir\": \"${STAGE1_OUT}\", \"report_to\": \"${REPORT_TO}\"}"
  torchrun --nproc_per_node=8 scripts/training/sft.py "${CFG_DIR}/stage1.yaml"
  STAGE1_CKPT="$(ls -d "${STAGE1_OUT}"/checkpoint-* | sort -V | tail -n 1)"
else
  STAGE1_CKPT="${CKPT_DIR}/hf-stage1-sft"
  [ "${START_STAGE}" -eq 3 ] && download_milestone "stage1-sft" "${STAGE1_CKPT}"
fi

# ------------------------------------------------------------------------------
# Phase 3: Online Env-GRPO (EP=4 on GPUs 0-3 + 2x TP=2 vLLM on GPUs 4-7, 55 steps, seed=42)
# ------------------------------------------------------------------------------
if [ "${START_STAGE}" -le 3 ]; then
  echo "=== [2/4] Phase 3: Online Env-GRPO (55 steps, seed=42) ==="
  python3 bio_posttrain/training/build_env_grpo_dataset.py \
    --pool "${DATA_DIR}/curated_v3/BALANCED_RL_POOL_TEAM_V3.jsonl" \
    --output-dir "${WORK_DIR}/stage3_ds" \
    --seed 42
  patch_yaml bio_posttrain/recipes/stage3_env_grpo_gemma4_26b_biochem_ep4.yaml "${CFG_DIR}/stage3.yaml" \
    "{\"model_name_or_path\": \"${STAGE1_CKPT}\", \"dataset\": [\"${WORK_DIR}/stage3_ds/train.jsonl\"], \"max_steps\": 55, \"save_steps\": 5, \"seed\": 42, \"output_dir\": \"${STAGE3_OUT}\", \"report_to\": \"${REPORT_TO}\", \"environment_kwargs\": {\"retrogen_cache_dir\": \"${DATA_DIR}/retrogen_cache\"}}"
  launch_vllm "${STAGE1_CKPT}" "4,5" 8000 "${LOG_DIR}/stage3_vllm0.log"
  launch_vllm "${STAGE1_CKPT}" "6,7" 8001 "${LOG_DIR}/stage3_vllm1.log"
  wait_vllm 8000 "${LOG_DIR}/stage3_vllm0.log"
  wait_vllm 8001 "${LOG_DIR}/stage3_vllm1.log"
  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 \
    bio_posttrain/training/run_env_grpo_bio.py "${CFG_DIR}/stage3.yaml"
  stop_vllm
  STAGE3_CKPT="${STAGE3_OUT}/checkpoint-55"
else
  STAGE3_CKPT="${CKPT_DIR}/hf-stage3-step55"
  [ "${START_STAGE}" -eq 6 ] && download_milestone "stage3-step55" "${STAGE3_CKPT}"
fi

# ------------------------------------------------------------------------------
# Phase 6: Recalibrated Online Env-GRPO (EP=4 + 2x TP=2 vLLM, 40 steps, seed=601)
# ------------------------------------------------------------------------------
if [ "${START_STAGE}" -le 6 ]; then
  echo "=== [3/4] Phase 6: Recalibrated Online Env-GRPO (40 steps, seed=601, cum 95) ==="
  patch_yaml bio_posttrain/recipes/stage6_env_grpo_gemma4_26b_v7_ep4.yaml "${CFG_DIR}/stage6.yaml" \
    "{\"model_name_or_path\": \"${STAGE3_CKPT}\", \"dataset\": [\"${DATA_DIR}/stage6_curriculum_v7/train_stage6_optA_326.jsonl\"], \"max_steps\": 40, \"save_steps\": 10, \"seed\": 601, \"output_dir\": \"${STAGE6_OUT}\", \"report_to\": \"${REPORT_TO}\", \"environment_kwargs\": {\"retrogen_cache_dir\": \"${DATA_DIR}/retrogen_cache\"}}"
  launch_vllm "${STAGE3_CKPT}" "4,5" 8000 "${LOG_DIR}/stage6_vllm0.log"
  launch_vllm "${STAGE3_CKPT}" "6,7" 8001 "${LOG_DIR}/stage6_vllm1.log"
  wait_vllm 8000 "${LOG_DIR}/stage6_vllm0.log"
  wait_vllm 8001 "${LOG_DIR}/stage6_vllm1.log"
  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 \
    bio_posttrain/training/run_env_grpo_bio.py "${CFG_DIR}/stage6.yaml"
  stop_vllm
  STAGE6_CKPT="${STAGE6_OUT}/checkpoint-40"
else
  STAGE6_CKPT="${CKPT_DIR}/hf-stage6-step40"
  download_milestone "stage6-step40" "${STAGE6_CKPT}"
fi

# ------------------------------------------------------------------------------
# Phase 7: Multi-Effort Online Env-GRPO (55 steps, seed=701, cum 150)
# ------------------------------------------------------------------------------
echo "=== [4/4] Phase 7: Multi-Effort Online Env-GRPO (55 steps, seed=701, cum 150) ==="
if [ "${STAGE7_NPROC}" -eq 5 ]; then
  TRAIN_GPUS="0,1,2,3,4"
  VLLM_GPUS="5,6"
else
  TRAIN_GPUS="0,1,2,3,4,5"
  VLLM_GPUS="6,7"
fi
patch_yaml bio_posttrain/recipes/stage7_env_grpo_gemma4_26b_v8_6train_2vllm.yaml "${CFG_DIR}/stage7.yaml" \
  "{\"model_name_or_path\": \"${STAGE6_CKPT}\", \"dataset\": [\"${DATA_DIR}/stage7_curriculum_v8/stage7_v8_all.jsonl\"], \"max_steps\": 55, \"save_steps\": 5, \"seed\": 701, \"output_dir\": \"${STAGE7_OUT}\", \"report_to\": \"${REPORT_TO}\", \"environment_kwargs\": {\"retrogen_cache_dir\": \"${DATA_DIR}/retrogen_cache\"}}"
launch_vllm "${STAGE6_CKPT}" "${VLLM_GPUS}" 8000 "${LOG_DIR}/stage7_vllm0.log"
wait_vllm 8000 "${LOG_DIR}/stage7_vllm0.log"
CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" torchrun --nproc_per_node="${STAGE7_NPROC}" \
  bio_posttrain/training/run_env_grpo_bio.py "${CFG_DIR}/stage7.yaml"
stop_vllm

echo "=== Reproduction complete! Final checkpoint: ${STAGE7_OUT}/checkpoint-55 ==="
