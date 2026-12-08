#!/usr/bin/env bash
set -euo pipefail

# Build an isolated /opt/vllm-venv (vLLM 0.32.0 + Halo patches + pinned NCCL) inside
# public.ecr.aws/whitecircle/halo:hopper-1.3.0, verify with Halo's official verify_image.py,
# and upload a cached tarball to hackhalogemmabio/halo-ft-gemma-bio-datasets for fast 8x H200 startup.

SRC_DIR="${1:-/data/hf_jobs_code/halo_docker_src}"
OUT_REPO="${2:-hackhalogemmabio/halo-ft-gemma-bio-datasets}"
OUT_PATH_IN_REPO="${3:-hf_jobs_cache/vllm_0320_halo_venv.tar.gz}"

echo "[1/6] Creating isolated Python 3.12 venv at /opt/vllm-venv..."
rm -rf /opt/vllm-venv /opt/vllm_patches /opt/nccl_compat /opt/halo
uv venv --python 3.12 /opt/vllm-venv

echo "[2/6] Installing vLLM 0.32.0 (cu130) + transformers==5.19.0 + pinned NCCL..."
NCCL_V=$(python3 "${SRC_DIR}/docker/nccl_pin.py" "${SRC_DIR}/uv.lock")
echo "Pinned NCCL version from uv.lock: ${NCCL_V}"

# Install vllm 0.32.0 with CUDA 13.0 PyTorch wheel index (matching Halo hopper-1.3.0)
uv pip install --python /opt/vllm-venv/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cu130 \
  --index-strategy unsafe-best-match \
  "vllm==0.32.0" \
  "transformers==5.19.0"

uv pip install --python /opt/vllm-venv/bin/python --no-deps "nvidia-nccl-cu13==${NCCL_V}"

echo "[3/6] Applying Halo vLLM source patches and runtime sitecustomize patches..."
mkdir -p /opt/halo /opt/vllm_patches /opt/nccl_compat/halo/weight_sync/transport
cp "${SRC_DIR}/docker/engine_source_patch.py" "${SRC_DIR}/docker/vllm/patches/patch_vllm_source.py" /opt/halo/
/opt/vllm-venv/bin/python /opt/halo/patch_vllm_source.py

cp "${SRC_DIR}/docker/vllm/patches/vllm_topp_split_guard_patch.py" \
   "${SRC_DIR}/docker/vllm/patches/vllm_layerwise_reload_patch.py" \
   "${SRC_DIR}/docker/vllm/patches/vllm_weight_transfer_reinit_patch.py" \
   "${SRC_DIR}/docker/vllm/patches/vllm_reasoning_forced_end_patch.py" \
   "${SRC_DIR}/docker/vllm/patches/vllm_thinking_budget_completion_patch.py" \
   "${SRC_DIR}/docker/vllm/patches/vllm_image_identity_patch.py" \
   "${SRC_DIR}/docker/vllm/patches/sitecustomize.py" \
   /opt/vllm_patches/

cp "${SRC_DIR}/docker/vllm/plugins/gpt_oss_text_tool_parser.py" /opt/gpt_oss_text_tool_parser.py
cp "${SRC_DIR}/docker/vllm/plugins/gpt_oss_reasoning_parser.py" /opt/gpt_oss_reasoning_parser.py

touch /opt/nccl_compat/halo/__init__.py \
      /opt/nccl_compat/halo/weight_sync/__init__.py \
      /opt/nccl_compat/halo/weight_sync/transport/__init__.py
echo 'from vllm.distributed.device_communicators.pynccl_wrapper import *' \
  > /opt/nccl_compat/halo/weight_sync/transport/nccl_library.py

echo "[4/6] Verifying vLLM venv with Halo official parity + verify_image.py..."
VLLM_SO=$(find /opt/vllm-venv -name "libnccl.so.2" | head -n 1)
echo "Found vLLM libnccl.so.2: ${VLLM_SO}"
export VLLM_NCCL_SO_PATH="${VLLM_SO}"
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENFORCE_STRICT_TOOL_CALLING=0
export VLLM_SERVER_DEV_MODE=1
export PYTHONPATH="/opt/vllm_patches:/opt/nccl_compat"

/opt/vllm-venv/bin/python "${SRC_DIR}/docker/nccl_pin.py" "${SRC_DIR}/uv.lock" --verify
/opt/vllm-venv/bin/python "${SRC_DIR}/docker/vllm/parity/check.py" "${SRC_DIR}/docker/vllm/parity"
/opt/vllm-venv/bin/python "${SRC_DIR}/docker/vllm/verify_image.py" release 0.32.0
echo "HALO_VLLM_VERIFY_IMAGE_PASSED!"

echo "[5/6] Packaging /opt/vllm-venv + patches (fast pigz/gzip)..."
tar -cf - -C / opt/vllm-venv opt/vllm_patches opt/nccl_compat opt/halo opt/gpt_oss_text_tool_parser.py opt/gpt_oss_reasoning_parser.py \
  | (command -v pigz >/dev/null && pigz -1 || gzip -1) > /tmp/vllm_0320_halo_venv.tar.gz
ls -lh /tmp/vllm_0320_halo_venv.tar.gz

echo "[6/6] Uploading tarball to HF dataset repo ${OUT_REPO}/${OUT_PATH_IN_REPO}..."
python3 - <<PY
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_file(
    path_or_fileobj="/tmp/vllm_0320_halo_venv.tar.gz",
    path_in_repo="${OUT_PATH_IN_REPO}",
    repo_id="${OUT_REPO}",
    repo_type="dataset",
    commit_message="Cache verified vLLM 0.32.0 Halo double-venv for HF Jobs Online Env-GRPO",
)
print("UPLOAD_COMPLETE")
PY
