#!/usr/bin/env bash
set -euo pipefail

# Runs INSIDE an HF Jobs `h200` container (`$5/h`, 1x H200 141GB, 23 vCPU, 256 GB RAM).
# Serves `stage6-step40` locally via cached /opt/vllm-venv (bf16, 65536 ctx, gemma4-reasoning-effort.jinja)
# and executes 2-phase adaptive pass@8 calibration (`k_scout=4 -> k_full=8`) on one shard of Stage 7 candidates.

export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false

MODEL_REPO="${MODEL_REPO:-hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3}"
MODEL_REV="${MODEL_REV:-stage6-step40}"
MODEL_DIR="${MODEL_DIR:-/tmp/cal_model_local}"
SERVED_NAME="${SERVED_NAME:-stage6-step40-cal}"
CANDIDATES_PATH="${CANDIDATES_PATH:-/data/stage7_candidates/candidates_stage7_v8.jsonl}"
HF_SUBDIR="${HF_SUBDIR:-stage7_calibration_v8}"
SHARD_IDX="${SHARD_IDX:-0}"
NUM_SHARDS="${NUM_SHARDS:-3}"
K_SCOUT="${K_SCOUT:-4}"
K_FULL="${K_FULL:-8}"
MIN_PROMOTE="${MIN_PROMOTE:-1}"
MAX_PROMOTE="${MAX_PROMOTE:-3}"
MAX_TURNS="${MAX_TURNS:-16}"
CONCURRENCY="${CONCURRENCY:-64}"
RDKIT_WORKERS="${RDKIT_WORKERS:-12}"
CODE_SRC="${CODE_SRC:-/data/hf_jobs_code/bio_posttrain}"
VLLM_TARBALL="${VLLM_TARBALL:-/data/hf_jobs_cache/vllm_0320_halo_venv.tar.gz}"
OUT_DIR="/tmp/stage7_cal_out/shard${SHARD_IDX}of${NUM_SHARDS}"

mkdir -p "${OUT_DIR}" /tmp/vllm_cal_logs /workspace/jinja-templates/gemma4

echo "=== [1/4] Bootstrapping tools, R, Python scientific stack & /opt/vllm-venv ==="
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  python3 python3.12 python3.12-venv python3.12-dev curl ca-certificates \
  gcc g++ libnuma1 ninja-build r-base-core >/dev/null
SYS_PY312="$(command -v python3.12)"
ln -sf "${SYS_PY312}" /usr/local/bin/python3
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
  export PATH="$HOME/.local/bin:$PATH"
fi

rm -rf /workspace/bio_posttrain
cp -r "${CODE_SRC}" /workspace/bio_posttrain
cp /data/hf_jobs_code/jinja-templates/gemma4/gemma4-reasoning-effort.jinja \
   /workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja
export PYTHONPATH="/workspace:${PYTHONPATH:-}"

if [ ! -x /opt/vllm-venv/bin/vllm ]; then
  tar -xzf "${VLLM_TARBALL}" -C /
fi
if ! /opt/vllm-venv/bin/python -c "import sys" >/dev/null 2>&1; then
  ln -sf "${SYS_PY312}" /opt/vllm-venv/bin/python
  ln -sf "${SYS_PY312}" /opt/vllm-venv/bin/python3
  ln -sf "${SYS_PY312}" /opt/vllm-venv/bin/python3.12
  if [ -f /opt/vllm-venv/pyvenv.cfg ]; then
    sed -i "s|^home = .*|home = $(dirname "${SYS_PY312}")|" /opt/vllm-venv/pyvenv.cfg
  fi
fi

uv pip install --python "${SYS_PY312}" --break-system-packages --quiet \
  huggingface_hub hf_transfer numpy pandas scipy statsmodels scikit-learn lifelines biopython rdkit datasets

echo "=== [2/4] Downloading ${MODEL_REPO}@${MODEL_REV} + resuming any prior shard progress ==="
python3 - <<PY
import os, time
from huggingface_hub import snapshot_download, hf_hub_download
t0 = time.time()
tok = os.environ["HF_TOKEN"]
for attempt in range(1, 5):
    try:
        if attempt > 1:
            os.environ["HF_HUB_DISABLE_XET"] = "1"
        snapshot_download(
            repo_id="${MODEL_REPO}",
            revision="${MODEL_REV}",
            local_dir="${MODEL_DIR}",
            token=tok,
            max_workers=2,
        )
        break
    except Exception as exc:
        print(f"Download attempt {attempt}/4 failed: {exc}", flush=True)
        if attempt == 4:
            raise
        time.sleep(15 * attempt)
print(f"Downloaded ${MODEL_REPO}@${MODEL_REV} in {time.time() - t0:.1f}s", flush=True)

# Resume existing shard progress if present on HF dataset repo
fname = "cal_shard${SHARD_IDX}of${NUM_SHARDS}.jsonl"
try:
    p = hf_hub_download(
        repo_id="hackhalogemmabio/halo-ft-gemma-bio-datasets",
        repo_type="dataset",
        filename=f"${HF_SUBDIR}/{fname}",
        token=tok,
    )
    import shutil
    shutil.copyfile(p, "${OUT_DIR}/" + fname)
    print(f"Resumed prior shard progress from ${HF_SUBDIR}/{fname}", flush=True)
except Exception:
    print("Starting fresh shard (no prior progress on HF).", flush=True)
PY

echo "=== [3/4] Launching local vLLM 0.32.0 server (bf16, 65536 ctx, gemma4-reasoning-effort) ==="
cleanup() { kill "${VLLM_PID:-}" 2>/dev/null || true; }
trap cleanup EXIT

VLLM_USE_V2_MODEL_RUNNER=1 \
VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
VLLM_WORKER_MULTIPROC_METHOD=spawn \
PYTHONPATH="/opt/vllm_patches:/opt/nccl_compat" \
/opt/vllm-venv/bin/vllm serve "${MODEL_DIR}" \
  --served-model-name "${SERVED_NAME}" \
  --host 127.0.0.1 \
  --port 8000 \
  --dtype bfloat16 \
  --max-model-len 65536 \
  --max-num-seqs 256 \
  --gpu-memory-utilization 0.90 \
  --moe-backend triton \
  --enable-auto-tool-choice \
  --tool-call-parser gemma4 \
  --reasoning-parser gemma4 \
  --chat-template /workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja \
  > /tmp/vllm_cal_logs/vllm.log 2>&1 &
VLLM_PID=$!

for i in $(seq 1 180); do
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "ERROR: vLLM exited prematurely!"; tail -n 150 /tmp/vllm_cal_logs/vllm.log; exit 1
  fi
  code=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/v1/models || echo 000)
  if [ "${code}" = "200" ]; then echo "vLLM READY after $((i * 5))s!"; break; fi
  if [ "${i}" = "180" ]; then
    echo "ERROR: vLLM failed to become healthy within 900s!"; tail -n 60 /tmp/vllm_cal_logs/vllm.log; exit 1
  fi
  sleep 5
done

echo "=== [4/4] Running Stage 7 adaptive pass@8 calibration (shard ${SHARD_IDX}/${NUM_SHARDS}) ==="
python3 /workspace/bio_posttrain/training/hf_jobs/calibrate_stage7_hf_local.py \
  --candidates "${CANDIDATES_PATH}" \
  --base-url http://127.0.0.1:8000/v1 \
  --model "${SERVED_NAME}" \
  --output-dir "${OUT_DIR}" \
  --shard-idx "${SHARD_IDX}" \
  --num-shards "${NUM_SHARDS}" \
  --k-scout "${K_SCOUT}" \
  --k-full "${K_FULL}" \
  --min-promote "${MIN_PROMOTE}" \
  --max-promote "${MAX_PROMOTE}" \
  --max-turns "${MAX_TURNS}" \
  --concurrency "${CONCURRENCY}" \
  --rdkit-workers "${RDKIT_WORKERS}" \
  --retrogen-cache-dir /data/hf_jobs_cache/retrogen_v1 \
  --hf-repo hackhalogemmabio/halo-ft-gemma-bio-datasets \
  --hf-subdir "${HF_SUBDIR}" \
  --upload-every 30
