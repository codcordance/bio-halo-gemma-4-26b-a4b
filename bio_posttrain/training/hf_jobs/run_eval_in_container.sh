#!/usr/bin/env bash
set -euo pipefail

# Runs INSIDE an HF Jobs `h200` container (`$5/h`, 1x H200 141GB, 23 vCPU, 256 GB RAM).
# Serves the mounted model locally via /opt/vllm-venv (`bf16_fp8_kv` = 100% bf16 weights + 2x KV cache)
# and evaluates ALL benchmarks locally with ZERO Modal cost:
#   1. BioLab Held-Out (Primary, 3 seeds 42,43,44 = 54 eps)
#   2. MolBio Held-Out (18x3 = 54 eps)
#   3. RetroGen Held-Out (18x3 = 54 eps)
#   4. RetroBench-150 Official Test (150 targets)
#   5. LAB-Bench OOD (1,460 text Qs)
#   6. BixBench OOD (59 unique capsules or 205 full)

export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false

MODEL_REPO="${MODEL_REPO:-Codcordance/gemma-4-26b-a4b-bio-halo-stage3}"
MODEL_REV="${MODEL_REV:-main}"
MODEL_DIR="${MODEL_DIR:-/tmp/eval_model_local}"
SERVED_NAME="${SERVED_NAME:-gemma4-bio-stage3-env-grpo}"
RUN_TAG="${RUN_TAG:-stage3_env_grpo}"
BIX_SUITE="${BIX_SUITE:-bixbench59}"
OUT_DIR="/tmp/eval_out/${RUN_TAG}"
CODE_SRC="${CODE_SRC:-/data/hf_jobs_code/bio_posttrain}"
VLLM_TARBALL="${VLLM_TARBALL:-/data/hf_jobs_cache/vllm_0320_halo_venv.tar.gz}"

mkdir -p "${OUT_DIR}" /tmp/vllm_eval_logs

echo "=== [1/6] Syncing bio_posttrain code & extracting /opt/vllm-venv ==="
rm -rf /workspace/bio_posttrain
cp -r "${CODE_SRC}" /workspace/bio_posttrain
export PYTHONPATH="/workspace:${PYTHONPATH:-}"
if [ ! -x /opt/vllm-venv/bin/vllm ]; then
  tar -xzf "${VLLM_TARBALL}" -C /
fi
uv pip install --system --quiet biopython rdkit datasets
python3 - <<PY
import os, time
from huggingface_hub import snapshot_download
t0 = time.time()
snapshot_download(
    repo_id="${MODEL_REPO}",
    revision="${MODEL_REV}",
    local_dir="${MODEL_DIR}",
    token=os.environ["HF_TOKEN"],
    max_workers=16,
)
print(f"Downloaded ${MODEL_REPO}@${MODEL_REV} to ${MODEL_DIR} in {time.time() - t0:.1f}s", flush=True)
PY

echo "=== [2/6] Installing light R/bioinfo tools for BixBench (if needed) ==="
if [ "${BIX_SUITE}" != "none" ]; then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    samtools bedtools bcftools seqtk gawk jq unzip r-base >/dev/null 2>&1 || true
  uv pip install --system --quiet scikit-learn statsmodels openpyxl pydeseq2 lifelines scanpy anndata >/dev/null 2>&1 || true
fi

echo "=== [3/6] Launching local vLLM 0.32.0 server (bf16_fp8_kv) on 1x H200 ==="
cleanup() { kill "${VLLM_PID:-}" 2>/dev/null || true; }
trap cleanup EXIT

VLLM_WORKER_MULTIPROC_METHOD=spawn \
/opt/vllm-venv/bin/vllm serve "${MODEL_DIR}" \
  --served-model-name "${SERVED_NAME}" \
  --host 127.0.0.1 \
  --port 8000 \
  --dtype bfloat16 \
  --kv-cache-dtype fp8 \
  --max-model-len 32768 \
  --max-num-seqs 256 \
  --gpu-memory-utilization 0.92 \
  --moe-backend triton \
  --enable-auto-tool-choice \
  --tool-call-parser gemma4 \
  --reasoning-parser gemma4 \
  --chat-template /workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja \
  > /tmp/vllm_eval_logs/vllm.log 2>&1 &
VLLM_PID=$!

for i in $(seq 1 180); do
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "ERROR: vLLM exited prematurely!"; tail -n 60 /tmp/vllm_eval_logs/vllm.log; exit 1
  fi
  code=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/v1/models || echo 000)
  if [ "${code}" = "200" ]; then echo "vLLM READY after $((i * 5))s!"; break; fi
  sleep 5
done

echo "=== [4/6] Running BioLab Held-Out (Primary, 3 seeds = 54 eps) & LAB-Bench (1,460 Qs) ==="
python3 /workspace/bio_posttrain/eval/run_heldout_eval.py \
  --model "${SERVED_NAME}" \
  --base-url http://127.0.0.1:8000/v1 \
  --backend local \
  --seeds 42,43,44 \
  --output-dir "${OUT_DIR}/biolab_local"

python3 /workspace/bio_posttrain/eval/run_labbench_eval.py \
  --model "${SERVED_NAME}" \
  --base-url http://127.0.0.1:8000/v1 \
  --output-dir "${OUT_DIR}/labbench"

echo "=== [5/6] Running MolBio (54 eps), RetroGen (54 eps), RetroBench-150 & ${BIX_SUITE} ==="
SUITES="molbio,retrogen,retrobench150"
if [ "${BIX_SUITE}" != "none" ]; then
  SUITES="${SUITES},${BIX_SUITE}"
fi
python3 /workspace/bio_posttrain/training/hf_jobs/run_all_evals_local.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model "${SERVED_NAME}" \
  --output-dir "${OUT_DIR}/other_suites" \
  --suites "${SUITES}" \
  --seeds 42,43,44

echo "=== [6/6] Uploading all evaluation summaries to HF dataset repo ==="
python3 - <<PY
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(
    folder_path="${OUT_DIR}",
    path_in_repo="hf_jobs_evals/${RUN_TAG}",
    repo_id="hackhalogemmabio/halo-ft-gemma-bio-datasets",
    repo_type="dataset",
    commit_message="Upload HF Jobs 1xH200 full eval results (${RUN_TAG})",
)
print("EVAL_UPLOAD_COMPLETE: hf_jobs_evals/${RUN_TAG}")
PY
