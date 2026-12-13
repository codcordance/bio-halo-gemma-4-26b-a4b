#!/usr/bin/env bash
set -euo pipefail

# Runs INSIDE an HF Jobs `h200` container (`$5/h`, 1x H200 141GB, 23 vCPU, 256 GB RAM).
# Serves the model locally via /opt/vllm-venv (`bf16`, exact parity with Halo training)
# and evaluates ALL benchmarks locally with ZERO Modal cost:
#   1. BioLab Held-Out (Primary, 3 seeds 42,43,44 = 54 eps)
#   2. LAB-Bench OOD (1,460 text Qs, reasoning_effort=off)
#   3. MolBio Held-Out (18x3 = 54 eps)
#   4. RetroGen Held-Out (18x3 = 54 eps)
#   5. RetroBench-150 Official Test (150 targets)
#   --> Intermediate upload to HF (saves Suites 1-5 before BixBench!)
#   6. BixBench OOD (59 unique capsules or 205 full)

export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false

MODEL_REPO="${MODEL_REPO:-Codcordance/gemma-4-26b-a4b-bio-halo-stage3}"
MODEL_REV="${MODEL_REV:-main}"
MODEL_DIR="${MODEL_DIR:-/tmp/eval_model_local}"
SERVED_NAME="${SERVED_NAME:-gemma4-bio-stage3-env-grpo}"
RUN_TAG="${RUN_TAG:-stage3_env_grpo}"
BIX_SUITE="${BIX_SUITE:-none}"
SUITES_TO_RUN="${SUITES_TO_RUN:-molbio,retrogen,retrobench150,labbench_low}"
LAB_MAX_TOKENS="${LAB_MAX_TOKENS:-8192}"
LAB_TEMP="${LAB_TEMP:-0.6}"
HELD_MAX_TURNS="${HELD_MAX_TURNS:-20}"
RETRO_MAX_TURNS="${RETRO_MAX_TURNS:-25}"
TURN_MAX_TOKENS="${TURN_MAX_TOKENS:-8192}"
THINKING_TOKEN_BUDGET="${THINKING_TOKEN_BUDGET:-6144}"
OUT_DIR="/tmp/eval_out/${RUN_TAG}"
CODE_SRC="${CODE_SRC:-/data/hf_jobs_code/bio_posttrain}"
VLLM_TARBALL="${VLLM_TARBALL:-/data/hf_jobs_cache/vllm_0320_halo_venv.tar.gz}"

mkdir -p "${OUT_DIR}" /tmp/vllm_eval_logs /workspace/jinja-templates/gemma4

echo "=== [1/7] Bootstrapping tools, syncing bio_posttrain code, extracting /opt/vllm-venv & downloading ${MODEL_REPO}@${MODEL_REV} ==="
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
if ! command -v python3.12 >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1 || ! command -v curl >/dev/null 2>&1 || ! command -v gcc >/dev/null 2>&1 || ! command -v ninja >/dev/null 2>&1; then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    python3 python3.12 python3.12-venv python3.12-dev curl ca-certificates gcc g++ libnuma1 ninja-build >/dev/null
fi
SYS_PY312="$(command -v python3.12)"
if ! command -v python3 >/dev/null 2>&1; then
  ln -sf "${SYS_PY312}" /usr/local/bin/python3
fi
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
  export PATH="$HOME/.local/bin:$PATH"
fi
rm -rf /workspace/bio_posttrain
cp -r "${CODE_SRC}" /workspace/bio_posttrain
if [ ! -f /workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja ] && [ -f /data/hf_jobs_code/jinja-templates/gemma4/gemma4-reasoning-effort.jinja ]; then
  cp /data/hf_jobs_code/jinja-templates/gemma4/gemma4-reasoning-effort.jinja /workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja
fi
export PYTHONPATH="/workspace:${PYTHONPATH:-}"
if [ ! -x /opt/vllm-venv/bin/vllm ]; then
  tar -xzf "${VLLM_TARBALL}" -C /
fi
# Ensure /opt/vllm-venv Python symlink resolves even on non-Halo base images (e.g., nvidia/cuda:12.8.1-devel-ubuntu24.04)
if ! /opt/vllm-venv/bin/python -c "import sys" >/dev/null 2>&1; then
  ln -sf "${SYS_PY312}" /opt/vllm-venv/bin/python
  ln -sf "${SYS_PY312}" /opt/vllm-venv/bin/python3
  ln -sf "${SYS_PY312}" /opt/vllm-venv/bin/python3.12
  if [ -f /opt/vllm-venv/pyvenv.cfg ]; then
    sed -i "s|^home = .*|home = $(dirname "${SYS_PY312}")|" /opt/vllm-venv/pyvenv.cfg
  fi
fi
uv pip install --python "${SYS_PY312}" --break-system-packages --quiet huggingface_hub hf_transfer biopython rdkit datasets statsmodels scipy scikit-learn
python3 - <<PY
import os, time
from huggingface_hub import snapshot_download
t0 = time.time()
dl_token = os.environ.get("MODEL_HF_TOKEN") or os.environ["HF_TOKEN"]
for attempt in range(1, 5):
    try:
        if attempt > 1:
            os.environ["HF_HUB_DISABLE_XET"] = "1"
        snapshot_download(
            repo_id="${MODEL_REPO}",
            revision="${MODEL_REV}",
            local_dir="${MODEL_DIR}",
            token=dl_token,
            max_workers=2,
        )
        break
    except Exception as exc:
        print(f"Download attempt {attempt}/4 failed: {exc}", flush=True)
        if attempt == 4:
            raise
        time.sleep(15 * attempt)
print(f"Downloaded ${MODEL_REPO}@${MODEL_REV} to ${MODEL_DIR} in {time.time() - t0:.1f}s", flush=True)
PY

echo "=== [2/7] Launching local vLLM 0.32.0 server (bf16, 65536 ctx) on 1x H200 ==="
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
  > /tmp/vllm_eval_logs/vllm.log 2>&1 &
VLLM_PID=$!

for i in $(seq 1 180); do
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "ERROR: vLLM exited prematurely!"; tail -n 200 /tmp/vllm_eval_logs/vllm.log; exit 1
  fi
  code=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/v1/models || echo 000)
  if [ "${code}" = "200" ]; then echo "vLLM READY after $((i * 5))s!"; break; fi
  if [ "${i}" = "180" ]; then
    echo "ERROR: vLLM failed to become healthy within 900s!"; tail -n 60 /tmp/vllm_eval_logs/vllm.log; exit 1
  fi
  sleep 5
done

has_suite() { [[ ",${SUITES_TO_RUN}," == *",$1,"* ]]; }

upload_results() {
  local phase="$1"
  python3 - <<PY
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(
    folder_path="${OUT_DIR}",
    path_in_repo="hf_jobs_evals/${RUN_TAG}",
    repo_id="hackhalogemmabio/halo-ft-gemma-bio-datasets",
    repo_type="dataset",
    commit_message="Upload HF Jobs 1xH200 eval results (${RUN_TAG} - ${phase})",
)
print("EVAL_UPLOAD_COMPLETE (${phase}): hf_jobs_evals/${RUN_TAG}", flush=True)
PY
}

if has_suite "diagnostic_sweep"; then
  echo "=== [3d/7] Running Stratified Weakness & Effort Diagnostic Sweep (LAB-250 med/high + Retro50 med/high + Official RetroEnv-Curated 60 low/med) ==="
  python3 /workspace/bio_posttrain/training/hf_jobs/run_stage6_diagnostic_sweep.py \
    --base-url http://127.0.0.1:8000/v1 \
    --model "${SERVED_NAME}" \
    --output-dir "${OUT_DIR}/diagnostic_sweep" \
    --run-tag "${RUN_TAG}"
fi

# Run LAB-Bench FIRST (~8-10 min -> fast verified upload!), then RetroBench/MolBio/RetroGen, then BioLab, then BixBench!
if has_suite "labbench_off"; then
  echo "=== [3a/7] Running LAB-Bench OOD (1,460 Qs, effort=off, max_tokens=4096, conc=128) ==="
  python3 /workspace/bio_posttrain/eval/run_labbench_eval.py \
    --model "${SERVED_NAME}" \
    --base-url http://127.0.0.1:8000/v1 \
    --api-key-env "" \
    --reasoning-effort off \
    --max-tokens 4096 \
    --temperature 0.0 \
    --concurrency 128 \
    --output-dir "${OUT_DIR}/labbench_off"
  upload_results "labbench_off"
fi

if has_suite "labbench_low"; then
  echo "=== [3b/7] Running LAB-Bench OOD (1,460 Qs, effort=low, T=${LAB_TEMP}, max_tokens=${LAB_MAX_TOKENS}, thinking_budget=${THINKING_TOKEN_BUDGET}, conc=64) ==="
  python3 /workspace/bio_posttrain/eval/run_labbench_eval.py \
    --model "${SERVED_NAME}" \
    --base-url http://127.0.0.1:8000/v1 \
    --api-key-env "" \
    --reasoning-effort low \
    --max-tokens "${LAB_MAX_TOKENS}" \
    --thinking-token-budget "${THINKING_TOKEN_BUDGET}" \
    --temperature "${LAB_TEMP}" \
    --concurrency 64 \
    --output-dir "${OUT_DIR}/labbench_low"
  upload_results "labbench_low"
fi

OTHER_LIST=()
for s in retrobench150 molbio retrogen; do
  if has_suite "$s"; then OTHER_LIST+=("$s"); fi
done
if [ "${#OTHER_LIST[@]}" -gt 0 ]; then
  OTHER_CSV=$(IFS=,; echo "${OTHER_LIST[*]}")
  echo "=== [4/7] Running ${OTHER_CSV} (molbio/retrogen max_turns=${HELD_MAX_TURNS}, retrobench150 max_turns=${RETRO_MAX_TURNS}, max_tokens=${TURN_MAX_TOKENS}, thinking_budget=${THINKING_TOKEN_BUDGET}) ==="
  python3 /workspace/bio_posttrain/training/hf_jobs/run_all_evals_local.py \
    --base-url http://127.0.0.1:8000/v1 \
    --model "${SERVED_NAME}" \
    --output-dir "${OUT_DIR}/other_suites" \
    --suites "${OTHER_CSV}" \
    --seeds 42,43,44 \
    --molbio-max-turns "${HELD_MAX_TURNS}" \
    --retro-max-turns "${RETRO_MAX_TURNS}" \
    --max-tokens "${TURN_MAX_TOKENS}" \
    --thinking-token-budget "${THINKING_TOKEN_BUDGET}"
  upload_results "retro_molbio"
fi

if has_suite "biolab"; then
  echo "=== [5/7] Running BioLab Held-Out (Primary, 3 seeds = 54 eps, max_turns=${HELD_MAX_TURNS}, max_tokens=${TURN_MAX_TOKENS}, conc=18) ==="
  python3 /workspace/bio_posttrain/eval/run_heldout_eval.py \
    --model "${SERVED_NAME}" \
    --base-url http://127.0.0.1:8000/v1 \
    --backend local \
    --seeds 42,43,44 \
    --max-turns "${HELD_MAX_TURNS}" \
    --max-tokens "${TURN_MAX_TOKENS}" \
    --concurrency 18 \
    --output-dir "${OUT_DIR}/biolab_local"
  upload_results "biolab"
fi

if has_suite "retroenv_official"; then
  echo "=== [5b/7] Running Official LiteFold/RetroEnv-Curated 150/150 (09-retroenv 4 tools, low + medium, 30t) ==="
  python3 -u /workspace/bio_posttrain/training/brev/run_stage7_eval_suite.py \
    retroenv-official --base-url http://127.0.0.1:8000/v1 --model "${SERVED_NAME}" \
    --output-dir "${OUT_DIR}/retroenv_official_150" --efforts low,medium --max-tasks 150 --concurrency 48
  upload_results "retroenv_official"
fi

echo "=== [6/7] Core suites complete & uploaded! ==="

if [ "${BIX_SUITE}" != "none" ]; then
  echo "=== [7/7] Installing BixBench tools & running ${BIX_SUITE} ==="
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    samtools bedtools bcftools seqtk gawk jq unzip r-base >/dev/null 2>&1 || true
  uv pip install --python "${SYS_PY312}" --break-system-packages --quiet openpyxl pydeseq2 lifelines scanpy anndata >/dev/null 2>&1 || true
  python3 /workspace/bio_posttrain/training/hf_jobs/run_all_evals_local.py \
    --base-url http://127.0.0.1:8000/v1 \
    --model "${SERVED_NAME}" \
    --output-dir "${OUT_DIR}/bixbench" \
    --suites "${BIX_SUITE}" \
    --max-tokens "${TURN_MAX_TOKENS}" \
    --thinking-token-budget "${THINKING_TOKEN_BUDGET}"
  upload_results "final_with_${BIX_SUITE}"
fi
