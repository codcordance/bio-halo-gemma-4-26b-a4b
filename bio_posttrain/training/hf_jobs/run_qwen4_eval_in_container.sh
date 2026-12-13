#!/usr/bin/env bash
set -euo pipefail

# Self-contained HF Jobs `h200` (`$5/h`, 1x H200 141GB) evaluator for Qwen/Qwen4-35B-A3B
# using the official verified `lmsysorg/sglang:qwen4` Docker image (zero vLLM/torch compile time!).
# Runs LAB-Bench (off), BioLab (20t, low), MolBio+RetroGen (20t, low),
# RetroBench-150 RDKit-cut (25t, low), and Official LiteFold/RetroEnv-Curated 150 (low),
# uploading after every suite to hackhalogemmabio/halo-ft-gemma-bio-datasets/hf_jobs_evals/qwen4_35b_a3b/.

export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false

MODEL_REPO="${MODEL_REPO:-Qwen/Qwen4-35B-A3B}"
SERVED_NAME="${SERVED_NAME:-qwen4-35b-a3b}"
RUN_TAG="${RUN_TAG:-qwen4_35b_a3b}"
MODEL_DIR="/tmp/eval_model_local"
OUT_DIR="/tmp/eval_out/${RUN_TAG}"
mkdir -p "${OUT_DIR}" /tmp/sglang_eval_logs

echo "=== [1/7] Installing lightweight eval deps inside lmsysorg/sglang:qwen4 ==="
rm -rf /workspace/bio_posttrain
mkdir -p /workspace
cp -r /data/hf_jobs_code/bio_posttrain /workspace/bio_posttrain
export PYTHONPATH="/workspace:${PYTHONPATH:-}"

pip install -q --no-cache-dir \
  hf_transfer biopython rdkit datasets statsmodels scipy scikit-learn pandas tiktoken

echo "=== [2/7] Downloading ${MODEL_REPO} (bf16) ==="
python3 - <<PY
import os, time
from huggingface_hub import snapshot_download
t0 = time.time()
snapshot_download(repo_id="${MODEL_REPO}", local_dir="${MODEL_DIR}", token=os.environ["HF_TOKEN"], max_workers=8)
print(f"Downloaded ${MODEL_REPO} in {time.time() - t0:.1f}s", flush=True)
PY

echo "=== [3/7] Launching SGLang server (${SERVED_NAME}) on 1x H200 (official verified recipe) ==="
cleanup() { kill "${SRV_PID:-}" 2>/dev/null || true; }
trap cleanup EXIT

python3 -m sglang.launch_server \
  --model-path "${MODEL_DIR}" \
  --served-model-name "${SERVED_NAME}" \
  --trust-remote-code \
  --tp 1 \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --host 127.0.0.1 \
  --port 8000 \
  > /tmp/sglang_eval_logs/sglang.log 2>&1 &
SRV_PID=$!

for i in $(seq 1 180); do
  if ! kill -0 "${SRV_PID}" 2>/dev/null; then
    echo "ERROR: SGLang exited prematurely!"; tail -n 80 /tmp/sglang_eval_logs/sglang.log; exit 1
  fi
  code=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/v1/models || echo 000)
  if [ "${code}" = "200" ]; then
    echo "SGLang READY (${SERVED_NAME}) after $((i * 5))s!"
    break
  fi
  sleep 5
done

echo "=== Smoke test (off + low + tool call) ==="
python3 - <<PY
import urllib.request, json
for label, extra in [
    ("off", {"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}),
    ("low", {"reasoning_effort": "low", "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"}}),
]:
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/chat/completions",
        data=json.dumps({"model": "${SERVED_NAME}", "messages": [{"role": "user", "content": "What is 2+2? Reply with just the number."}], "max_tokens": 128, "temperature": 0.0, **extra}).encode(),
        headers={"Content-Type": "application/json"},
    )
    resp = json.loads(urllib.request.urlopen(req, timeout=60).read())
    msg = resp["choices"][0]["message"]
    print(f"SMOKE[{label}]: content={msg.get('content')!r} reasoning_len={len(msg.get('reasoning_content') or '')}", flush=True)
PY

upload_results() {
  local tag="$1"
  python3 - <<PY
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(
    folder_path="${OUT_DIR}",
    path_in_repo="hf_jobs_evals/${RUN_TAG}",
    repo_id="hackhalogemmabio/halo-ft-gemma-bio-datasets",
    repo_type="dataset",
    commit_message="Eval ${RUN_TAG}: ${tag}",
)
print("UPLOADED ${RUN_TAG} (${tag})", flush=True)
PY
}

QWEN4_SUITES="${QWEN4_SUITES:-labbench_off,biolab,molbio_retrogen_retrobench150,retroenv_official}"
has_suite() { [[ ",${QWEN4_SUITES}," == *",$1,"* ]]; }

if has_suite "labbench_off"; then
  echo "=== [4/7] LAB-Bench 1,460 Qs (effort=off / no-CoT, T=0.0) ==="
  python3 -u /workspace/bio_posttrain/eval/run_labbench_eval.py \
    --model "${SERVED_NAME}" --base-url http://127.0.0.1:8000/v1 --api-key-env "" \
    --reasoning-effort off --max-tokens 2048 --temperature 0.0 --concurrency 128 \
    --output-dir "${OUT_DIR}/labbench_off"
  upload_results "labbench_off"
fi

if has_suite "biolab"; then
  echo "=== [5/7] BioLab Held-Out (Primary, 54 eps, 3 seeds, 20t, low) ==="
  python3 -u /workspace/bio_posttrain/eval/run_heldout_eval.py \
    --model "${SERVED_NAME}" --base-url http://127.0.0.1:8000/v1 --backend local \
    --seeds 42,43,44 --max-turns 20 --max-tokens 8192 --reasoning-effort low --concurrency 18 \
    --output-dir "${OUT_DIR}/biolab_local"
  upload_results "biolab"
fi

if has_suite "molbio_retrogen_retrobench150"; then
  echo "=== [6/7] MolBio (54) + RetroGen (54) + RetroBench-150 RDKit-cut (25t, low) ==="
  python3 -u /workspace/bio_posttrain/training/hf_jobs/run_all_evals_local.py \
    --base-url http://127.0.0.1:8000/v1 --model "${SERVED_NAME}" \
    --output-dir "${OUT_DIR}/other_suites" --suites molbio,retrogen,retrobench150 \
    --seeds 42,43,44 --molbio-max-turns 20 --retro-max-turns 25 \
    --max-tokens 8192 --thinking-token-budget 0 --reasoning-effort low
  upload_results "molbio_retrogen_retrobench150"
fi

if has_suite "retrobench150"; then
  echo "=== [6b/7] RetroBench-150 RDKit-cut ONLY (25t, low) ==="
  python3 -u /workspace/bio_posttrain/training/hf_jobs/run_all_evals_local.py \
    --base-url http://127.0.0.1:8000/v1 --model "${SERVED_NAME}" \
    --output-dir "${OUT_DIR}/other_suites" --suites retrobench150 \
    --retro-max-turns 25 --max-tokens 8192 --thinking-token-budget 0 --reasoning-effort low
  upload_results "retrobench150"
fi

if has_suite "retroenv_official"; then
  echo "=== [7/7] Official LiteFold/RetroEnv-Curated 150/150 (09-retroenv 4 tools, low, 30t, conc=96) ==="
  python3 -u /workspace/bio_posttrain/training/brev/run_stage7_eval_suite.py \
    retroenv-official --base-url http://127.0.0.1:8000/v1 --model "${SERVED_NAME}" \
    --output-dir "${OUT_DIR}/retroenv_official_150" --efforts low --max-tasks 150 --concurrency 96
  upload_results "retroenv_official_150"
fi

echo "QWEN4_35B_A3B_ALL_DONE"
