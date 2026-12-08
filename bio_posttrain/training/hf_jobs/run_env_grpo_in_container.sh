#!/usr/bin/env bash
set -euo pipefail

# Runs INSIDE an HF Jobs `h200x8` container (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`).
# Layout:
#   GPUs 4-5 : vLLM 0.32.0 rollout server 0 (TP=2, port 8000, group_port 51216)
#   GPUs 6-7 : vLLM 0.32.0 rollout server 1 (TP=2, port 8001, group_port 51217)
#   GPUs 0-3 : Halo 1.3.0 Full-Param EP=4 Environmental GRPO trainer (DP=4, ZeRO-2)
#   184 vCPU : Native BioChemEnvironment Ray workers (BioLab + MolBio + RetroGen)

export HF_HUB_ENABLE_HF_TRANSFER=1
export WANDB_PROJECT="${WANDB_PROJECT:-halo}"
export WANDB_ENTITY="${WANDB_ENTITY:-remy-siahaan}"
export TOKENIZERS_PARALLELISM=false

CODE_SRC="${CODE_SRC:-/data/hf_jobs_code/bio_posttrain}"
VLLM_TARBALL="${VLLM_TARBALL:-/data/hf_jobs_cache/vllm_0320_halo_venv.tar.gz}"
MODEL_REPO="${MODEL_REPO:-hackhalogemmabio/gemma-4-26b-a4b-bio-halo}"
MODEL_REV="${MODEL_REV:-main}"
MODEL_DIR="${MODEL_DIR:-/tmp/stage1_local}"
RECIPE="${RECIPE:-/workspace/bio_posttrain/recipes/stage3_env_grpo_gemma4_26b_biochem_ep4.yaml}"
OUT_DIR="${OUT_DIR:-/tmp/checkpoints/stage3-env-grpo-biochem-ep4}"
HF_OUT_REPO="${HF_OUT_REPO:-hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3}"
HF_OUT_BRANCH="${HF_OUT_BRANCH:-main}"
EXTRA_ARGS=("$@")

echo "=== [1/7] Syncing bio_posttrain code into /workspace/bio_posttrain ==="
rm -rf /workspace/bio_posttrain
cp -r "${CODE_SRC}" /workspace/bio_posttrain
export PYTHONPATH="/workspace:${PYTHONPATH:-}"

echo "=== [2/7] Extracting prebuilt /opt/vllm-venv (vLLM 0.32.0 + Halo patches) ==="
if [ ! -x /opt/vllm-venv/bin/vllm ]; then
  tar -xzf "${VLLM_TARBALL}" -C /
fi
VLLM_NCCL_SO=$(find /opt/vllm-venv -name "libnccl.so.2" | head -n 1)
echo "vLLM bin: /opt/vllm-venv/bin/vllm | NCCL: ${VLLM_NCCL_SO}"

echo "=== [3/7] Installing biopython, rdkit & statsmodels + downloading ${MODEL_REPO}@${MODEL_REV} to local NVMe ${MODEL_DIR} ==="
uv pip install --system --quiet biopython rdkit statsmodels
python3 - <<PY
import os, time
from huggingface_hub import snapshot_download
t0 = time.time()
dl_token = os.environ.get("MODEL_HF_TOKEN") or os.environ["HF_TOKEN"]
snapshot_download(
    repo_id="${MODEL_REPO}",
    revision="${MODEL_REV}",
    local_dir="${MODEL_DIR}",
    token=dl_token,
    max_workers=16,
)
print(f"Downloaded ${MODEL_REPO}@${MODEL_REV} to ${MODEL_DIR} in {time.time() - t0:.1f}s", flush=True)
PY

echo "=== [4/7] Bootstrapping RetroGen zero-contamination cache & Online Env-GRPO dataset ==="
python3 -c "
import sys; sys.path.insert(0, '/workspace')
from bio_posttrain.training.halo_bio_env import ensure_retrogen_cache
p = ensure_retrogen_cache('/data/hf_jobs_cache/retrogen_v1')
print('RetroGen cache ready:', p)
"
python3 /workspace/bio_posttrain/training/build_env_grpo_dataset.py \
  --pool /data/curated_v3/BALANCED_RL_POOL_TEAM_V3.jsonl \
  --output-dir /tmp/bio_env_grpo_ds \
  --domains biolab,molbio,retrogen \
  --eval-per-domain 12 \
  --extra-biolab-hard 0

echo "=== [5/7] Launching 2x vLLM 0.32.0 TP=2 rollout servers on GPUs 4-5 & 6-7 ==="
mkdir -p /tmp/vllm_logs
cleanup() {
  echo "Cleaning up background vLLM servers and checkpoint watcher..."
  kill "${WATCHER_PID:-}" "${VLLM0_PID:-}" "${VLLM1_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT

launch_vllm() {
  local gpus="$1"
  local port="$2"
  local logf="$3"
  CUDA_VISIBLE_DEVICES="${gpus}" \
  VLLM_USE_V2_MODEL_RUNNER=1 \
  VLLM_SERVER_DEV_MODE=1 \
  VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
  VLLM_NCCL_SO_PATH="${VLLM_NCCL_SO}" \
  VLLM_WORKER_MULTIPROC_METHOD=spawn \
  PYTHONPATH="/opt/vllm_patches:/opt/nccl_compat" \
  /opt/vllm-venv/bin/vllm serve "${MODEL_DIR}" \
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
    --chat-template /workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja \
    --weight-transfer-config '{"backend":"nccl"}' \
    > "${logf}" 2>&1 &
}

launch_vllm "4,5" 8000 /tmp/vllm_logs/server0.log
VLLM0_PID=$!
launch_vllm "6,7" 8001 /tmp/vllm_logs/server1.log
VLLM1_PID=$!

echo "Waiting for both vLLM servers (ports 8000 & 8001) to become healthy..."
for i in $(seq 1 180); do
  if ! kill -0 "${VLLM0_PID}" 2>/dev/null; then
    echo "ERROR: vLLM server 0 exited prematurely! Tail:"
    tail -n 60 /tmp/vllm_logs/server0.log
    exit 1
  fi
  if ! kill -0 "${VLLM1_PID}" 2>/dev/null; then
    echo "ERROR: vLLM server 1 exited prematurely! Tail:"
    tail -n 60 /tmp/vllm_logs/server1.log
    exit 1
  fi
  c0=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/health || echo 000)
  c1=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8001/health || echo 000)
  if [ "${c0}" = "200" ] && [ "${c1}" = "200" ]; then
    echo "Both vLLM rollout servers READY after $((i * 5))s!"
    break
  fi
  if [ "${i}" = "180" ]; then
    echo "ERROR: vLLM servers failed to become healthy within 900s!"
    tail -n 40 /tmp/vllm_logs/server0.log
    tail -n 40 /tmp/vllm_logs/server1.log
    exit 1
  fi
  sleep 5
done

echo "=== [6/7] Launching Halo 1.3.0 Online Environmental GRPO (EP=4, GPUs 0-3) ==="
mkdir -p "${OUT_DIR}"
WATCHER_PID=""
SUPER_SQUASH_AFTER_UPLOAD="${SUPER_SQUASH_AFTER_UPLOAD:-0}"
TAG_STEP_OFFSET="${TAG_STEP_OFFSET:-0}"
if [ "${SKIP_UPLOAD:-0}" != "1" ]; then
  python3 -u - <<PY &
import os, shutil, time
from pathlib import Path
from huggingface_hub import HfApi

out_dir = Path("${OUT_DIR}")
repo_id = "${HF_OUT_REPO}"
branch = "${HF_OUT_BRANCH}"
model_dir = Path("${MODEL_DIR}")
super_squash = "${SUPER_SQUASH_AFTER_UPLOAD}" == "1"
tag_offset = int("${TAG_STEP_OFFSET}")
log_file = Path("/tmp/ckpt_watcher.log")
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
if branch != "main":
    try:
        api.create_branch(repo_id=repo_id, repo_type="model", branch=branch, exist_ok=True)
    except Exception:
        pass
uploaded = set()
skip_prefixes = ("optimizer", "scheduler", "rng_state", "scaler", "README")

def wlog(msg: str) -> None:
    line = f"[WATCHER {time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")

while True:
    time.sleep(20)
    if not out_dir.exists():
        continue
    ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    for c in ckpts:
        if c.name in uploaded:
            continue
        if not (c / "trainer_state.json").exists():
            continue
        # Wait 10s to make sure all safetensors shards finished flushing
        time.sleep(10)
        local_step = int(c.name.split("-")[-1])
        global_step = local_step + tag_offset
        tag_name = f"step-{global_step}"
        stage_dir = Path(f"/tmp/hf_stage_{c.name}")
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True)
        for item in c.iterdir():
            if item.is_dir() or any(item.name.startswith(p) for p in skip_prefixes) or item.name.endswith(".pt"):
                continue
            os.symlink(item.resolve(), stage_dir / item.name)
        for fname in ("tokenizer.json", "tokenizer_config.json", "processor_config.json", "generation_config.json", "chat_template.jinja"):
            if not (stage_dir / fname).exists() and (model_dir / fname).exists():
                os.symlink((model_dir / fname).resolve(), stage_dir / fname)
        try:
            wlog(f"Uploading {c.name} (-> tag {tag_name}) to {repo_id}@{branch}...")
            cinfo = api.upload_folder(
                folder_path=str(stage_dir),
                repo_id=repo_id,
                repo_type="model",
                revision=branch,
                commit_message=f"Auto-upload Online Env-GRPO EP=4 {tag_name} (local {c.name})",
            )
            uploaded.add(c.name)
            commit_oid = getattr(cinfo, "oid", None) or branch
            try:
                api.create_tag(
                    repo_id=repo_id,
                    repo_type="model",
                    tag=tag_name,
                    revision=commit_oid,
                    tag_message=f"Online Env-GRPO EP=4 {tag_name} (local {c.name})",
                    exist_ok=True,
                )
                wlog(f"Uploaded & tagged {tag_name} ({str(commit_oid)[:10]}) OK!")
            except Exception as tag_exc:
                wlog(f"Uploaded {c.name} OK, tag {tag_name} warning: {tag_exc}")
            if super_squash:
                try:
                    api.super_squash_history(
                        repo_id=repo_id,
                        repo_type="model",
                        branch=branch,
                        commit_message=f"Online Env-GRPO EP=4 {tag_name} (squashed for 100GB free-tier quota)",
                    )
                    wlog(f"Squashed history at {tag_name} OK (keeps repo at ~48 GB).")
                except Exception as sq_exc:
                    wlog(f"Warning: super_squash_history skipped for {c.name}: {sq_exc}")
        except Exception as exc:
            wlog(f"ERROR: Upload failed for {c.name}: {exc}")
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)
PY
  WATCHER_PID=$!
fi
cd /workspace
set +e
CUDA_VISIBLE_DEVICES=0,1,2,3 \
DIST_NCCL_TIMEOUT_MINUTES=60 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
HALO_WEIGHT_SYNC_CHUNK_MB=256 \
torchrun --nproc_per_node=4 \
  /workspace/bio_posttrain/training/run_env_grpo_bio.py \
  "${RECIPE}" \
  --model_name_or_path="${MODEL_DIR}" \
  --output_dir="${OUT_DIR}" \
  "${EXTRA_ARGS[@]}"
TRAIN_RC=$?
set -e
echo "Trainer exited with code: ${TRAIN_RC}"

if [ "${SKIP_UPLOAD:-0}" = "1" ]; then
  echo "SKIP_UPLOAD=1 set; skipping checkpoint upload."
  exit "${TRAIN_RC}"
fi

echo "=== [7/7] Exporting & uploading latest checkpoint to private HF repo ${HF_OUT_REPO}@${HF_OUT_BRANCH} ==="
python3 - <<PY
import glob, json, os, shutil
from pathlib import Path
from huggingface_hub import HfApi

out_dir = Path("${OUT_DIR}")
ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1])) if out_dir.exists() else []
if not ckpts:
    print("No checkpoints found to upload.")
    raise SystemExit(0)

latest = ckpts[-1]
print(f"Latest checkpoint: {latest}")
# Upload clean model weights + tokenizer + trainer_state (skip huge optimizer/rng shards to save HF quota!)
skip_prefixes = ("optimizer", "scheduler", "rng_state", "scaler", "README")
api = HfApi(token=os.environ["HF_TOKEN"])
repo_id = "${HF_OUT_REPO}"
branch = "${HF_OUT_BRANCH}"
api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
if branch != "main":
    try:
        api.create_branch(repo_id=repo_id, repo_type="model", branch=branch, exist_ok=True)
    except Exception:
        pass

stage_dir = Path("/tmp/hf_upload_clean")
if stage_dir.exists():
    shutil.rmtree(stage_dir)
stage_dir.mkdir(parents=True)

for item in latest.iterdir():
    if item.is_dir():
        continue
    if any(item.name.startswith(p) for p in skip_prefixes) or item.name.endswith(".pt"):
        continue
    os.symlink(item.resolve(), stage_dir / item.name)

# Ensure tokenizer/config files are present (fallback from MODEL_DIR if missing)
for fname in ("tokenizer.json", "tokenizer_config.json", "processor_config.json", "generation_config.json", "chat_template.jinja"):
    if not (stage_dir / fname).exists() and (Path("${MODEL_DIR}") / fname).exists():
        os.symlink((Path("${MODEL_DIR}") / fname).resolve(), stage_dir / fname)

local_step = int(latest.name.split("-")[-1])
global_step = local_step + int("${TAG_STEP_OFFSET:-0}")
tag_name = f"step-{global_step}"
print(f"Uploading clean checkpoint files ({tag_name}):", sorted(p.name for p in stage_dir.iterdir()))
cinfo = api.upload_folder(
    folder_path=str(stage_dir),
    repo_id=repo_id,
    repo_type="model",
    revision=branch,
    commit_message=f"Upload Online Env-GRPO EP=4 {tag_name} (local {latest.name})",
)
commit_oid = getattr(cinfo, "oid", None) or branch
try:
    api.create_tag(
        repo_id=repo_id,
        repo_type="model",
        tag=tag_name,
        revision=commit_oid,
        tag_message=f"Online Env-GRPO EP=4 {tag_name} (local {latest.name})",
        exist_ok=True,
    )
    print(f"HF_TAG_CREATED: {repo_id}@{tag_name} ({str(commit_oid)[:10]})")
except Exception as tag_exc:
    print(f"Warning: final tag {tag_name} skipped: {tag_exc}")
if "${SUPER_SQUASH_AFTER_UPLOAD:-0}" == "1":
    try:
        api.super_squash_history(
            repo_id=repo_id,
            repo_type="model",
            branch=branch,
            commit_message=f"Online Env-GRPO EP=4 {tag_name} (squashed for 100GB free-tier quota)",
        )
    except Exception as sq_exc:
        print(f"Warning: final super_squash_history skipped: {sq_exc}")
print(f"HF_UPLOAD_COMPLETE: {repo_id}@{branch} ({tag_name})")
PY

exit "${TRAIN_RC}"
