#!/usr/bin/env bash
set -euo pipefail

# One-command Stage 7 (`V8`) Online Env-GRPO runner for NVIDIA Brev `excesssupply_H200x8` (`8x H200`, `$41.76/h`).
# Designed for clean 3-account handoff ($200 Acc1 -> $100 Acc2 -> $100 Acc3) via HF branches:
#   - Account 1: INIT_REV=stage6-step40  STEP_OFFSET=0   MAX_STEPS=45  (pushes stage7-step10..40)
#   - Account 2: INIT_REV=stage7-step40  STEP_OFFSET=40  MAX_STEPS=22  (pushes stage7-step50..60)
#   - Account 3: INIT_REV=stage7-step60  STEP_OFFSET=60  MAX_STEPS=22  (pushes stage7-step70..80)
#
# Runs ON THE BREV HOST VM (which has Docker + NVIDIA Container Toolkit + 8x H200 + fast NVMe).
# Pulls `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, mounts workspace + /data, runs 2x TP=2 vLLM servers
# on GPUs 4-7 + Halo EP=4 trainer on GPUs 0-3, and auto-pushes every `checkpoint-*` to our consolidated
# manual-gated HF repo `hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3` under branch `stage7-step{N}`.

: "${HF_TOKEN:?HF_TOKEN must be exported before running run_stage7_brev.sh}"

HALO_IMAGE="${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}"
REPO_DIR="${REPO_DIR:-/opt/halo-private}"
DATA_DIR="${DATA_DIR:-/mnt/stage7_data}"
HF_MODEL_REPO="${HF_MODEL_REPO:-hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3}"
HF_DATA_REPO="${HF_DATA_REPO:-hackhalogemmabio/halo-ft-gemma-bio-datasets}"
HF_DELTA_REPO="${HF_DELTA_REPO:-${HF_MODEL_REPO}}"
HF_DELTA_REPO_TYPE="${HF_DELTA_REPO_TYPE:-model}"
HF_DELTA_REVISION="${HF_DELTA_REVISION:-stage7-deltas}"
INIT_REV="${INIT_REV:-stage6-step40}"
INIT_DELTAS="${INIT_DELTAS:-}"
STEP_OFFSET="${STEP_OFFSET:-0}"
MAX_STEPS="${MAX_STEPS:-100}"
SAVE_STEPS="${SAVE_STEPS:-5}"
EVAL_STEPS="${EVAL_STEPS:-20}"
EVAL_ON_START="${EVAL_ON_START:-false}"
LEARNING_RATE="${LEARNING_RATE:-7.0e-07}"
SEED="${SEED:-701}"
TOPOLOGY="${TOPOLOGY:-6train_2vllm}"
DOCKER_GPU_ARG="${DOCKER_GPU_ARG:-all}"
RECIPE_YAML="${RECIPE_YAML:-/workspace/bio_posttrain/recipes/stage7_env_grpo_gemma4_26b_v8_6train_2vllm.yaml}"
EXTRA_HALO_ARGS="${EXTRA_HALO_ARGS:-}"

mkdir -p "${DATA_DIR}/checkpoints" "${DATA_DIR}/hf_jobs_cache" "${DATA_DIR}/stage7_curriculum_v8" "${DATA_DIR}/retro_curated"

echo "=== [Brev 1/4] Pulling Halo 1.3.0 Docker image (${HALO_IMAGE}) ==="
docker pull "${HALO_IMAGE}"

echo "=== [Brev 2/4] Downloading base model (${HF_MODEL_REPO}@${INIT_REV}), deltas (${INIT_DELTAS:-none}), prebuilt vLLM venv & caches ==="
cat > "${DATA_DIR}/_dl_stage7_assets.py" <<PY
import os, sys, time
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download

tok = os.environ["HF_TOKEN"]
t0 = time.time()

model_local = "/data/checkpoints/${INIT_REV}"
if not (Path(model_local) / "config.json").exists():
    print("Downloading ${HF_MODEL_REPO}@${INIT_REV} -> " + model_local + "...", flush=True)
    snapshot_download(repo_id="${HF_MODEL_REPO}", revision="${INIT_REV}", local_dir=model_local, token=tok, max_workers=8)
else:
    print("Model already cached at " + model_local, flush=True)

delta_names = [x.strip() for x in "${INIT_DELTAS}".split(",") if x.strip()]
patterns = [
    "hf_jobs_cache/vllm_0320_halo_venv.tar.gz",
    "stage7_curriculum_v8/*",
    "hf_jobs_cache/retrogen_v1/*",
]
print("Downloading vllm_0320_halo_venv.tar.gz + stage7_curriculum_v8 + retrogen_v1...", flush=True)
snapshot_download(
    repo_id="${HF_DATA_REPO}",
    repo_type="dataset",
    allow_patterns=patterns,
    local_dir="/data",
    token=tok,
    max_workers=12,
)

for dn in delta_names:
    d_local = Path("/data/stage7_deltas") / dn
    if (d_local / "delta_manifest.json").exists():
        print(f"Delta {dn} already cached at {d_local}", flush=True)
        continue
    # Try consolidated manual-gated model repo branch first, fallback to dataset repo if migrating
    try:
        snapshot_download(
            repo_id="${HF_DELTA_REPO}",
            repo_type="${HF_DELTA_REPO_TYPE}",
            revision="${HF_DELTA_REVISION}",
            allow_patterns=[f"stage7_deltas/{dn}/*"],
            local_dir="/data",
            token=tok,
            max_workers=12,
        )
    except Exception:
        pass
    if not (d_local / "delta_manifest.json").exists():
        snapshot_download(
            repo_id="${HF_DATA_REPO}",
            repo_type="dataset",
            allow_patterns=[f"stage7_deltas/{dn}/*"],
            local_dir="/data",
            token=tok,
            max_workers=12,
        )

if delta_names:
    sys.path.insert(0, "/workspace")
    from bio_posttrain.training.brev.delta_checkpoint import unpack_checkpoint
    cur_base = Path(model_local)
    for dn in delta_names:
        out_p = Path("/data/checkpoints") / dn
        if not (out_p / "config.json").exists():
            print(f"Reconstructing bit-exact {dn} from {cur_base.name} + stage7_deltas/{dn}...", flush=True)
            unpack_checkpoint(cur_base, Path("/data/stage7_deltas") / dn, out_p, workers=12)
        else:
            print(f"Reconstructed {dn} already cached at {out_p}", flush=True)
        cur_base = out_p

print("Pre-caching LiteFold/RetroEnv-Curated train + library assets...", flush=True)
for fn in [
    "tasks-public/train.jsonl",
    "stocks/paroutes-archive-leaves.smi",
    "library/templates-visible.json",
    "library/reactions.jsonl.gz",
]:
    hf_hub_download(repo_id="LiteFold/RetroEnv-Curated", repo_type="dataset", filename=fn, local_dir="/data/retro_curated", token=tok)

print(f"All Brev assets ready in {time.time() - t0:.1f}s!", flush=True)
PY
docker run --rm \
  -e HF_TOKEN="${HF_TOKEN}" \
  -e HF_HUB_ENABLE_HF_TRANSFER=1 \
  -v "${REPO_DIR}/bio_posttrain:/workspace/bio_posttrain" \
  -v "${DATA_DIR}:/data" \
  "${HALO_IMAGE}" \
  python3 -u /data/_dl_stage7_assets.py

echo "=== [Brev 3/4] Writing container training & auto-push launcher ==="
cat > "${DATA_DIR}/_in_container_stage7.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="/workspace:${PYTHONPATH:-}"
export RETRO_CURATED_CACHE_DIR="/data/retro_curated"
export VLLM_CACHE_ROOT="/data/vllm_cache"
export TORCHINDUCTOR_CACHE_DIR="/data/inductor_cache"
mkdir -p "${VLLM_CACHE_ROOT}" "${TORCHINDUCTOR_CACHE_DIR}"

# Extract prebuilt vLLM 0.32.0 + Halo NCCL weight-sync patches (/opt/vllm-venv, /opt/vllm_patches, /opt/nccl_compat)
TARBALL="/data/hf_jobs_cache/vllm_0320_halo_venv.tar.gz"
if [ ! -x /opt/vllm-venv/bin/vllm ]; then
  echo "Extracting ${TARBALL} to / ..."
  tar -xzf "${TARBALL}" -C /
fi

# Install R (with survival + ape) + Python bio/chem packages if missing inside Halo image
if ! command -v Rscript >/dev/null 2>&1 || ! Rscript -e "library(survival); library(ape)" >/dev/null 2>&1; then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -yq --no-install-recommends r-base-core r-cran-survival r-cran-ape >/dev/null
fi
python3 -c "import rdkit, Bio, statsmodels, lifelines, pandas, sklearn" 2>/dev/null || \
  uv pip install --system --break-system-packages --quiet biopython rdkit statsmodels scipy scikit-learn pandas lifelines

# Fail-fast 2s pre-flight check BEFORE spending 5 min booting vLLM!
python3 -c "import halo, bio_posttrain.training.halo_bio_env as e; print('Pre-flight imports OK:', halo.__file__, e.__file__)"

ACTIVE_MODEL_NAME="${INIT_REV}"
if [ -n "${INIT_DELTAS:-}" ]; then
  ACTIVE_MODEL_NAME="$(echo "${INIT_DELTAS}" | awk -F',' '{print $NF}' | tr -d ' ')"
fi
MODEL_DIR="/data/checkpoints/${ACTIVE_MODEL_NAME}"
OUT_DIR="/data/checkpoints/stage7-env-grpo-v8-off${STEP_OFFSET}"
mkdir -p "${OUT_DIR}" /tmp/vllm_logs
rm -f /tmp/trainer_done

# Auto-detect NCCL library INSIDE /opt/vllm-venv for vLLM weight-transfer parity
VLLM_NCCL_SO="$(python3 -c 'from pathlib import Path; c=list(Path("/opt/vllm-venv").rglob("libnccl.so.2")); assert c, "libnccl.so.2 missing in /opt/vllm-venv"; print(c[0])')"
echo "Using VLLM_NCCL_SO=${VLLM_NCCL_SO}"

# Ensure tokenizer files exist in MODEL_DIR (fallback to stage3 step-55 if save_only_model omitted any)
if [ ! -f "${MODEL_DIR}/tokenizer.json" ]; then
  python3 -c 'from transformers import AutoTokenizer; tok=AutoTokenizer.from_pretrained("hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3", revision="step-55"); tok.save_pretrained("'"${MODEL_DIR}"'")'
fi

cleanup() {
  kill "${WATCHER_PID:-}" "${VLLM0_PID:-}" "${VLLM1_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT

launch_vllm() {
  local gpus="$1" port="$2" logf="$3"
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

if [ "${TOPOLOGY}" = "6train_2vllm" ]; then
  echo "Launching 1x TP=2 vLLM rollout server on GPUs 6-7 (6train_2vllm mode -> 6 trainer GPUs 0-5)..."
  launch_vllm "6,7" 8000 /tmp/vllm_logs/server0.log
  VLLM0_PID=$!
  VLLM1_PID=""
  for i in $(seq 1 180); do
    if ! kill -0 "${VLLM0_PID}" 2>/dev/null; then tail -n 80 /tmp/vllm_logs/server0.log; exit 1; fi
    c0=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/health || echo 000)
    if [ "${c0}" = "200" ]; then
      echo "vLLM rollout server 0 READY after $((i * 5))s!"
      break
    fi
    sleep 5
  done
  TRAIN_CUDA_DEVICES="0,1,2,3,4,5"
  TRAIN_NPROC=6
elif [ "${TOPOLOGY}" = "5train_2vllm" ]; then
  echo "Launching 1x TP=2 vLLM rollout server on container GPUs 5-6 (5train_2vllm mode -> 5 trainer GPUs 0-4)..."
  launch_vllm "5,6" 8000 /tmp/vllm_logs/server0.log
  VLLM0_PID=$!
  VLLM1_PID=""
  for i in $(seq 1 180); do
    if ! kill -0 "${VLLM0_PID}" 2>/dev/null; then tail -n 80 /tmp/vllm_logs/server0.log; exit 1; fi
    c0=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/health || echo 000)
    if [ "${c0}" = "200" ]; then
      echo "vLLM rollout server 0 READY after $((i * 5))s!"
      break
    fi
    sleep 5
  done
  TRAIN_CUDA_DEVICES="0,1,2,3,4"
  TRAIN_NPROC=5
else
  echo "Launching 2x TP=2 vLLM rollout servers on GPUs 4-7..."
  launch_vllm "4,5" 8000 /tmp/vllm_logs/server0.log
  VLLM0_PID=$!
  launch_vllm "6,7" 8001 /tmp/vllm_logs/server1.log
  VLLM1_PID=$!
  for i in $(seq 1 180); do
    if ! kill -0 "${VLLM0_PID}" 2>/dev/null; then tail -n 80 /tmp/vllm_logs/server0.log; exit 1; fi
    if ! kill -0 "${VLLM1_PID}" 2>/dev/null; then tail -n 80 /tmp/vllm_logs/server1.log; exit 1; fi
    c0=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/health || echo 000)
    c1=$(curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8001/health || echo 000)
    if [ "${c0}" = "200" ] && [ "${c1}" = "200" ]; then
      echo "Both vLLM rollout servers READY after $((i * 5))s!"
      break
    fi
    sleep 5
  done
  TRAIN_CUDA_DEVICES="0,1,2,3"
  TRAIN_NPROC=4
fi

# Background bit-exact delta checkpoint auto-pusher (12-stream parallel LFS -> ~2-6 min per checkpoint!)
python3 -u - <<PY &
import os, shutil, sys, time
from pathlib import Path

sys.path.insert(0, "/workspace")
from bio_posttrain.training.brev.delta_checkpoint import pack_checkpoint

out_dir = Path("${OUT_DIR}")
model_dir = Path("${MODEL_DIR}")
base_rev = "${ACTIVE_MODEL_NAME}"
delta_repo = "${HF_DELTA_REPO}"
delta_repo_type = "${HF_DELTA_REPO_TYPE}"
delta_revision = "${HF_DELTA_REVISION}"
step_offset = int("${STEP_OFFSET}")
uploaded = set()

def push_ckpt(c: Path) -> None:
    local_step = int(c.name.split("-")[-1])
    gstep = local_step + step_offset
    name = f"stage7-step{gstep}"
    delta_out = Path(f"/data/delta_{name}")
    print(f"[WATCHER {time.strftime('%H:%M:%S')}] Packing & uploading bit-exact delta {c.name} (vs {base_rev}) -> {delta_repo}@{delta_revision}/stage7_deltas/{name}...", flush=True)
    pack_checkpoint(
        base_dir=model_dir,
        ckpt_dir=c,
        out_dir=delta_out,
        base_rev=base_rev,
        level=3,
        workers=12,
        hf_repo=delta_repo,
        hf_subdir=f"stage7_deltas/{name}",
        hf_repo_type=delta_repo_type,
        hf_revision=delta_revision,
    )
    uploaded.add(c.name)
    print(f"[WATCHER {time.strftime('%H:%M:%S')}] DELTA UPLOADED {name} OK!", flush=True)
    shutil.rmtree(delta_out, ignore_errors=True)

while True:
    done_flag = Path("/tmp/trainer_done").exists()
    if out_dir.exists():
        for c in sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1])):
            if c.name in uploaded:
                continue
            ts = c / "trainer_state.json"
            idx = c / "model.safetensors.index.json"
            if not (ts.exists() and idx.exists()):
                continue
            if not done_flag and (time.time() - ts.stat().st_mtime) < 10.0:
                continue
            try:
                push_ckpt(c)
            except Exception as exc:
                print(f"[WATCHER ERR] {c.name}: {exc}", flush=True)
    if done_flag:
        print(f"[WATCHER {time.strftime('%H:%M:%S')}] Trainer finished & all delta checkpoints flushed ({len(uploaded)} uploaded). Exiting.", flush=True)
        break
    time.sleep(15)
PY
WATCHER_PID=$!

echo "Launching Halo 1.3.0 Online Env-GRPO on GPUs ${TRAIN_CUDA_DEVICES} (nproc=${TRAIN_NPROC}, recipe=${RECIPE_YAML}, max_steps=${MAX_STEPS}, save_steps=${SAVE_STEPS}, eval_steps=${EVAL_STEPS}, eval_on_start=${EVAL_ON_START}, lr=${LEARNING_RATE}, seed=${SEED})..."
cd /workspace
set +e
CUDA_VISIBLE_DEVICES="${TRAIN_CUDA_DEVICES}" \
DIST_NCCL_TIMEOUT_MINUTES=60 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
HALO_WEIGHT_SYNC_CHUNK_MB=256 \
torchrun --nproc_per_node="${TRAIN_NPROC}" \
  /workspace/bio_posttrain/training/run_env_grpo_bio.py \
  "${RECIPE_YAML}" \
  --model_name_or_path="${MODEL_DIR}" \
  --output_dir="${OUT_DIR}" \
  --max_steps="${MAX_STEPS}" \
  --save_steps="${SAVE_STEPS}" \
  --eval_steps="${EVAL_STEPS}" \
  --eval_on_start="${EVAL_ON_START}" \
  --save_total_limit=5 \
  --learning_rate="${LEARNING_RATE}" \
  --seed="${SEED}" \
  ${EXTRA_HALO_ARGS}
RC=$?
set -e
echo "Trainer exited with code=${RC}; signaling watcher and waiting for final HF checkpoint upload..."
touch /tmp/trainer_done
wait "${WATCHER_PID}" || true
exit "${RC}"
EOF
chmod +x "${DATA_DIR}/_in_container_stage7.sh"

echo "=== [Brev 4/4] Running Stage 7 container on GPUs (${DOCKER_GPU_ARG}, ${TOPOLOGY}) ==="
docker run --rm --gpus "${DOCKER_GPU_ARG}" --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -e HF_TOKEN="${HF_TOKEN}" \
  -e HF_MODEL_REPO="${HF_MODEL_REPO}" \
  -e HF_DATA_REPO="${HF_DATA_REPO}" \
  -e HF_DELTA_REPO="${HF_DELTA_REPO}" \
  -e HF_DELTA_REPO_TYPE="${HF_DELTA_REPO_TYPE}" \
  -e HF_DELTA_REVISION="${HF_DELTA_REVISION}" \
  -e INIT_REV="${INIT_REV}" \
  -e INIT_DELTAS="${INIT_DELTAS}" \
  -e STEP_OFFSET="${STEP_OFFSET}" \
  -e MAX_STEPS="${MAX_STEPS}" \
  -e SAVE_STEPS="${SAVE_STEPS}" \
  -e EVAL_STEPS="${EVAL_STEPS}" \
  -e EVAL_ON_START="${EVAL_ON_START}" \
  -e LEARNING_RATE="${LEARNING_RATE}" \
  -e SEED="${SEED}" \
  -e TOPOLOGY="${TOPOLOGY}" \
  -e RECIPE_YAML="${RECIPE_YAML}" \
  -e EXTRA_HALO_ARGS="${EXTRA_HALO_ARGS}" \
  -v "${REPO_DIR}/bio_posttrain:/workspace/bio_posttrain" \
  -v "${REPO_DIR}/jinja-templates:/workspace/jinja-templates" \
  -v "${DATA_DIR}:/data" \
  "${HALO_IMAGE}" \
  bash /data/_in_container_stage7.sh
