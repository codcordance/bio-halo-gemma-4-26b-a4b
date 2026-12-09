"""
Optimized Modal H200 vLLM OpenAI-compatible server for `google/gemma-4-26B-A4B-it`
using Halo 1.3.0's EXACT `vllm/vllm-openai:v0.32.0` image, `--tool-call-parser gemma4`,
`--reasoning-parser gemma4`, and `gemma4-reasoning-effort.jinja` chat template!

Benchmarked on 1x H200 (see `bio_posttrain/reports/vllm_h200_benchmark.json`):
  - bf16 mode (default): peak 5,684 out tok/s (14,017 total tok/s) at conc=192 -> $0.090/1M tok (100% Halo bf16 parity!)
  - fp8  mode (VLLM_SERVING_MODE=fp8): --quantization fp8 --kv-cache-dtype fp8 -> 2.56x KV cache (1.64M tokens, 50.2x 32k reqs),
    3x faster at conc=32 (2,101 vs 697 out tok/s), faster up to conc=128 (4,491 vs 4,194 out tok/s).

CRITICAL COST RULES:
  1. Exhaust OpenRouter credits FIRST for calibration before spinning up Modal H200s!
  2. Saturate 1 container at 128-192 concurrent requests (16-24 tasks x 8 rollouts) — NEVER run low-concurrency stragglers!
  3. ALWAYS stop immediately after your batch: `modal app stop -y gemma4-vllm-server`

Deploy (bf16 default): modal deploy bio_posttrain/calibration/serve_gemma4_vllm_modal.py
Deploy (fp8 mode):     VLLM_SERVING_MODE=fp8 modal deploy bio_posttrain/calibration/serve_gemma4_vllm_modal.py
Stop immediately:      modal app stop -y gemma4-vllm-server

Export MODAL_VLLM_API_KEY before deployment. Modal injects it as a secret, and
vLLM reads it from its environment. Verify the deployed app ID is stopped too.
"""

import os
import subprocess
from pathlib import Path

import modal

app = modal.App("gemma4-vllm-server")
hf_vol = modal.Volume.from_name("gemma4-hf-weights-cache", create_if_missing=True)
train_vol = modal.Volume.from_name("halo-bio-train", create_if_missing=True)

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root")
SERVING_MODE = os.environ.get("VLLM_SERVING_MODE", "bf16").strip().lower()
MODEL_PATH = os.environ.get("VLLM_MODEL_PATH", "google/gemma-4-26B-A4B-it").strip()
MODEL_REVISION = os.environ.get("VLLM_MODEL_REVISION", "").strip()
SERVED_NAME = os.environ.get("VLLM_SERVED_NAME", "google/gemma-4-26b-a4b-it").strip()
MAX_CONTAINERS = int(os.environ.get("VLLM_MAX_CONTAINERS", "1"))

_SECRET_KEYS = ["MODAL_VLLM_API_KEY"]
if os.environ.get("HF_TOKEN"):
    _SECRET_KEYS.append("HF_TOKEN")

vllm_image = (
    modal.Image.from_registry("vllm/vllm-openai:v0.32.0", add_python="3.12")
    .entrypoint([])
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_SERVING_MODE": SERVING_MODE,
        "VLLM_MODEL_PATH": MODEL_PATH,
        "VLLM_MODEL_REVISION": MODEL_REVISION,
        "VLLM_SERVED_NAME": SERVED_NAME,
    })
    .add_local_file(
        str(_REPO_ROOT / "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"),
        remote_path="/root/gemma4-reasoning-effort.jinja",
    )
)


@app.function(
    image=vllm_image,
    gpu="H200",
    cpu=8.0,
    memory=49152,
    volumes={"/root/.cache/huggingface": hf_vol, "/data": train_vol},
    scaledown_window=120,
    timeout=1800,
    max_containers=MAX_CONTAINERS,
    secrets=[modal.Secret.from_local_environ(_SECRET_KEYS)],
)
@modal.concurrent(max_inputs=256)
@modal.web_server(port=8000, startup_timeout=600)
def serve():
    mode = os.environ.get("VLLM_SERVING_MODE", "bf16").strip().lower()
    model_path = os.environ.get("VLLM_MODEL_PATH", "google/gemma-4-26B-A4B-it").strip()
    model_revision = os.environ.get("VLLM_MODEL_REVISION", "").strip()
    served_name = os.environ.get("VLLM_SERVED_NAME", "google/gemma-4-26b-a4b-it").strip()
    api_key = os.environ["MODAL_VLLM_API_KEY"]
    if not api_key:
        raise ValueError("MODAL_VLLM_API_KEY must be nonempty")
    os.environ["VLLM_API_KEY"] = api_key
    cmd = [
        "vllm",
        "serve",
        model_path,
        "--served-model-name",
        served_name,
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "32768",
        "--max-num-seqs",
        "256",
        "--gpu-memory-utilization",
        "0.92",
        "--moe-backend",
        "triton",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gemma4",
        "--reasoning-parser",
        "gemma4",
        "--chat-template",
        "/root/gemma4-reasoning-effort.jinja",
    ]
    if model_revision:
        cmd.extend(["--revision", model_revision])
    if mode == "fp8":
        cmd.extend(["--quantization", "fp8", "--kv-cache-dtype", "fp8"])
    elif mode == "bf16_fp8_kv":
        cmd.extend(["--kv-cache-dtype", "fp8"])
    subprocess.Popen(cmd)
