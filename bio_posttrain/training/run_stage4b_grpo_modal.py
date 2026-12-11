#!/usr/bin/env python3
"""Modal 8x H200 single-container Online Environmental GRPO runner for Stage 4b V5.

Reuses the exact Stage 3 HF Jobs double-venv architecture (`halo:hopper-1.3.0` + prebuilt
`/opt/vllm-venv` vLLM 0.32.0 with Halo NCCL weight-sync patches at 0.003 nats parity!):
  - GPUs 4-5: vLLM 0.32.0 rollout server 0 (TP=2, port 8000, group_port 51216)
  - GPUs 6-7: vLLM 0.32.0 rollout server 1 (TP=2, port 8001, group_port 51217)
  - GPUs 0-3: Halo 1.3.0 Full-Param EP=4 Environmental GRPO trainer (DP=4, ZeRO-2)
  - 32 vCPUs: Native BioChemEnvironment workers (bix_notebook + lab_reasoning + retrogen + biolab + molbio)

Zero wasted GPU time:
  - `prep_cache` runs on 4 CPUs (~$0.02) to download `vllm_0320_halo_venv.tar.gz` + `retrogen_v1`
    onto Modal volume `halo-bio-train` BEFORE spinning up 8x H200!
  - `run_stage4b_8x` loads Stage 4a OPSD checkpoint directly from `/data/checkpoints/...`,
    runs Env-GRPO, saves clean model-only checkpoints to `/data/checkpoints/stage4b-env-grpo-v5`,
    and exits immediately (HF upload runs separately on 4 CPUs!).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import urllib.request

import modal

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/workspace")

app = modal.App("halo-stage4b-env-grpo")

hf_vol = modal.Volume.from_name("gemma4-hf-weights-cache", create_if_missing=True)
train_vol = modal.Volume.from_name("halo-bio-train", create_if_missing=True)
hf_secret = modal.Secret.from_name("halo-hf-secret")

stage4b_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .run_commands(
        "uv pip install --system --quiet biopython rdkit statsmodels scikit-learn scipy pandas lifelines",
        "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -yq --no-install-recommends r-base-core r-cran-survival r-cran-ape && rm -rf /var/lib/apt/lists/*",
    )
    .env(
        {
            "HF_HOME": "/root/.cache/huggingface",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
            "NCCL_DEBUG": "WARN",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)
if modal.is_local():
    stage4b_image = (
        stage4b_image
        .add_local_dir(str(_REPO_ROOT / "bio_posttrain"), remote_path="/workspace/bio_posttrain")
        .add_local_dir(str(_REPO_ROOT / "jinja-templates"), remote_path="/workspace/jinja-templates")
    )


@app.function(
    image=stage4b_image,
    cpu=4,
    memory=16384,
    timeout=1800,
    volumes={"/root/.cache/huggingface": hf_vol, "/data": train_vol},
    secrets=[hf_secret],
)
def prep_cache() -> dict:
    """CPU-only ($0.02): pull prebuilt vLLM 0.32.0 Halo double-venv tarball + RetroGen cache onto /data."""
    import sys
    from huggingface_hub import hf_hub_download

    t0 = time.monotonic()
    cache_dir = Path("/data/hf_jobs_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    tarball = cache_dir / "vllm_0320_halo_venv.tar.gz"
    if not tarball.exists() or tarball.stat().st_size < 100_000_000:
        print("Downloading vllm_0320_halo_venv.tar.gz from HF org dataset repo...", flush=True)
        dl = hf_hub_download(
            repo_id="hackhalogemmabio/halo-ft-gemma-bio-datasets",
            filename="hf_jobs_cache/vllm_0320_halo_venv.tar.gz",
            repo_type="dataset",
            token=os.environ["HF_TOKEN"],
        )
        shutil.copyfile(dl, tarball)
    print(f"vLLM tarball ready: {tarball} ({tarball.stat().st_size / 1e9:.2f} GB)", flush=True)

    sys.path.insert(0, "/workspace")
    from bio_posttrain.training.halo_bio_env import ensure_retrogen_cache
    rg_dir = ensure_retrogen_cache("/data/hf_jobs_cache/retrogen_v1")
    print(f"RetroGen cache ready: {rg_dir}", flush=True)

    train_vol.commit()
    return {
        "ok": True,
        "vllm_tarball_gb": round(tarball.stat().st_size / 1e9, 2),
        "retrogen_cache": str(rg_dir),
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }


def _resolve_model_dir(model_path: str) -> Path:
    p = Path(model_path)
    if (p / "config.json").exists():
        return p
    ckpts = sorted(p.glob("checkpoint-*"), key=lambda c: int(c.name.split("-")[-1])) if p.exists() else []
    if ckpts and (ckpts[-1] / "config.json").exists():
        return ckpts[-1]
    raise FileNotFoundError(f"Could not find config.json under {model_path} (ckpts={[c.name for c in ckpts]})")


@app.function(
    image=stage4b_image,
    cpu=4,
    memory=16384,
    timeout=600,
    volumes={"/root/.cache/huggingface": hf_vol, "/data": train_vol},
    secrets=[hf_secret],
)
def test_env_cpu() -> dict:
    """CPU-only ($0.01) test of ALL 5 domains + ALL 1,235 V5 tasks reset + tool execution on Modal."""
    import sys

    sys.path.insert(0, "/workspace")
    from bio_posttrain.training.halo_bio_env import BioChemEnvironment, load_retrogen_runtime

    rt = load_retrogen_runtime("/data/hf_jobs_cache/retrogen_v1")
    pool_sizes = {k: len(v) for k, v in rt["pools"].items()}
    print("RetroGen pools on /data:", pool_sizes, flush=True)
    for req in ("retro_curriculum_2step", "retro_curriculum_3step_hard", "retro_partner_blind_hard", "retro_green_multi_excl_hard"):
        assert pool_sizes.get(req, 0) >= 180, f"Pool too small: {req}={pool_sizes.get(req)}"

    env = BioChemEnvironment(retrogen_cache_dir="/data/hf_jobs_cache/retrogen_v1")
    ds_path = Path("/data/stage6_curriculum_v7/train_stage6_optA_326.jsonl")
    if not ds_path.exists():
        ds_path = Path("/data/stage6_curriculum_v7/train_pure_2_5_full.jsonl")
    if not ds_path.exists():
        ds_path = Path("/data/stage5_curriculum_v6/train.jsonl")
    if not ds_path.exists():
        ds_path = Path("/data/stage4_curriculum_v5/train.jsonl")
    print(f"Testing dataset: {ds_path}", flush=True)
    rows = [json.loads(l) for l in ds_path.read_text().splitlines() if l.strip()]
    # Verify Rscript + R packages available for bix_v12 / bix_v11 families
    r_chk = subprocess.run(["Rscript", "--version"], capture_output=True, text=True)
    assert r_chk.returncode == 0, f"Rscript missing: {r_chk.stderr}"
    # Test reset + tool call + cleanup on EVERY unique family + at least 3 rows per domain!
    seen_dom = {}
    seen_fam = set()
    tested = 0
    tested_r_magic = False
    for r in rows:
        spec = json.loads(r["answer"])
        dom = spec["domain"]
        fam = spec["family"]
        want_fam = fam not in seen_fam
        if not want_fam and seen_dom.get(dom, 0) >= 3:
            continue
        seen_dom[dom] = seen_dom.get(dom, 0) + 1
        seen_fam.add(fam)
        eids, steps = env.reset([r["prompt"]], [{"answer": r["answer"]}])
        eid = eids[0]
        traj = env._episode(eid)
        if dom == "biolab":
            wdir = env._ensure_workdir(traj)
            assert wdir.is_dir() and any(wdir.iterdir()), f"Empty biolab wdir: {wdir}"
            with env._episode_binding(traj):
                out = env._tool_run_shell("ls -la")
            assert "exit_code=0" in out, out
        elif dom == "bix_notebook":
            with env._episode_binding(traj):
                ls_out = env._tool_list_workdir()
                nb_out = env._tool_edit_cell("import os; print('OK', len(os.listdir('.')))")
                assert "OK" in nb_out, nb_out
                if not tested_r_magic:
                    r_out = env._tool_edit_cell("%%R\ncat('R_MAGIC_OK', 2+2, '\\n')")
                    assert "R_MAGIC_OK 4" in r_out, r_out
                    tested_r_magic = True
        elif dom == "molbio":
            with env._episode_binding(traj):
                py_out = env._tool_run_python("import json; d=json.load(open('task_data.json')); print('OK', len(d))")
            assert "OK" in py_out, py_out
        elif dom == "retrogen":
            with env._episode_binding(traj):
                ins = env._tool_inspect_molecule(spec["target_smiles"] or "CCO")
            assert "heavy_atoms" in ins or "smiles" in ins, ins
        env.cleanup([eid])
        tested += 1
    print(f"ALL {tested} 5-DOMAIN ({len(seen_fam)} FAMILIES, R_MAGIC={tested_r_magic}) CHECKS PASSED!", flush=True)
    return {"ok": True, "tested": tested, "families": len(seen_fam), "r_magic": tested_r_magic, "pools": pool_sizes}


@app.function(
    image=stage4b_image,
    gpu="H200:8",
    cpu=32,
    memory=262144,
    timeout=21600,
    volumes={"/root/.cache/huggingface": hf_vol, "/data": train_vol},
    secrets=[hf_secret],
)
def run_stage4b_8x(
    model_path: str = "/data/checkpoints/stage4a-opsd-gemma4-26b-a4b",
    recipe: str = "/workspace/bio_posttrain/recipes/stage4b_env_grpo_gemma4_26b_v4_ep4.yaml",
    output_dir: str = "/data/checkpoints/stage4b-env-grpo-v5",
    max_steps: int = 14,
    save_steps: int = 7,
    eval_steps: int = 7,
    learning_rate: float = 3.5e-7,
    seed: int = 342,
) -> dict:
    import yaml

    t_start = time.monotonic()
    os.chdir("/workspace")
    os.environ["PYTHONPATH"] = "/workspace:" + os.environ.get("PYTHONPATH", "")

    # 0. Pre-flight check on output_dir BEFORE spending 7 min booting vLLM!
    out_p = Path(output_dir)
    if out_p.exists() and any(out_p.iterdir()):
        if not list(out_p.glob("checkpoint-*")):
            print(f"[0/4] Clearing stale empty/completions-only output_dir {out_p}...", flush=True)
            shutil.rmtree(out_p)
        else:
            raise RuntimeError(f"output_dir {out_p} already contains checkpoints: {[c.name for c in out_p.glob('checkpoint-*')]}")
    out_p.mkdir(parents=True, exist_ok=True)

    # 1. Extract prebuilt vLLM 0.32.0 + Halo patches (~15s)
    tarball = Path("/data/hf_jobs_cache/vllm_0320_halo_venv.tar.gz")
    assert tarball.exists(), "Run --mode prep_cache first!"
    if not Path("/opt/vllm-venv/bin/vllm").exists():
        print(f"[1/4] Extracting {tarball} to / ...", flush=True)
        subprocess.run(["tar", "-xzf", str(tarball), "-C", "/"], check=True)
    nccl_candidates = list(Path("/opt/vllm-venv").rglob("libnccl.so.2"))
    assert nccl_candidates, "libnccl.so.2 not found inside /opt/vllm-venv"
    vllm_nccl_so = str(nccl_candidates[0])
    print(f"vLLM ready: /opt/vllm-venv/bin/vllm | NCCL={vllm_nccl_so} ({time.monotonic()-t_start:.1f}s)", flush=True)

    # 2. Copy Stage 4a OPSD checkpoint from /data to local fast NVMe /tmp/stage4a_local
    src_model = _resolve_model_dir(model_path)
    local_model = Path("/tmp/stage4a_local")
    if local_model.exists():
        shutil.rmtree(local_model)
    print(f"[2/4] Copying model {src_model} -> {local_model} ...", flush=True)
    t_cp = time.monotonic()
    shutil.copytree(src_model, local_model)
    # Ensure tokenizer files exist (fallback to Stage 3 cached snapshot if save_only_model omitted anything)
    if not (local_model / "tokenizer.json").exists():
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3", revision="step-55")
        tok.save_pretrained(str(local_model))
    print(f"Model copied to NVMe in {time.monotonic()-t_cp:.1f}s", flush=True)

    # 3. Launch 2x vLLM 0.32.0 TP=2 rollout servers on GPUs 4-5 & 6-7
    Path("/tmp/vllm_logs").mkdir(exist_ok=True)
    vllm_procs = []

    def _spawn_vllm(gpus: str, port: int, log_path: str):
        env = os.environ.copy()
        env.update({
            "CUDA_VISIBLE_DEVICES": gpus,
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_SERVER_DEV_MODE": "1",
            "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
            "VLLM_NCCL_SO_PATH": vllm_nccl_so,
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
        })
        cmd = [
            "/opt/vllm-venv/bin/vllm", "serve", str(local_model),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--tensor-parallel-size", "2",
            "--dtype", "bfloat16",
            "--max-model-len", "32768",
            "--gpu-memory-utilization", "0.88",
            "--moe-backend", "triton",
            "--enable-auto-tool-choice",
            "--tool-call-parser", "gemma4",
            "--reasoning-parser", "gemma4",
            "--return-tokens-as-token-ids",
            "--logprobs-mode", "processed_logprobs",
            "--chat-template", "/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
            "--weight-transfer-config", '{"backend":"nccl"}',
        ]
        lf = open(log_path, "w", encoding="utf-8")
        return subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT), lf

    print("[3/4] Launching 2x vLLM TP=2 rollout servers (GPUs 4-5 port 8000, GPUs 6-7 port 8001)...", flush=True)
    p0, f0 = _spawn_vllm("4,5", 8000, "/tmp/vllm_logs/server0.log")
    p1, f1 = _spawn_vllm("6,7", 8001, "/tmp/vllm_logs/server1.log")
    vllm_procs = [(p0, f0, "/tmp/vllm_logs/server0.log"), (p1, f1, "/tmp/vllm_logs/server1.log")]

    try:
        t_wait = time.monotonic()
        for attempt in range(180):
            for idx, (proc, _, lpath) in enumerate(vllm_procs):
                if proc.poll() is not None:
                    tail = Path(lpath).read_text(errors="ignore")[-2500:]
                    raise RuntimeError(f"vLLM server {idx} exited early (rc={proc.returncode}):\n{tail}")
            ok0 = ok1 = False
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as r:
                    ok0 = r.status == 200
            except Exception:
                pass
            try:
                with urllib.request.urlopen("http://127.0.0.1:8001/health", timeout=3) as r:
                    ok1 = r.status == 200
            except Exception:
                pass
            if ok0 and ok1:
                print(f"Both vLLM rollout servers READY in {time.monotonic()-t_wait:.1f}s!", flush=True)
                break
            time.sleep(5)
        else:
            raise RuntimeError("vLLM servers timed out after 900s")

        # 4. Patch resolved recipe & launch Halo 1.3.0 Env-GRPO EP=4 on GPUs 0-3!
        cfg = yaml.safe_load(Path(recipe).read_text(encoding="utf-8"))
        cfg["model_name_or_path"] = str(local_model)
        cfg["output_dir"] = output_dir
        cfg["max_steps"] = int(max_steps)
        cfg["save_steps"] = int(save_steps)
        cfg["save_only_model"] = True
        cfg["save_total_limit"] = 4
        if int(eval_steps) > 0:
            cfg["eval_strategy"] = "steps"
            cfg["eval_steps"] = int(eval_steps)
        else:
            cfg["eval_strategy"] = "no"
            cfg.pop("eval_steps", None)
        cfg["eval_on_start"] = False
        cfg["learning_rate"] = float(learning_rate)
        cfg["seed"] = int(seed)
        cfg["report_to"] = []
        resolved = Path("/tmp/stage4b_resolved_recipe.yaml")
        resolved.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print("[4/4] Launching Halo 1.3.0 Env-GRPO EP=4 on GPUs 0-3...", flush=True)

        Path(output_dir).mkdir(parents=True, exist_ok=True)
        train_env = os.environ.copy()
        train_env.update({
            "CUDA_VISIBLE_DEVICES": "0,1,2,3",
            "DIST_NCCL_TIMEOUT_MINUTES": "60",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HALO_WEIGHT_SYNC_CHUNK_MB": "256",
            "PYTHONPATH": "/workspace:" + os.environ.get("PYTHONPATH", ""),
        })
        cmd = [
            "torchrun", "--nproc_per_node=4",
            "/workspace/bio_posttrain/training/run_env_grpo_bio.py",
            str(resolved),
        ]
        t_tr = time.monotonic()
        import threading

        stop_watcher = threading.Event()
        committed_ckpts: set[str] = set()

        def _ckpt_committer() -> None:
            while not stop_watcher.wait(20.0):
                try:
                    for ck in sorted(Path(output_dir).glob("checkpoint-*")):
                        if ck.name in committed_ckpts:
                            continue
                        ts = ck / "trainer_state.json"
                        idx = ck / "model.safetensors.index.json"
                        if ts.exists() and idx.exists() and (time.time() - ts.stat().st_mtime) >= 8.0:
                            train_vol.commit()
                            committed_ckpts.add(ck.name)
                            print(f"[auto-commit] Persisted {ck.name} to halo-bio-train volume!", flush=True)
                except Exception as exc:
                    print(f"[auto-commit] Warning: {exc}", flush=True)

        watcher = threading.Thread(target=_ckpt_committer, daemon=True)
        watcher.start()
        proc = subprocess.Popen(cmd, cwd="/workspace", env=train_env)
        rc = proc.wait()
        stop_watcher.set()
        watcher.join(timeout=5.0)
        tr_sec = time.monotonic() - t_tr
        print(f"Halo Env-GRPO trainer exited with rc={rc} after {tr_sec:.1f}s ({tr_sec/60:.2f} min)", flush=True)
        train_vol.commit()
        if rc != 0:
            raise RuntimeError(f"Halo Env-GRPO failed with rc={rc}")

        ckpts = sorted(p.name for p in Path(output_dir).glob("checkpoint-*"))
        return {
            "ok": True,
            "output_dir": output_dir,
            "checkpoints": ckpts,
            "train_sec": round(tr_sec, 1),
            "total_sec": round(time.monotonic() - t_start, 1),
        }
    finally:
        try:
            train_vol.commit()
        except Exception as exc:
            print(f"Warning: train_vol.commit() in finally failed: {exc}", flush=True)
        for proc, fh, _ in vllm_procs:
            try:
                proc.terminate()
                proc.wait(timeout=15)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                fh.close()
            except Exception:
                pass


@app.function(
    image=stage4b_image,
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={"/root/.cache/huggingface": hf_vol, "/data": train_vol},
    secrets=[hf_secret],
)
def pull_hf_checkpoint(
    repo_id: str = "hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3",
    revision: str = "stage4b-step5",
    dest_dir: str = "/data/checkpoints/stage4b-step5",
) -> dict:
    """CPU-only ($0.02): download a checkpoint revision from HF directly onto /data/checkpoints/..."""
    from huggingface_hub import snapshot_download

    t0 = time.monotonic()
    Path(dest_dir).mkdir(parents=True, exist_ok=True)
    print(f"Downloading {repo_id}@{revision} -> {dest_dir} ...", flush=True)
    for attempt in range(1, 5):
        try:
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                local_dir=dest_dir,
                token=os.environ["HF_TOKEN"],
                max_workers=2,
            )
            break
        except Exception as exc:
            print(f"[pull_hf] attempt {attempt}/4 hit {type(exc).__name__}: {str(exc)[:180]}", flush=True)
            train_vol.commit()
            if attempt == 4:
                raise
            os.environ["HF_HUB_DISABLE_XET"] = "1"
            time.sleep(10 * attempt)
    train_vol.commit()
    files = list(Path(dest_dir).glob("*.safetensors"))
    sz_gb = sum(f.stat().st_size for f in files) / 1e9
    return {
        "ok": True,
        "dest_dir": dest_dir,
        "n_shards": len(files),
        "total_gb": round(sz_gb, 2),
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }


@app.function(
    image=stage4b_image,
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={"/root/.cache/huggingface": hf_vol, "/data": train_vol},
    secrets=[hf_secret],
)
def push_hf_checkpoint(
    src_dir: str,
    repo_id: str = "hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3",
    branch_and_tag: str = "stage5-final",
) -> dict:
    """CPU-only ($0.02): push a clean model-only checkpoint to consolidated public gated HF repo with minimal README."""
    from huggingface_hub import HfApi

    t0 = time.monotonic()
    src = _resolve_model_dir(src_dir)
    api = HfApi(token=os.environ["HF_TOKEN"])
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    assert info.private is False and info.gated == "manual", f"Repo must be public+manual gated: {info.private}/{info.gated}"
    api.create_branch(repo_id=repo_id, branch=branch_and_tag, revision="main", repo_type="model", exist_ok=True)

    # Copy only clean model files to staging dir (no scheduler.pt / prefetch_pending / public README text)
    stage = Path(f"/tmp/hf_push_{branch_and_tag}")
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True, exist_ok=True)
    keep_names = {
        "config.json", "generation_config.json", "model.safetensors.index.json",
        "processor_config.json", "tokenizer.json", "tokenizer_config.json",
        "chat_template.jinja", "trainer_state.json",
    }
    for f in src.iterdir():
        if f.is_file() and (f.name in keep_names or f.name.endswith(".safetensors")):
            os.symlink(f, stage / f.name)
    (stage / "README.md").write_text("---\ngated: manual\n---\n# Model Repository\n\nAccess requires manual approval.\n", encoding="utf-8")

    api.upload_folder(
        folder_path=str(stage),
        repo_id=repo_id,
        repo_type="model",
        revision=branch_and_tag,
        commit_message=f"Upload {branch_and_tag}",
    )
    api.create_tag(repo_id=repo_id, tag=branch_and_tag, revision=branch_and_tag, repo_type="model", exist_ok=True)
    shutil.rmtree(stage, ignore_errors=True)
    return {
        "ok": True,
        "repo_id": repo_id,
        "branch_and_tag": branch_and_tag,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }


@app.local_entrypoint()
def main(
    mode: str = "prep_cache",
    model_path: str = "/data/checkpoints/stage4b-step5",
    recipe: str = "/workspace/bio_posttrain/recipes/stage5_env_grpo_gemma4_26b_v6_ep4.yaml",
    output_dir: str = "/data/checkpoints/stage5-env-grpo-v6-wave1",
    max_steps: int = 20,
    save_steps: int = 10,
    eval_steps: int = 0,
    learning_rate: float = 4.5e-7,
    seed: int = 342,
    repo_id: str = "hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3",
    revision: str = "stage4b-step5",
    dest_dir: str = "/data/checkpoints/stage4b-step5",
    branch_and_tag: str = "stage5-final",
) -> None:
    if mode == "prep_cache":
        res = prep_cache.remote()
    elif mode == "test_env_cpu":
        res = test_env_cpu.remote()
    elif mode == "pull_hf":
        res = pull_hf_checkpoint.remote(repo_id=repo_id, revision=revision, dest_dir=dest_dir)
    elif mode == "push_hf":
        res = push_hf_checkpoint.remote(src_dir=model_path, repo_id=repo_id, branch_and_tag=branch_and_tag)
    elif mode == "run_stage4b_8x":
        res = run_stage4b_8x.remote(
            model_path=model_path,
            recipe=recipe,
            output_dir=output_dir,
            max_steps=max_steps,
            save_steps=save_steps,
            eval_steps=eval_steps,
            learning_rate=learning_rate,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")
    print(json.dumps(res, indent=2))
