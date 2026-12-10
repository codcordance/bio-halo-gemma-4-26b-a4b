#!/usr/bin/env python3
"""Modal runner for official Halo 1.3.0 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) on H200 GPUs.

Mounts:
  - `gemma4-hf-weights-cache` -> `/root/.cache/huggingface` (reuses cached google/gemma-4-26B-A4B-it!)
  - `halo-bio-train`          -> `/data` (curated_v3 datasets & saved checkpoints)
  - `halo-hf-secret`          -> `HF_TOKEN` for private Hugging Face push/pull

Entrypoints (via `modal run bio_posttrain/training/run_halo_modal.py --mode <mode> ...`):
  - `smoke`:            CPU-only check inside `hopper-1.3.0` verifying PyArrow load + Gemma 4 Jinja
                        rendering + Offline-GRPO prefix invariant on `curated_v3/` datasets.
  - `sft_4x` / `sft_8x`: Run Halo 1.3.0 `scripts/training/sft.py` in `bf16` on 4x H200 (LoRA r=64)
                        or 8x H200 (full-parameter EP=8). Supports `--max-steps 5` dry-runs!
  - `grpo_4x` / `grpo_8x`: Run Halo 1.3.0 `scripts/training/grpo/offline.py` in `bf16` on 4x H200
                        (LoRA r=64) or 8x H200 (full-parameter EP=8).
  - `merge_push`:       Merge LoRA adapters (if `--is-lora`) via `scripts/after_training/merge_peft_adapters.py`
                        and upload merged checkpoint to private HF `hackhalogemmabio/gemma-4-26b-a4b-bio-halo`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time

import modal

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/workspace")

app = modal.App("halo-bio-posttrain")

hf_vol = modal.Volume.from_name("gemma4-hf-weights-cache", create_if_missing=True)
train_vol = modal.Volume.from_name("halo-bio-train", create_if_missing=True)
hf_secret = modal.Secret.from_name("halo-hf-secret")

# Official Halo 1.3.0 Hopper image (SM90 H100/H200 with FA2/FA3/DeepEP/FlexAttention)
halo_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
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
    .add_local_dir(
        str(_REPO_ROOT / "bio_posttrain" / "recipes"),
        remote_path="/workspace/bio_posttrain/recipes",
    )
    .add_local_dir(
        str(_REPO_ROOT / "jinja-templates"),
        remote_path="/workspace/jinja-templates",
    )
)


def _find_halo_workdir() -> str:
    for cand in ("/workspace", "/app", "/halo", "/opt/halo"):
        if Path(cand, "scripts", "training", "sft.py").is_file():
            return cand
    # Fallback: locate sft.py
    out = subprocess.check_output(["find", "/", "-maxdepth", "4", "-path", "*/scripts/training/sft.py"], text=True, stderr=subprocess.DEVNULL)
    first = out.strip().splitlines()[0]
    return str(Path(first).parents[2])


def _run_stream(cmd: list[str], cwd: str) -> float:
    t0 = time.monotonic()
    print(f"\n>>> Running in {cwd}: {' '.join(cmd)}\n", flush=True)
    proc = subprocess.Popen(cmd, cwd=cwd)
    rc = proc.wait()
    elapsed = time.monotonic() - t0
    print(f"\n<<< Exit code {rc} after {elapsed:.1f}s ({elapsed/60:.2f} min)\n", flush=True)
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(cmd)}")
    return elapsed


@app.function(
    image=halo_image,
    cpu=4,
    memory=16384,
    timeout=900,
    volumes={"/root/.cache/huggingface": hf_vol, "/data": train_vol},
    secrets=[hf_secret],
)
def smoke_check() -> dict:
    """CPU-only verification inside official Halo 1.3.0 container: PyArrow load + Gemma 4 tokenizer + Jinja."""
    workdir = _find_halo_workdir()
    print("Halo workdir:", workdir, flush=True)
    print("Files in /data/curated_v3:", sorted(os.listdir("/data/curated_v3")), flush=True)

    import datasets
    from transformers import AutoTokenizer
    import sys

    sys.path.insert(0, workdir)
    from halo.data.chat_render import render_chat_template
    from halo.data.conversation import chat_template_kwargs
    from halo.data.pipeline.prompt_completion import render_prompt_completions
    from functools import partial

    tok = AutoTokenizer.from_pretrained("google/gemma-4-26B-A4B-it")
    tok.chat_template = Path("/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja").read_text(encoding="utf-8")

    # 1. Load SFT JSONL via HuggingFace datasets (PyArrow!)
    sft_ds = datasets.load_dataset("json", data_files="/data/curated_v3/COMBINED_KICKSTART_SFT_TEAM_V3.jsonl", split="train")
    print(f"PyArrow SFT load OK: {len(sft_ds)} rows, cols={sft_ds.column_names}", flush=True)
    sft_toks = []
    for idx in range(min(40, len(sft_ds))):
        row = sft_ds[idx]
        kw = chat_template_kwargs(row, interleaved_thinking=False, tools_field="tools", reasoning_effort_field=None)
        txt = render_chat_template(tok, row["prompt"], **kw)
        assert "<|turn>model\n" in txt, f"Missing model turn on row {idx}"
        sft_toks.append(len(tok(txt, add_special_tokens=False)["input_ids"]))

    # 2. Load Offline-GRPO JSONL via HuggingFace datasets (PyArrow!)
    grpo_ds = datasets.load_dataset("json", data_files="/data/curated_v3/BIO_OFFLINE_GRPO_TEAM_V3.jsonl", split="train")
    print(f"PyArrow Offline-GRPO load OK: {len(grpo_ds)} groups, cols={grpo_ds.column_names}", flush=True)
    grpo_comps_ok = 0
    for idx in range(min(20, len(grpo_ds))):
        row = grpo_ds[idx]
        kw = chat_template_kwargs(row, interleaved_thinking=False, tools_field="tools", reasoning_effort_field=None)
        p_txt, c_txts = render_prompt_completions(
            partial(render_chat_template, tok, **kw),
            row["prompt"],
            [("completions", c) for c in row["completions"]],
        )
        assert len(c_txts) == len(row["rewards"]) >= 2
        grpo_comps_ok += len(c_txts)

    res = {
        "ok": True,
        "halo_workdir": workdir,
        "sft_rows": len(sft_ds),
        "sft_sample_mean_tokens": round(sum(sft_toks) / max(1, len(sft_toks)), 1),
        "sft_sample_max_tokens": max(sft_toks) if sft_toks else 0,
        "grpo_groups": len(grpo_ds),
        "grpo_sample_completions_rendered": grpo_comps_ok,
    }
    print("SMOKE_RESULT=" + json.dumps(res, indent=2), flush=True)
    return res


def _run_torchrun(
    script_rel: str,
    recipe_path: str,
    dataset_path: str,
    output_dir: str,
    nproc: int,
    model_name_or_path: str = "",
    max_steps: int = -1,
    num_train_epochs: float | None = None,
    extra_args: list[str] | None = None,
) -> dict:
    import yaml

    workdir = _find_halo_workdir()
    if workdir != "/workspace":
        subprocess.run(["cp", "-r", "/workspace/bio_posttrain", f"{workdir}/"], check=True)
        subprocess.run(["cp", "-r", "/workspace/jinja-templates", f"{workdir}/"], check=True)

    # Patch YAML fields directly (Halo's CLI parser forbids union-typed overrides like --dataset).
    cfg = yaml.safe_load((Path(workdir) / recipe_path).read_text(encoding="utf-8"))
    cfg["dataset"] = [dataset_path]
    cfg["output_dir"] = output_dir
    cfg["report_to"] = []
    if model_name_or_path:
        cfg["model_name_or_path"] = model_name_or_path
    if max_steps and max_steps > 0:
        cfg["max_steps"] = int(max_steps)
        if int(max_steps) <= 10:
            cfg["save_strategy"] = "no"
            cfg["eval_strategy"] = "no"
        else:
            cfg["save_strategy"] = "steps"
            cfg["save_steps"] = int(max_steps)
            cfg["eval_strategy"] = "steps"
            cfg["eval_steps"] = int(max_steps)
    elif num_train_epochs is not None:
        cfg["num_train_epochs"] = float(num_train_epochs)

    resolved_yaml = Path("/tmp/halo_resolved_recipe.yaml")
    resolved_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print("Resolved recipe:\n" + resolved_yaml.read_text(encoding="utf-8"), flush=True)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    cmd = [
        "torchrun",
        f"--nproc_per_node={nproc}",
        script_rel,
        str(resolved_yaml),
    ]
    if extra_args:
        cmd.extend(extra_args)

    elapsed = _run_stream(cmd, cwd=workdir)
    train_vol.commit()
    ckpts = sorted(str(p.name) for p in Path(output_dir).glob("checkpoint-*"))
    return {
        "ok": True,
        "script": script_rel,
        "recipe": recipe_path,
        "output_dir": output_dir,
        "elapsed_sec": round(elapsed, 1),
        "checkpoints": ckpts,
    }


@app.function(
    image=halo_image,
    cpu=4,
    memory=16384,
    timeout=900,
    volumes={"/root/.cache/huggingface": hf_vol, "/data": train_vol},
    secrets=[hf_secret],
)
def opsd_smoke_check(
    recipe: str = "bio_posttrain/recipes/stage4a_opsd_gemma4_26b_ep8.yaml",
    dataset: str = "/data/stage4_opsd_v4_mega/train.jsonl",
) -> dict:
    """CPU-only pre-flight audit of Stage 4a OPSD recipe + ALL 4,233 rows inside Halo 1.3.0 SelfDistillTextCollator."""
    import sys
    import yaml

    workdir = _find_halo_workdir()
    if workdir != "/workspace":
        subprocess.run(["cp", "-r", "/workspace/bio_posttrain", f"{workdir}/"], check=True)
        subprocess.run(["cp", "-r", "/workspace/jinja-templates", f"{workdir}/"], check=True)
    os.chdir(workdir)
    sys.path.insert(0, workdir)

    from transformers import AutoTokenizer
    from trl import SFTConfig
    from halo.configs.distillation import SelfDistillScriptArguments
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.script_arguments import ModelArguments
    from halo.data.collators.self_distill import SelfDistillTextCollator, encode_self_distill_row, privileged_hint, format_field_names
    from halo.data.pipeline.text_rows import text_render_kwargs
    from halo.entrypoints.data_setup import load_script_datasets
    from halo.entrypoints.script import parse_script_args

    cfg = yaml.safe_load((Path(workdir) / recipe).read_text(encoding="utf-8"))
    cfg["dataset"] = [dataset]
    cfg["output_dir"] = "/tmp/opsd_smoke_out"
    cfg["report_to"] = []
    cfg["bf16"] = False
    cfg["use_cpu"] = True
    tmp_yaml = Path("/tmp/opsd_smoke_resolved.yaml")
    tmp_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # 1. Exact Halo dataclass arg parsing & validation!
    sys.argv = ["self_distill.py", str(tmp_yaml)]
    script_args, training_args, model_config, parallel_args = parse_script_args(
        SelfDistillScriptArguments, SFTConfig, ModelArguments, ParallelismArguments
    )
    print(f"Schema OK! model={model_config.model_name_or_path}@{model_config.model_revision}, ref_kl={script_args.reference_kl_coef}, loss={script_args.sdpg_loss}", flush=True)

    # 2. Load dataset via PyArrow JSON loader
    import datasets
    ds = datasets.load_dataset("json", data_files=dataset)
    print(f"Dataset loaded: train={len(ds['train'])}", flush=True)

    # 3. Load tokenizer from cached Stage 3 @step-55 and run SelfDistillTextCollator across ALL rows!
    tok = AutoTokenizer.from_pretrained(model_config.model_name_or_path, revision=model_config.model_revision)
    if script_args.chat_template:
        tok.chat_template = Path(script_args.chat_template).read_text(encoding="utf-8")
    if tok.pad_token is None:
        tok.pad_token = script_args.pad_token or tok.eos_token

    collator = SelfDistillTextCollator(
        tokenizer=tok,
        max_length=training_args.max_length,
        hint_template=script_args.sdpg_hint_template,
        answer_field=script_args.sdpg_answer_field,
        solution_field=script_args.privileged_solution_field,
        confidence_field=None,
        confidence_power=4.0,
        confidence_normalizer=None,
        response_prompt_template=script_args.assistant_message_template if script_args.train_on_completions_only else None,
        train_on_completions_only=script_args.train_on_completions_only,
        model_config=model_config,
        generation_config=None,
        **text_render_kwargs(script_args),
    )

    hintless = 0
    max_s_len = 0
    max_t_len = 0
    min_sup = 10**9
    for idx, row in enumerate(ds["train"]):
        if privileged_hint(script_args.sdpg_hint_template, answer=row[script_args.sdpg_answer_field], solution=row[script_args.privileged_solution_field]) is None:
            hintless += 1
        enc = encode_self_distill_row(row, collator=collator)
        max_s_len = max(max_s_len, len(enc["input_ids"]))
        max_t_len = max(max_t_len, len(enc["teacher_input_ids"]))
        n_sup = sum(1 for x in enc["labels"] if x != -100)
        min_sup = min(min_sup, n_sup)

    res = {
        "ok": True,
        "train_rows": len(ds["train"]),
        "eval_rows": len(ds.get("test", [])),
        "hintless_rows": hintless,
        "max_student_tokens": max_s_len,
        "max_teacher_tokens": max_t_len,
        "min_supervised_response_tokens": min_sup,
    }
    print("OPSD_SMOKE_RESULT=" + json.dumps(res, indent=2), flush=True)
    return res


@app.function(
    image=halo_image,
    gpu="H200:8",
    cpu=32,
    memory=262144,
    timeout=10800,
    volumes={"/root/.cache/huggingface": hf_vol, "/data": train_vol},
    secrets=[hf_secret],
)
def run_opsd_8x(
    recipe: str = "bio_posttrain/recipes/stage4a_opsd_gemma4_26b_ep8.yaml",
    dataset: str = "/data/stage4_opsd_v4_mega/train.jsonl",
    output_dir: str = "/data/checkpoints/stage4a-opsd-gemma4-26b-a4b",
    max_steps: int = -1,
    num_train_epochs: float = 1.0,
    extra_args_json: str = "[]",
) -> dict:
    return _run_torchrun(
        "scripts/training/distillation/self_distill.py",
        recipe,
        dataset,
        output_dir,
        nproc=8,
        max_steps=max_steps,
        num_train_epochs=num_train_epochs,
        extra_args=json.loads(extra_args_json),
    )


@app.function(
    image=halo_image,
    gpu="H200:4",
    cpu=16,
    memory=131072,
    timeout=10800,
    volumes={"/root/.cache/huggingface": hf_vol, "/data": train_vol},
    secrets=[hf_secret],
)
def run_sft_4x(
    recipe: str = "bio_posttrain/recipes/stage1_sft_gemma4_26b_lora_fsdp.yaml",
    dataset: str = "/data/curated_v3/COMBINED_KICKSTART_SFT_TEAM_V3.jsonl",
    output_dir: str = "/data/checkpoints/stage1-sft-lora",
    max_steps: int = -1,
    num_train_epochs: float = 2.0,
    extra_args_json: str = "[]",
) -> dict:
    return _run_torchrun(
        "scripts/training/sft.py",
        recipe,
        dataset,
        output_dir,
        nproc=4,
        max_steps=max_steps,
        num_train_epochs=num_train_epochs,
        extra_args=json.loads(extra_args_json),
    )


@app.function(
    image=halo_image,
    gpu="H200:8",
    cpu=32,
    memory=262144,
    timeout=10800,
    volumes={"/root/.cache/huggingface": hf_vol, "/data": train_vol},
    secrets=[hf_secret],
)
def run_sft_8x(
    recipe: str = "bio_posttrain/recipes/stage1_sft_gemma4_26b_ep8.yaml",
    dataset: str = "/data/curated_v3/COMBINED_KICKSTART_SFT_TEAM_V3.jsonl",
    output_dir: str = "/data/checkpoints/stage1-sft-ep8",
    max_steps: int = -1,
    num_train_epochs: float = 2.0,
    extra_args_json: str = "[]",
) -> dict:
    return _run_torchrun(
        "scripts/training/sft.py",
        recipe,
        dataset,
        output_dir,
        nproc=8,
        max_steps=max_steps,
        num_train_epochs=num_train_epochs,
        extra_args=json.loads(extra_args_json),
    )


@app.function(
    image=halo_image,
    gpu="H200:4",
    cpu=16,
    memory=131072,
    timeout=10800,
    volumes={"/root/.cache/huggingface": hf_vol, "/data": train_vol},
    secrets=[hf_secret],
)
def run_grpo_4x(
    recipe: str = "bio_posttrain/recipes/stage2_offline_grpo_gemma4_26b_lora_fsdp.yaml",
    model_path: str = "/data/checkpoints/stage1-sft-merged",
    dataset: str = "/data/curated_v3/BIO_OFFLINE_GRPO_TEAM_V3_WC_BLENDED.jsonl",
    output_dir: str = "/data/checkpoints/stage2-offline-grpo-lora",
    max_steps: int = -1,
    num_train_epochs: float = 1.0,
    extra_args_json: str = "[]",
) -> dict:
    return _run_torchrun(
        "scripts/training/grpo/offline.py",
        recipe,
        dataset,
        output_dir,
        nproc=4,
        model_name_or_path=model_path,
        max_steps=max_steps,
        num_train_epochs=num_train_epochs,
        extra_args=json.loads(extra_args_json),
    )


@app.function(
    image=halo_image,
    gpu="H200:8",
    cpu=32,
    memory=262144,
    timeout=10800,
    volumes={"/root/.cache/huggingface": hf_vol, "/data": train_vol},
    secrets=[hf_secret],
)
def run_grpo_8x(
    recipe: str = "bio_posttrain/recipes/stage2_offline_grpo_gemma4_26b_ep8.yaml",
    model_path: str = "/data/checkpoints/stage1-sft-ep8",
    dataset: str = "/data/curated_v3/BIO_OFFLINE_GRPO_TEAM_V3_WC_BLENDED.jsonl",
    output_dir: str = "/data/checkpoints/stage2-offline-grpo-ep8",
    max_steps: int = -1,
    num_train_epochs: float = 1.0,
    extra_args_json: str = "[]",
) -> dict:
    return _run_torchrun(
        "scripts/training/grpo/offline.py",
        recipe,
        dataset,
        output_dir,
        nproc=8,
        model_name_or_path=model_path,
        max_steps=max_steps,
        num_train_epochs=num_train_epochs,
        extra_args=json.loads(extra_args_json),
    )


@app.function(
    image=halo_image,
    gpu="H200:1",
    cpu=8,
    memory=98304,
    timeout=3600,
    volumes={"/root/.cache/huggingface": hf_vol, "/data": train_vol},
    secrets=[hf_secret],
)
def merge_and_push_hf(
    source_dir: str,
    merged_dir: str = "",
    base_model: str = "google/gemma-4-26B-A4B-it",
    is_lora: bool = False,
    hf_repo_id: str = "hackhalogemmabio/gemma-4-26b-a4b-bio-halo",
    hf_branch: str = "main",
    commit_message: str = "Upload Halo 1.3.0 checkpoint",
    push_to_hf: bool = True,
) -> dict:
    workdir = _find_halo_workdir()
    final_dir = source_dir
    if is_lora:
        assert merged_dir, "merged_dir required when is_lora=True"
        Path(merged_dir).mkdir(parents=True, exist_ok=True)
        _run_stream(
            [
                "python",
                "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                source_dir,
                "--output_dir",
                merged_dir,
                "--streaming",
            ],
            cwd=workdir,
        )
        train_vol.commit()
        final_dir = merged_dir

    commit_sha = None
    if push_to_hf:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ["HF_TOKEN"])
        info = api.repo_info(repo_id=hf_repo_id, repo_type="model")
        assert info.private is True, f"Refusing to push to non-private repo {hf_repo_id}!"
        if hf_branch != "main":
            try:
                api.create_branch(repo_id=hf_repo_id, repo_type="model", branch=hf_branch, exist_ok=True)
            except Exception as e:
                print("Branch note:", e, flush=True)
        res = api.upload_folder(
            folder_path=final_dir,
            repo_id=hf_repo_id,
            repo_type="model",
            revision=hf_branch,
            commit_message=commit_message,
        )
        info_after = api.repo_info(repo_id=hf_repo_id, repo_type="model")
        assert info_after.private is True
        commit_sha = info_after.sha
        print(f"Uploaded {final_dir} -> {hf_repo_id}@{hf_branch} (private=True, sha={commit_sha})", flush=True)

    return {"ok": True, "final_dir": final_dir, "hf_repo_id": hf_repo_id, "hf_branch": hf_branch, "commit_sha": commit_sha}


@app.function(
    image=halo_image,
    cpu=4,
    memory=32768,
    timeout=1800,
    volumes={"/root/.cache/huggingface": hf_vol, "/data": train_vol},
    secrets=[hf_secret],
)
def merge_lora_cpu(
    adapter_dir: str,
    merged_dir: str,
) -> dict:
    workdir = _find_halo_workdir()
    Path(merged_dir).mkdir(parents=True, exist_ok=True)
    elapsed = _run_stream(
        [
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            adapter_dir,
            "--output_dir",
            merged_dir,
            "--streaming",
        ],
        cwd=workdir,
    )
    train_vol.commit()
    return {"ok": True, "adapter_dir": adapter_dir, "merged_dir": merged_dir, "elapsed_sec": round(elapsed, 1)}


@app.function(
    image=halo_image,
    cpu=4,
    memory=24576,
    timeout=3600,
    volumes={"/data": train_vol},
    secrets=[hf_secret],
)
def export_bf16_push_cpu(
    source_dir: str,
    out_bf16_dir: str,
    hf_repo_id: str = "hackhalogemmabio/gemma-4-26b-a4b-bio-halo",
    hf_branch: str = "main",
    reset_repo_private: bool = False,
    commit_message: str = "Upload clean bf16 Halo 1.3.0 checkpoint",
) -> dict:
    """Shard-by-shard bf16 export (keeps norms/biases in fp32, casts weights/experts to bf16 -> ~52 GB) + private HF push."""
    import shutil
    import torch
    from safetensors.torch import load_file, save_file
    from huggingface_hub import HfApi

    src = Path(source_dir)
    dst = Path(out_bf16_dir)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    total_bytes = 0
    for item in sorted(src.iterdir()):
        if item.name.startswith(("optimizer", "rng_state", "scheduler", "training_args")):
            continue
        if item.is_dir():
            continue
        out_p = dst / item.name
        if item.suffix == ".safetensors":
            sd = load_file(str(item), device="cpu")
            out_sd = {}
            for k, t in sd.items():
                if t.dtype == torch.float32 and not any(tok in k.lower() for tok in ("norm", "bias", "router", "gate", "embed")):
                    out_sd[k] = t.to(torch.bfloat16)
                else:
                    out_sd[k] = t
            save_file(out_sd, str(out_p))
            del sd, out_sd
            total_bytes += out_p.stat().st_size
            print(f"  converted {item.name} -> {out_p.stat().st_size / 1e9:.2f} GB", flush=True)
        else:
            shutil.copy2(item, out_p)
            total_bytes += out_p.stat().st_size

    # Update index total_size if present
    idx_p = dst / "model.safetensors.index.json"
    if idx_p.is_file():
        idx = json.loads(idx_p.read_text(encoding="utf-8"))
        idx.setdefault("metadata", {})["total_size"] = total_bytes
        idx_p.write_text(json.dumps(idx, indent=2), encoding="utf-8")

    train_vol.commit()
    print(f"Exported bf16 checkpoint to {out_bf16_dir}: {total_bytes / 1e9:.2f} GB in {time.monotonic() - t0:.1f}s", flush=True)

    api = HfApi(token=os.environ["HF_TOKEN"])
    if reset_repo_private:
        try:
            info = api.repo_info(repo_id=hf_repo_id, repo_type="model")
            assert info.private is True, f"Refusing to touch non-private repo {hf_repo_id}!"
            api.delete_repo(repo_id=hf_repo_id, repo_type="model")
            print(f"Reset private HF repo {hf_repo_id} to clear old LFS blobs.", flush=True)
        except Exception as e:
            print("Reset note:", e, flush=True)
        api.create_repo(repo_id=hf_repo_id, repo_type="model", private=True, exist_ok=True)
    info = api.repo_info(repo_id=hf_repo_id, repo_type="model")
    assert info.private is True, f"Refusing to push to non-private repo {hf_repo_id}!"
    if hf_branch != "main":
        api.create_branch(repo_id=hf_repo_id, repo_type="model", branch=hf_branch, exist_ok=True)
    api.upload_folder(
        folder_path=str(dst),
        repo_id=hf_repo_id,
        repo_type="model",
        revision=hf_branch,
        commit_message=commit_message,
    )
    info_after = api.repo_info(repo_id=hf_repo_id, repo_type="model")
    assert info_after.private is True
    print(f"Uploaded bf16 {out_bf16_dir} -> {hf_repo_id}@{hf_branch} (private=True, sha={info_after.sha})", flush=True)
    return {
        "ok": True,
        "out_bf16_dir": out_bf16_dir,
        "size_gb": round(total_bytes / 1e9, 2),
        "hf_repo_id": hf_repo_id,
        "hf_branch": hf_branch,
        "commit_sha": info_after.sha,
    }


@app.function(
    image=halo_image,
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={"/data": train_vol},
    secrets=[hf_secret],
)
def pull_hf_cpu(
    local_dir: str,
    hf_repo_id: str = "hackhalogemmabio/gemma-4-26b-a4b-bio-halo",
    hf_branch: str = "main",
) -> dict:
    from huggingface_hub import snapshot_download

    t0 = time.monotonic()
    Path(local_dir).mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=hf_repo_id,
        repo_type="model",
        revision=hf_branch,
        local_dir=local_dir,
        token=os.environ["HF_TOKEN"],
    )
    train_vol.commit()
    n_files = len(list(Path(local_dir).glob("*.safetensors")))
    print(f"Pulled {hf_repo_id}@{hf_branch} -> {local_dir} ({n_files} shards) in {time.monotonic() - t0:.1f}s", flush=True)
    return {"ok": True, "local_dir": local_dir, "shards": n_files, "elapsed_sec": round(time.monotonic() - t0, 1)}


@app.function(
    image=halo_image,
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={"/data": train_vol},
    secrets=[hf_secret],
)
def push_hf_cpu(
    source_dir: str,
    hf_repo_id: str = "hackhalogemmabio/gemma-4-26b-a4b-bio-halo",
    hf_branch: str = "main",
    commit_message: str = "Upload Halo 1.3.0 checkpoint",
) -> dict:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    info = api.repo_info(repo_id=hf_repo_id, repo_type="model")
    assert info.private is True, f"Refusing to push to non-private repo {hf_repo_id}!"
    if hf_branch != "main":
        api.create_branch(repo_id=hf_repo_id, repo_type="model", branch=hf_branch, exist_ok=True)
    api.upload_folder(
        folder_path=source_dir,
        repo_id=hf_repo_id,
        repo_type="model",
        revision=hf_branch,
        commit_message=commit_message,
        ignore_patterns=["optimizer*", "rng_state*", "scheduler*", "training_args*"],
    )
    info_after = api.repo_info(repo_id=hf_repo_id, repo_type="model")
    assert info_after.private is True
    print(f"Uploaded {source_dir} -> {hf_repo_id}@{hf_branch} (private=True, sha={info_after.sha})", flush=True)
    return {"ok": True, "source_dir": source_dir, "hf_repo_id": hf_repo_id, "hf_branch": hf_branch, "commit_sha": info_after.sha}


@app.local_entrypoint()
def main(
    mode: str = "smoke",
    recipe: str = "",
    model_path: str = "",
    dataset: str = "",
    output_dir: str = "",
    merged_dir: str = "",
    base_model: str = "google/gemma-4-26B-A4B-it",
    is_lora: bool = False,
    hf_branch: str = "main",
    commit_message: str = "Upload Halo 1.3.0 checkpoint",
    push_to_hf: bool = True,
    max_steps: int = -1,
    num_train_epochs: float = 2.0,
    extra_args_json: str = "[]",
) -> None:
    if mode == "smoke":
        res = smoke_check.remote()
    elif mode == "opsd_smoke":
        res = opsd_smoke_check.remote(
            recipe=recipe or "bio_posttrain/recipes/stage4a_opsd_gemma4_26b_ep8.yaml",
            dataset=dataset or "/data/stage4_opsd_v4_mega/train.jsonl",
        )
    elif mode == "opsd_8x":
        res = run_opsd_8x.remote(
            recipe=recipe or "bio_posttrain/recipes/stage4a_opsd_gemma4_26b_ep8.yaml",
            dataset=dataset or "/data/stage4_opsd_v4_mega/train.jsonl",
            output_dir=output_dir or "/data/checkpoints/stage4a-opsd-gemma4-26b-a4b",
            max_steps=max_steps,
            num_train_epochs=num_train_epochs,
            extra_args_json=extra_args_json,
        )
    elif mode == "sft_4x":
        res = run_sft_4x.remote(
            recipe=recipe or "bio_posttrain/recipes/stage1_sft_gemma4_26b_lora_fsdp.yaml",
            dataset=dataset or "/data/curated_v3/COMBINED_KICKSTART_SFT_TEAM_V3.jsonl",
            output_dir=output_dir or "/data/checkpoints/stage1-sft-lora",
            max_steps=max_steps,
            num_train_epochs=num_train_epochs,
            extra_args_json=extra_args_json,
        )
    elif mode == "sft_8x":
        res = run_sft_8x.remote(
            recipe=recipe or "bio_posttrain/recipes/stage1_sft_gemma4_26b_ep8.yaml",
            dataset=dataset or "/data/curated_v3/COMBINED_KICKSTART_SFT_TEAM_V3.jsonl",
            output_dir=output_dir or "/data/checkpoints/stage1-sft-ep8",
            max_steps=max_steps,
            num_train_epochs=num_train_epochs,
            extra_args_json=extra_args_json,
        )
    elif mode == "grpo_4x":
        res = run_grpo_4x.remote(
            recipe=recipe or "bio_posttrain/recipes/stage2_offline_grpo_gemma4_26b_lora_fsdp.yaml",
            model_path=model_path or "/data/checkpoints/stage1-sft-merged",
            dataset=dataset or "/data/curated_v3/BIO_OFFLINE_GRPO_TEAM_V3_WC_BLENDED.jsonl",
            output_dir=output_dir or "/data/checkpoints/stage2-offline-grpo-lora",
            max_steps=max_steps,
            num_train_epochs=num_train_epochs,
            extra_args_json=extra_args_json,
        )
    elif mode == "grpo_8x":
        res = run_grpo_8x.remote(
            recipe=recipe or "bio_posttrain/recipes/stage2_offline_grpo_gemma4_26b_ep8.yaml",
            model_path=model_path or "/data/checkpoints/stage1-sft-ep8",
            dataset=dataset or "/data/curated_v3/BIO_OFFLINE_GRPO_TEAM_V3_WC_BLENDED.jsonl",
            output_dir=output_dir or "/data/checkpoints/stage2-offline-grpo-ep8",
            max_steps=max_steps,
            num_train_epochs=num_train_epochs,
            extra_args_json=extra_args_json,
        )
    elif mode == "merge_push":
        res = merge_and_push_hf.remote(
            source_dir=model_path or output_dir,
            merged_dir=merged_dir,
            base_model=base_model,
            is_lora=is_lora,
            hf_branch=hf_branch,
            commit_message=commit_message,
            push_to_hf=push_to_hf,
        )
    elif mode == "merge_lora_cpu":
        assert model_path and merged_dir, "--model-path (adapter_dir) and --merged-dir required"
        res = merge_lora_cpu.remote(adapter_dir=model_path, merged_dir=merged_dir)
    elif mode == "export_bf16_push_cpu":
        assert model_path and merged_dir, "--model-path and --merged-dir (out_bf16_dir) required"
        res = export_bf16_push_cpu.remote(
            source_dir=model_path,
            out_bf16_dir=merged_dir,
            hf_branch=hf_branch,
            reset_repo_private=bool(is_lora),
            commit_message=commit_message,
        )
    elif mode == "pull_hf_cpu":
        assert output_dir, "--output-dir (local_dir) required"
        res = pull_hf_cpu.remote(local_dir=output_dir, hf_branch=hf_branch)
    elif mode == "push_hf_cpu":
        res = push_hf_cpu.remote(
            source_dir=model_path or output_dir,
            hf_repo_id=base_model if "/" in base_model and "gemma-4-26B-A4B-it" not in base_model else "hackhalogemmabio/gemma-4-26b-a4b-bio-halo",
            hf_branch=hf_branch,
            commit_message=commit_message,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")
    print(json.dumps(res, indent=2))
