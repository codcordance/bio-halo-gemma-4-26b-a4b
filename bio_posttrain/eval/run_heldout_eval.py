#!/usr/bin/env python3
"""Single-command, 3-seed held-out evaluation runner for Halo ft-gemma bio-posttrain.

Runs strictly on the reserved held-out evaluation ranges (`bio_posttrain/eval/heldout_manifest.py`)
with a mandatory zero-contamination preflight check before any rollout executes.

Backends:
  - `local`:    Token-free, zero-install runner suitable for the Halo 1.3.0 Docker rerun environment.
                Evaluates the local-runnable BioLab held-out tasks (isolated tempdir `run_shell`
                sandbox + deterministic verifiers) against any OpenAI-compatible vLLM/SGLang server
                (`--base-url http://localhost:8000/v1`) across 3 sampling seeds (`--seeds 42,43,44`).
  - `modal`:    Full 4-suite team evaluation (`biolab`, `molbio`, `retrogen`, `chemopt`) via Modal
                against `--base-url` (vLLM endpoint), using the reserved held-out offsets with
                `n_rollouts=len(seeds)` (default 3).
  - `selftest`: Zero-GPU, zero-API deterministic verification that every local held-out task
                generates valid workspace files, finite ground truth, and passes grading.

All outputs are written outside the repository tree (`--output-dir`, default `/tmp/halo-bio-eval`).
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import importlib
import json
import math
import os
from pathlib import Path
import re
import signal
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parents[1]
BIOLAB_DIR = REPO_ROOT / "bio_posttrain" / "envs" / "biolab"

sys.path.insert(0, str(EVAL_DIR))
from heldout_manifest import (  # noqa: E402
    DEFAULT_EVAL_SEEDS,
    HeldOutTaskSpec,
    build_heldout_manifest,
    verify_zero_contamination,
)

SYSTEM_PROMPT = (
    "You are an expert computational biologist and bioinformatician. "
    "You have access to a bash shell (`run_shell`) inside a workspace containing biological data files and study notes. "
    "Always explore the directory structure and read any README/protocol/documentation files before running analysis. "
    "Write clean Python/R/bash scripts via `run_shell` to inspect data formats, apply required QC/normalization/modeling, "
    "verify edge cases, and call `submit_answer` with ONLY the concise final answer. Never guess or fabricate outputs."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a bash command inside the task working directory. Returns exit code, stdout, and stderr.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "Bash command to run."}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_answer",
            "description": "Submit your final concise answer and finish the task.",
            "parameters": {
                "type": "object",
                "properties": {"answer": {"type": "string", "description": "Concise final answer only."}},
                "required": ["answer"],
            },
        },
    },
]


def load_local_biolab_registry() -> dict[str, Any]:
    """Import all BioLab generator modules available in the current Python environment."""
    if str(BIOLAB_DIR) not in sys.path:
        sys.path.insert(0, str(BIOLAB_DIR))
    registry: dict[str, Any] = {}
    candidates = [
        ("biolab_remy_v5", "REMY_V5_GENERATORS"),
        ("biolab_remy_v6", "REMY_V6_GENERATORS"),
        ("biolab_remy_v7", "REMY_V7_GENERATORS"),
        ("biolab_hard_v2", "HARD_V2_GENERATORS"),
        ("biolab_hard_v3", "HARD_V3_GENERATORS"),
        ("biolab_open_v4", "OPEN_V4_GENERATORS"),
    ]
    for mod_name, attr_name in candidates:
        try:
            mod = importlib.import_module(mod_name)
            registry.update(getattr(mod, attr_name))
        except Exception:
            continue
    return registry


def grade_deterministic(predicted: str, ideal: str, eval_mode: str) -> tuple[int, str]:
    """Exact deterministic grader matching `bio_posttrain/envs/biolab/run_biolab_broad_modal.py`."""
    if not predicted or not predicted.strip():
        return 0, "empty"
    pred = predicted.strip()
    if eval_mode == "range_verifier":
        try:
            lo, hi = ast.literal_eval(ideal)
            cleaned = pred.replace(",", "").replace("%", "").strip()
            nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", cleaned)
            if nums:
                val = float(nums[-1])
                if float(lo) <= val <= float(hi):
                    return 1, "range_exact"
                return 0, f"range_miss({val})"
        except Exception as exc:
            return 0, f"range_parse_err({exc})"
        return 0, "range_no_num"

    ct = re.sub(r"[^a-zA-Z0-9_:]", "", ideal).lower()
    cp = re.sub(r"[^a-zA-Z0-9_:]", "", pred).lower()
    if cp == ct:
        return 1, "str_exact"
    if ct.isdigit():
        nums = re.findall(r"\b\d+\b", pred)
        if len(nums) == 1 and nums[0] == ct:
            return 1, "int_exact"
    return 0, "str_miss"


def chat_completion(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    seed: int,
    reasoning_effort: str,
) -> dict[str, Any]:
    """Call an OpenAI-compatible chat completions endpoint with deterministic seed."""
    is_openai = "api.openai.com" in base_url
    is_mistral = "api.mistral.ai" in base_url
    clean_msgs = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages] if (is_openai or is_mistral) else messages
    payload: dict[str, Any] = {
        "model": model,
        "messages": clean_msgs,
        "tools": tools,
        ("max_completion_tokens" if is_openai else "max_tokens"): max_tokens,
        ("random_seed" if is_mistral else "seed"): seed,
    }
    if is_openai:
        eff = "none" if reasoning_effort in ("off", "none", "") else reasoning_effort
        if tools and eff != "none":
            from bio_posttrain.eval.openai_responses_compat import responses_chat_completion
            return responses_chat_completion(base_url, api_key, model, clean_msgs, tools, max_tokens, eff)
        payload["reasoning_effort"] = eff
        if eff == "none":
            payload["temperature"] = temperature
    elif is_mistral:
        payload["temperature"] = temperature
        eff = "none" if reasoning_effort in ("off", "none") else reasoning_effort
        if eff:
            payload["reasoning_effort"] = eff
    else:
        payload["temperature"] = temperature
        if reasoning_effort and "openrouter.ai" in base_url:
            payload["reasoning"] = {"effort": reasoning_effort}
        elif reasoning_effort == "off":
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
            payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": reasoning_effort}

    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_err = ""
    for attempt in range(4):
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions", data=data, headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            if body.get("choices"):
                msg = body["choices"][0].get("message") or {}
                if isinstance(msg.get("content"), list):
                    msg["content"] = "".join(b.get("text", "") for b in msg["content"] if isinstance(b, dict) and b.get("type") == "text")
                return body
            last_err = f"empty choices: {str(body)[:200]}"
        except urllib.error.HTTPError as exc:
            err_txt = exc.read().decode("utf-8", errors="replace")[:300]
            last_err = f"HTTP {exc.code}: {err_txt}"
            if exc.code in (429, 500, 502, 503, 504, 529):
                time.sleep(min(15, 2 ** (attempt + 1)))
                continue
            raise RuntimeError(last_err) from exc
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(last_err)


def run_shell_sandbox(command: str, cwd: Path, timeout_sec: int = 45) -> str:
    """Execute one bash command inside the task's isolated temporary workspace (process-group isolated)."""
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": str(cwd),
        "TMPDIR": str(cwd),
        "PYTHONUNBUFFERED": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    # Cap per-command virtual memory (default 1.8 GiB) so a runaway matrix allocation
    # raises MemoryError inside the sandbox instead of triggering host OOM-killer.
    mem_limit_kb = int(os.environ.get("HALO_EVAL_MEM_LIMIT_KB", "1843200"))
    guarded_cmd = f"ulimit -v {mem_limit_kb} 2>/dev/null || true\n{command}"
    proc = subprocess.Popen(
        ["bash", "-lc", guarded_cmd],
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        out = f"exit_code={proc.returncode}\n"
        if stdout:
            out += f"stdout:\n{stdout[:6000]}\n"
        if stderr:
            out += f"stderr:\n{stderr[:2000]}\n"
        return out
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()
        return f"exit_code=124\nstderr:\nCommand timed out after {timeout_sec}s.\n"


def evaluate_one_local_task(
    spec: HeldOutTaskSpec,
    gen_fn: Any,
    seed: int,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    max_turns: int,
    reasoning_effort: str,
) -> dict[str, Any]:
    """Run one multi-turn BioLab held-out episode locally in an isolated tempdir."""
    t0 = time.monotonic()
    workdir = Path(tempfile.mkdtemp(prefix=f"halo_eval_{spec.family}_"))
    try:
        meta = gen_fn(seed=spec.index, difficulty=spec.difficulty, out_dir=workdir)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Research Question:\n{meta['question']}"},
        ]
        submitted_answer: str | None = None
        shell_calls = 0
        turns = 0
        error: str | None = None

        for turn in range(max_turns):
            turns = turn + 1
            try:
                resp = chat_completion(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    messages=messages,
                    tools=TOOLS,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    seed=seed * 1000 + turn,
                    reasoning_effort=reasoning_effort,
                )
            except Exception as exc:
                error = str(exc)
                break

            msg = resp["choices"][0]["message"]
            tool_calls = msg.get("tool_calls") or []
            assistant_entry: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
            if msg.get("reasoning_content"):
                assistant_entry["reasoning_content"] = msg["reasoning_content"]
            if tool_calls:
                assistant_entry["tool_calls"] = tool_calls
            messages.append(assistant_entry)

            if not tool_calls:
                submitted_answer = (msg.get("content") or "").strip()
                break

            done = False
            for tc in tool_calls:
                fn_name = (tc.get("function") or {}).get("name", "")
                raw_args = (tc.get("function") or {}).get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    parsed_args = {}

                if fn_name == "run_shell":
                    shell_calls += 1
                    result_txt = run_shell_sandbox(str(parsed_args.get("command", "")), workdir)
                elif fn_name == "submit_answer":
                    submitted_answer = str(parsed_args.get("answer", "")).strip()
                    result_txt = "Answer recorded."
                    done = True
                else:
                    result_txt = f"Unknown tool: {fn_name}"

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"call_{turn}"),
                        "name": fn_name,
                        "content": result_txt,
                    }
                )
            if done:
                break

        grade, reason = grade_deterministic(submitted_answer or "", str(meta["ideal"]), str(meta["eval_mode"]))
        return {
            "task_id": spec.task_id,
            "suite": spec.suite,
            "family": spec.family,
            "difficulty": spec.difficulty,
            "seed": seed,
            "grade": grade,
            "reason": reason,
            "predicted": submitted_answer,
            "ideal": str(meta["ideal"]),
            "turns": turns,
            "shell_calls": shell_calls,
            "elapsed_sec": round(time.monotonic() - t0, 2),
            "error": error,
        }
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def run_selftest(specs: list[HeldOutTaskSpec], registry: dict[str, Any]) -> dict[str, Any]:
    """Deterministic zero-API verification of all local held-out tasks."""
    checked = []
    errors = []
    for spec in specs:
        if not spec.local_runnable or spec.family not in registry:
            continue
        workdir = Path(tempfile.mkdtemp(prefix=f"halo_selftest_{spec.family}_"))
        try:
            meta = registry[spec.family](seed=spec.index, difficulty=spec.difficulty, out_dir=workdir)
            n_files = sum(1 for p in workdir.rglob("*") if p.is_file())
            exact_val = meta["exact_value"]
            if isinstance(exact_val, float) and not math.isfinite(exact_val):
                raise ValueError(f"Non-finite exact_value: {exact_val}")
            grade, reason = grade_deterministic(str(exact_val), str(meta["ideal"]), str(meta["eval_mode"]))
            if grade != 1:
                raise ValueError(f"Exact reference value failed grader: {reason}")
            checked.append(
                {
                    "task_id": spec.task_id,
                    "family": spec.family,
                    "n_files": n_files,
                    "eval_mode": meta["eval_mode"],
                    "grade": grade,
                }
            )
        except Exception as exc:
            errors.append({"task_id": spec.task_id, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    return {"ok": len(errors) == 0 and len(checked) > 0, "checked": len(checked), "errors": errors}


def summarize_results(
    rows: list[dict[str, Any]],
    seeds: list[int],
    model: str,
    backend: str,
    conditions: str,
) -> dict[str, Any]:
    """Aggregate per-seed, per-suite, and per-family pass rates across the 3 seeds."""
    by_seed: dict[int, list[int]] = defaultdict(list)
    by_suite_seed: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    by_family_seed: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))

    for r in rows:
        s = int(r["seed"])
        g = int(r["grade"])
        by_seed[s].append(g)
        by_suite_seed[r["suite"]][s].append(g)
        by_family_seed[r["family"]][s].append(g)

    seed_rates = {str(s): round(100.0 * sum(vals) / max(1, len(vals)), 4) for s, vals in sorted(by_seed.items())}
    rate_list = list(seed_rates.values())
    mean_rate = round(statistics.mean(rate_list), 4) if rate_list else 0.0
    std_rate = round(statistics.stdev(rate_list), 4) if len(rate_list) > 1 else 0.0

    suite_summary: dict[str, Any] = {}
    for suite, s_map in sorted(by_suite_seed.items()):
        s_rates = [100.0 * sum(v) / max(1, len(v)) for _, v in sorted(s_map.items())]
        suite_summary[suite] = {
            "mean_pct": round(statistics.mean(s_rates), 4),
            "std_pct": round(statistics.stdev(s_rates), 4) if len(s_rates) > 1 else 0.0,
            "tasks_per_seed": len(next(iter(s_map.values()))) if s_map else 0,
        }

    family_summary: dict[str, Any] = {}
    for fam, s_map in sorted(by_family_seed.items()):
        s_rates = [100.0 * sum(v) / max(1, len(v)) for _, v in sorted(s_map.items())]
        family_summary[fam] = {
            "mean_pct": round(statistics.mean(s_rates), 4),
            "std_pct": round(statistics.stdev(s_rates), 4) if len(s_rates) > 1 else 0.0,
        }

    return {
        "model": model,
        "backend": backend,
        "metric": "held-out task pass rate",
        "unit": "%",
        "seeds": seeds,
        "repeats": len(seeds),
        "conditions": conditions,
        "overall_mean_pct": mean_rate,
        "overall_std_pct": std_rate,
        "per_seed_pct": seed_rates,
        "by_suite": suite_summary,
        "by_family": family_summary,
        "total_episodes": len(rows),
        "total_errors": sum(1 for r in rows if r.get("error")),
    }


def run_modal_backend(args: argparse.Namespace, seeds: list[int], output_dir: Path) -> None:
    """Print and optionally execute the 4-suite Modal held-out evaluation commands (n_rollouts=len(seeds))."""
    n_rollouts = len(seeds)
    tag = f"eval_only_{re.sub(r'[^a-zA-Z0-9_]+', '_', args.model)[:28]}"
    commands = [
        # BioLab (18 tasks: seeds 90000..90017 — exact match to heldout_manifest.py)
        [
            "modal", "run", "bio_posttrain/envs/biolab/run_biolab_broad_modal.py",
            "--mode", "run", "--provider", args.base_url, "--model", args.model,
            "--families", "remy_v5_flow_audit,remy_v5_methyl_audit,remy_v7_scrna_de_audit",
            "--difficulties", "3", "--seeds-per-cell", "4", "--seed-offset", "90000",
            "--n-rollouts", str(n_rollouts), "--temperature", str(args.temperature),
            "--max-turns", str(args.max_turns), "--reasoning-effort", args.reasoning_effort,
            "--tag", f"{tag}_biolab_d3a",
        ],
        [
            "modal", "run", "bio_posttrain/envs/biolab/run_biolab_broad_modal.py",
            "--mode", "run", "--provider", args.base_url, "--model", args.model,
            "--families", "remy_v6_paired_splicing",
            "--difficulties", "3", "--seeds-per-cell", "3", "--seed-offset", "90012",
            "--n-rollouts", str(n_rollouts), "--temperature", str(args.temperature),
            "--max-turns", str(args.max_turns), "--reasoning-effort", args.reasoning_effort,
            "--tag", f"{tag}_biolab_d3b",
        ],
        [
            "modal", "run", "bio_posttrain/envs/biolab/run_biolab_broad_modal.py",
            "--mode", "run", "--provider", args.base_url, "--model", args.model,
            "--families", "remy_v6_hic_audit",
            "--difficulties", "2", "--seeds-per-cell", "3", "--seed-offset", "90015",
            "--n-rollouts", str(n_rollouts), "--temperature", str(args.temperature),
            "--max-turns", str(args.max_turns), "--reasoning-effort", args.reasoning_effort,
            "--tag", f"{tag}_biolab_d2",
        ],
        # MolBio (18 tasks: seeds 91000..91017 — exact match to heldout_manifest.py)
        [
            "modal", "run", "bio_posttrain/envs/molbio/molbio_design_v2_modal.py",
            "--mode", "run", "--provider", args.base_url, "--model", args.model,
            "--envs", "multiplex_pcr_remy_v5,codon_optimization_cloning",
            "--difficulties", "3", "--seeds-per-cell", "3", "--seed-offset", "91000",
            "--n-rollouts", str(n_rollouts), "--temperature", str(args.temperature),
            "--max-turns", str(args.max_turns), "--reasoning-effort", args.reasoning_effort,
            "--tag", f"{tag}_molbio_d3",
        ],
        [
            "modal", "run", "bio_posttrain/envs/molbio/molbio_design_v2_modal.py",
            "--mode", "run", "--provider", args.base_url, "--model", args.model,
            "--envs", "gibson_four_fragment_remy_v3,gibson_overhang_design",
            "--difficulties", "2", "--seeds-per-cell", "3", "--seed-offset", "91006",
            "--n-rollouts", str(n_rollouts), "--temperature", str(args.temperature),
            "--max-turns", str(args.max_turns), "--reasoning-effort", args.reasoning_effort,
            "--tag", f"{tag}_molbio_d2",
        ],
        [
            "modal", "run", "bio_posttrain/envs/molbio/molbio_design_v2_modal.py",
            "--mode", "run", "--provider", args.base_url, "--model", args.model,
            "--envs", "amp_peptide_design,crispr_grna_hdr_design",
            "--difficulties", "1", "--seeds-per-cell", "3", "--seed-offset", "91012",
            "--n-rollouts", str(n_rollouts), "--temperature", str(args.temperature),
            "--max-turns", str(args.max_turns), "--reasoning-effort", args.reasoning_effort,
            "--tag", f"{tag}_molbio_d1",
        ],
        # RetroGen (18 tasks: task_offset 180..197 — exact match to heldout_manifest.py)
        [
            "modal", "run", "bio_posttrain/envs/retrogen/retrogen_modal.py",
            "--mode", "run", "--provider", args.base_url, "--model", args.model,
            "--envs", "retro_green_constrained",
            "--difficulties", "3", "--tasks-per-cell", "4", "--task-offset", "180",
            "--n-rollouts", str(n_rollouts), "--temperature", str(args.temperature),
            "--max-turns", str(args.max_turns), "--reasoning-effort", args.reasoning_effort,
            "--tag", f"{tag}_retrogen_green",
        ],
        [
            "modal", "run", "bio_posttrain/envs/retrogen/retrogen_ludo_hardened.py",
            "--mode", "run", "--provider", args.base_url, "--model", args.model,
            "--envs", "retro_partner_blind_hard",
            "--difficulties", "3", "--tasks-per-cell", "4", "--task-offset", "184",
            "--n-rollouts", str(n_rollouts), "--temperature", str(args.temperature),
            "--max-turns", str(args.max_turns), "--reasoning-effort", args.reasoning_effort,
            "--tag", f"{tag}_retrogen_partner_hard",
        ],
        [
            "modal", "run", "bio_posttrain/envs/retrogen/retrogen_ludo_hardened.py",
            "--mode", "run", "--provider", args.base_url, "--model", args.model,
            "--envs", "retro_green_multi_excl_hard",
            "--difficulties", "1", "--tasks-per-cell", "4", "--task-offset", "188",
            "--n-rollouts", str(n_rollouts), "--temperature", str(args.temperature),
            "--max-turns", str(args.max_turns), "--reasoning-effort", args.reasoning_effort,
            "--tag", f"{tag}_retrogen_d1",
        ],
        [
            "modal", "run", "bio_posttrain/envs/retrogen/retrogen_modal.py",
            "--mode", "run", "--provider", args.base_url, "--model", args.model,
            "--envs", "retro_reagent_partner",
            "--difficulties", "3", "--tasks-per-cell", "3", "--task-offset", "192",
            "--n-rollouts", str(n_rollouts), "--temperature", str(args.temperature),
            "--max-turns", str(args.max_turns), "--reasoning-effort", args.reasoning_effort,
            "--tag", f"{tag}_retrogen_d3b",
        ],
        [
            "modal", "run", "bio_posttrain/envs/retrogen/retrogen_modal.py",
            "--mode", "run", "--provider", args.base_url, "--model", args.model,
            "--envs", "retro_route_repair",
            "--difficulties", "2", "--tasks-per-cell", "3", "--task-offset", "195",
            "--n-rollouts", str(n_rollouts), "--temperature", str(args.temperature),
            "--max-turns", str(args.max_turns), "--reasoning-effort", args.reasoning_effort,
            "--tag", f"{tag}_retrogen_d2",
        ],
        # ChemOpt (18 tasks: pool_version=v3, lead_offset=110..167 — strictly Brad's 3 Oracle-B-validated families)
        [
            "modal", "run", "bio_posttrain/envs/chemopt/chemopt_molformer_v2_modal.py",
            "--mode", "run", "--provider", args.base_url, "--model", args.model,
            "--envs", "detox_ames_cyp3a4,leadopt_herg_sol,metab_shield_scaffoldhop",
            "--difficulties", "2,3", "--leads-per-cell", "3", "--lead-offset", "110", "--lead-window", "58",
            "--pool-version", "v3", "--concurrency", "6",
            "--n-rollouts", str(n_rollouts), "--temperature", str(args.temperature),
            "--max-turns", "14", "--reasoning-effort", args.reasoning_effort,
            "--tag", f"{tag}_chemopt_v3",
        ],
    ]
    plan_path = output_dir / "modal_eval_commands.json"
    plan_path.write_text(json.dumps(commands, indent=2), encoding="utf-8")
    for cmd in commands:
        print("Running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def _default_base_url() -> str:
    raw = os.environ.get("VLLM_SERVER_URL", "").strip()
    if not raw:
        return "http://127.0.0.1:8000/v1"
    raw = raw.rstrip("/")
    return raw if raw.endswith("/v1") else f"{raw}/v1"


def main() -> None:
    parser = argparse.ArgumentParser(description="1-command, 3-seed held-out evaluation runner (Halo ft-gemma).")
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it", help="Model name or HF/served ID.")
    parser.add_argument("--base-url", default=_default_base_url(), help="OpenAI-compatible vLLM/SGLang base URL (honors VLLM_SERVER_URL).")
    parser.add_argument("--api-key-env", default="", help="Optional env var name for API key (empty for local vLLM).")
    parser.add_argument("--backend", choices=["local", "modal", "selftest"], default="local", help="Execution backend.")
    parser.add_argument(
        "--seeds",
        default=",".join(str(s) for s in DEFAULT_EVAL_SEEDS),
        help="Comma-separated evaluation seeds (default: 42,43,44).",
    )
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature.")
    parser.add_argument("--max-tokens", type=int, default=8192, help="Max tokens per turn.")
    parser.add_argument("--max-turns", type=int, default=20, help="Max interaction turns per episode.")
    parser.add_argument("--reasoning-effort", default="low", help="Gemma 4 reasoning effort level.")
    parser.add_argument("--concurrency", type=int, default=6, help="Parallel local evaluation workers.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/tmp/halo-bio-eval"),
        help="Output directory OUTSIDE the repository tree.",
    )
    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    if len(seeds) < 3 and args.backend != "selftest":
        print(f"WARNING: Competition requires at least 3 seeds (got {seeds}).", file=sys.stderr)

    # Mandatory zero-contamination preflight before any evaluation runs.
    specs = build_heldout_manifest()
    audit = verify_zero_contamination(specs)
    if not audit["ok"]:
        print("CONTAMINATION AUDIT FAILED:", json.dumps(audit, indent=2), file=sys.stderr)
        sys.exit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "contamination_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    if args.backend == "selftest":
        registry = load_local_biolab_registry()
        res = run_selftest(specs, registry)
        print(json.dumps({"audit": audit, "selftest": res}, indent=2))
        if not res["ok"]:
            sys.exit(1)
        return

    if args.backend == "modal":
        run_modal_backend(args, seeds, args.output_dir)
        return

    # Local token-free backend (BioLab held-out tasks against local vLLM/SGLang).
    registry = load_local_biolab_registry()
    local_specs = [s for s in specs if s.local_runnable and s.family in registry]
    if not local_specs:
        print("No local-runnable held-out tasks loaded from BioLab registry.", file=sys.stderr)
        sys.exit(1)

    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    jobs = [(spec, seed) for seed in seeds for spec in local_specs]
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futs = [
            pool.submit(
                evaluate_one_local_task,
                spec,
                registry[spec.family],
                seed,
                args.base_url,
                api_key,
                args.model,
                args.temperature,
                args.max_tokens,
                args.max_turns,
                args.reasoning_effort,
            )
            for spec, seed in jobs
        ]
        for fut in as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda r: (r["seed"], r["task_id"]))
    episodes_path = args.output_dir / "eval_episodes.jsonl"
    with episodes_path.open("w", encoding="utf-8") as fh:
        for row in results:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    conditions = (
        f"backend=local, tasks={len(local_specs)}, seeds={seeds}, "
        f"temp={args.temperature}, max_turns={args.max_turns}, reasoning_effort={args.reasoning_effort}"
    )
    summary = summarize_results(results, seeds, args.model, args.backend, conditions)
    summary_path = args.output_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
