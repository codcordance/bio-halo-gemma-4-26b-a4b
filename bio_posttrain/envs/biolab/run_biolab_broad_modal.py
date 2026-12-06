"""
Unified Modal Runner & Calibrator for ALL 24 BioLab-Broad-RL domains:
  - 6 core BixSkill domains (`bix_skill_gen.py`)
  - 12 broad multi-subtask bioinformatics domains (`biolab_broad_part1.py`, `biolab_broad_part2.py`)
  - 6 BixBench-authentic hard multi-file research capsules (`biolab_hard_capsules.py`)

Features:
  - Reuses the cached amd64 bioinfo Modal image layers (0 rebuild wait!)
  - Runs `n_rollouts` (default 8) in parallel per task container
  - Supports OpenRouter (on-policy Gemma 4 26B-A4B) and Nebius Token Factory (DeepSeek-V4-Pro, Qwen3.8-27B, GLM-5.4)
  - Saves full trajectories, summary calibration stats, AND Halo-ready SFT JSONL (with reasoning_content + parsed tool_calls)
  - Supports `--selftest` to validate all 24 generators across multiple seeds & difficulties in seconds!
"""

import ast
import importlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

CPU_CORES = 2.0
MEM_MIB = 4096
MODAL_COST_PER_SEC = CPU_CORES * 0.0000131 + (MEM_MIB / 1024.0) * 0.00000222

app = modal.App("biolab-broad-rl-factory")

BASE = str(Path(__file__).resolve().parents[1])

# EXACT same base layers as bixbench & bix-skill-rl-calibrator -> instant cache hit!
biolab_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "bash", "curl", "wget", "unzip", "jq", "gawk",
        "samtools", "bedtools", "bcftools", "ncbi-blast+", "seqtk", "mafft", "hmmer",
        "r-base", "r-cran-dplyr", "r-cran-tidyr", "r-cran-ggplot2", "r-cran-survival", "r-cran-lme4",
        "r-bioc-deseq2", "r-bioc-edger", "r-bioc-limma",
    )
    .pip_install(
        "numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "biopython", "pysam",
        "scanpy", "anndata", "pydeseq2", "gseapy", "lifelines", "matplotlib", "seaborn",
        "openpyxl", "xlrd", "h5py", "pillow", "scikit-image", "networkx", "mygene", "requests",
    )
    .pip_install("phykit", "dendropy")
    .add_local_file(f"{BASE}/biolab/bix_skill_gen.py", remote_path="/root/bix_skill_gen.py")
    .add_local_file(f"{BASE}/biolab/biolab_broad_part1.py", remote_path="/root/biolab_broad_part1.py")
    .add_local_file(f"{BASE}/biolab/biolab_broad_part2.py", remote_path="/root/biolab_broad_part2.py")
    .add_local_file(f"{BASE}/biolab/biolab_hard_capsules.py", remote_path="/root/biolab_hard_capsules.py")
    .add_local_file(f"{BASE}/biolab/biolab_hard_v2.py", remote_path="/root/biolab_hard_v2.py")
    .add_local_file(f"{BASE}/biolab/biolab_hard_v3.py", remote_path="/root/biolab_hard_v3.py")
    .add_local_file(f"{BASE}/biolab/biolab_open_v4.py", remote_path="/root/biolab_open_v4.py")
    .add_local_file(f"{BASE}/biolab/biolab_remy_v5.py", remote_path="/root/biolab_remy_v5.py")
    .add_local_file(f"{BASE}/biolab/biolab_remy_v6.py", remote_path="/root/biolab_remy_v6.py")
    .add_local_file(f"{BASE}/biolab/biolab_remy_v7.py", remote_path="/root/biolab_remy_v7.py")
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


def _get_registry():
    sys.path.insert(0, "/root")
    from bix_skill_gen import GENERATORS as CORE_GEN
    from biolab_broad_part1 import PART1_GENERATORS
    from biolab_broad_part2 import PART2_GENERATORS
    from biolab_hard_capsules import HARD_CAPSULE_GENERATORS
    from biolab_hard_v2 import HARD_V2_GENERATORS
    from biolab_hard_v3 import HARD_V3_GENERATORS
    from biolab_open_v4 import OPEN_V4_GENERATORS
    reg = {}
    reg.update(CORE_GEN)
    reg.update(PART1_GENERATORS)
    reg.update(PART2_GENERATORS)
    reg.update(HARD_CAPSULE_GENERATORS)
    reg.update(HARD_V2_GENERATORS)
    reg.update(HARD_V3_GENERATORS)
    reg.update(OPEN_V4_GENERATORS)
    reg.update(importlib.import_module("biolab_remy_v5").REMY_V5_GENERATORS)
    reg.update(importlib.import_module("biolab_remy_v6").REMY_V6_GENERATORS)
    reg.update(importlib.import_module("biolab_remy_v7").REMY_V7_GENERATORS)
    return reg


def _chat_completion(base_url, api_key, model, messages, tools, temperature, max_tokens, reasoning_effort):
    payload = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort and "openrouter.ai" in base_url:
        payload["reasoning"] = {"effort": reasoning_effort}
    elif reasoning_effort and "modal.run" in base_url:
        payload["reasoning_effort"] = reasoning_effort
        payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": reasoning_effort}
    data = json.dumps(payload).encode("utf-8")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_err = None
    for attempt in range(5):
        req = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions", data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                body = json.loads(r.read().decode("utf-8"))
            if body.get("choices"):
                return body
            last_err = f"Empty choices: {str(body)[:200]}"
        except urllib.error.HTTPError as e:
            err_txt = e.read().decode("utf-8", errors="replace")[:300]
            last_err = f"HTTP {e.code}: {err_txt}"
            if e.code in (429, 500, 502, 503, 504, 529):
                time.sleep(min(15, 2 ** (attempt + 1)))
                continue
            raise RuntimeError(last_err)
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(last_err)


def _grade_deterministic(predicted: str, ideal: str, eval_mode: str) -> tuple[int, str]:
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
        except Exception as e:
            return 0, f"range_parse_err({e})"
        return 0, "range_no_num"
    else:
        ct = re.sub(r"[^a-zA-Z0-9_:]", "", ideal).lower()
        cp = re.sub(r"[^a-zA-Z0-9_:]", "", pred).lower()
        if cp == ct:
            return 1, "str_exact"
        if ct.isdigit():
            nums = re.findall(r"\b\d+\b", pred)
            if len(nums) == 1 and nums[0] == ct:
                return 1, "int_exact"
        return 0, "str_miss"


def _compute_shaped_reward(correct: int, shell_calls: int, submitted: bool, turns: int, max_turns: int) -> float:
    """Non-overlapping reward bands: [0, 0.2] fail, [0.7, 1.0] pass."""
    if correct:
        eff = max(0.0, 1.0 - (turns - 1) / max(1, max_turns))
        return round(0.70 + 0.30 * eff, 4)
    partial = (0.10 if shell_calls > 0 else 0.0) + (0.10 if submitted else 0.0)
    return round(partial, 4)


@app.function(image=biolab_image, cpu=2.0, memory=4096, timeout=300)
def selftest_all_generators() -> dict:
    sys.path.insert(0, "/root")
    importlib.import_module("biolab_remy_v5").selftest()
    importlib.import_module("biolab_remy_v6").selftest()
    importlib.import_module("biolab_remy_v7").selftest(n_seeds=6)
    reg = _get_registry()
    results = {}
    for fam, fn in reg.items():
        fam_ok = True
        samples = []
        for diff in [1, 2, 3]:
            for s in [25001, 25002, 25003]:
                d = Path(f"/tmp/st_{fam}_d{diff}_s{s}")
                if d.exists():
                    shutil.rmtree(d)
                try:
                    meta = fn(seed=s, difficulty=diff, out_dir=d)
                    n_files = sum(1 for p in d.rglob("*") if p.is_file())
                    val = meta["exact_value"]
                    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                        raise ValueError(f"Non-finite exact_value: {val}")
                    samples.append({"d": diff, "s": s, "n_files": n_files, "ideal": meta["ideal"], "mode": meta["eval_mode"]})
                except Exception as e:
                    fam_ok = False
                    samples.append({"d": diff, "s": s, "error": f"{type(e).__name__}: {e}"})
                finally:
                    shutil.rmtree(d, ignore_errors=True)
        results[fam] = {"ok": fam_ok, "n_checked": len(samples), "sample0": samples[0], "errors": [x for x in samples if "error" in x]}
    return results


@app.function(image=biolab_image, cpu=2.0, memory=4096, timeout=600)
def generate_task_pool_chunk(specs: list[tuple[str, int, int]]) -> list[dict]:
    """Generate deterministic RL task manifests (question + ideal + file listing) in bulk for RL training."""
    reg = _get_registry()
    out = []
    for fam, diff, seed in specs:
        d = Path(f"/tmp/pool_{fam}_d{diff}_s{seed}")
        if d.exists():
            shutil.rmtree(d)
        meta = reg[fam](seed=seed, difficulty=diff, out_dir=d)
        files = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())
        shutil.rmtree(d, ignore_errors=True)
        out.append({
            "task_id": f"{fam}_d{diff}_s{seed}",
            "env_suite": "biolab_broad",
            "family": fam,
            "difficulty": diff,
            "seed": seed,
            "question": meta["question"],
            "ideal": meta["ideal"],
            "exact_value": meta["exact_value"],
            "eval_mode": meta["eval_mode"],
            "workspace_files": files,
        })
    return out


@app.function(image=biolab_image, cpu=CPU_CORES, memory=MEM_MIB, timeout=900, scaledown_window=15)
def run_biolab_task(
    family: str,
    difficulty: int,
    seed: int,
    n_rollouts: int,
    provider: str,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float = 0.7,
    max_turns: int = 12,
    reasoning_effort: str = "low",
    max_tokens: int = 4096,
) -> dict:
    import concurrent.futures

    reg = _get_registry()
    t0 = time.time()
    os.chmod("/root", 0o700)
    task_id = f"{family}_d{difficulty}_s{seed}"
    base_dir = Path(tempfile.mkdtemp(prefix=f"biolab_base_{task_id}_"))
    meta = reg[family](seed=seed, difficulty=difficulty, out_dir=base_dir)
    base_dir.chmod(0o700)

    def one_rollout(r_idx: int) -> dict:
        r_start = time.time()
        work_parent = Path(tempfile.mkdtemp(prefix=f"biolab_run_{task_id}_r{r_idx}_"))
        work_dir = work_parent / "ws"
        shutil.copytree(base_dir, work_dir)
        tmp_sub = work_dir / ".tmp"
        tmp_sub.mkdir(exist_ok=True)
        tool_uid = 20000 + r_idx
        os.chown(work_parent, tool_uid, tool_uid)
        work_parent.chmod(0o700)
        os.chown(work_dir, tool_uid, tool_uid)
        work_dir.chmod(0o700)
        for path in work_dir.rglob("*"):
            os.chown(path, tool_uid, tool_uid)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Research Question:\n{meta['question']}\n\nInspect all files and documentation in the working directory with `run_shell` and solve this."},
        ]
        halo_messages = list(messages)
        predicted = ""
        finish_reason = "max_turns"
        turns = 0
        shell_calls = 0
        prompt_tokens = completion_tokens = reasoning_tokens = 0
        api_cost = 0.0
        err_msg = None

        try:
            for turn in range(1, max_turns + 1):
                turns = turn
                if turn == max_turns and messages[-1].get("role") != "user":
                    nudge = {"role": "user", "content": "FINAL TURN: Call `submit_answer` right now with your concise final answer."}
                    messages.append(nudge)
                    halo_messages.append(nudge)
                body = _chat_completion(base_url, api_key, model, messages, TOOLS, temperature, max_tokens, reasoning_effort)
                u = body.get("usage", {}) or {}
                prompt_tokens += int(u.get("prompt_tokens") or 0)
                completion_tokens += int(u.get("completion_tokens") or 0)
                r_tok = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or u.get("reasoning_tokens") or 0
                reasoning_tokens += int(r_tok)
                api_cost += float(u.get("cost") or 0.0)

                msg = body["choices"][0]["message"]
                content = msg.get("content") or ""
                reasoning_txt = msg.get("reasoning_content") or msg.get("reasoning") or ""
                tool_calls = msg.get("tool_calls") or []

                api_asst = {"role": "assistant", "content": content}
                if msg.get("reasoning_details"):
                    api_asst["reasoning_details"] = msg["reasoning_details"]
                if tool_calls:
                    api_asst["tool_calls"] = tool_calls
                messages.append(api_asst)

                halo_asst = {"role": "assistant", "content": content}
                if reasoning_txt:
                    halo_asst["reasoning_content"] = reasoning_txt
                if tool_calls:
                    parsed_tcs = []
                    for tc in tool_calls:
                        fn_obj = tc.get("function") or {}
                        raw_a = fn_obj.get("arguments", "{}")
                        try:
                            a_dict = json.loads(raw_a) if isinstance(raw_a, str) else (raw_a or {})
                        except Exception:
                            a_dict = {"_raw": str(raw_a)}
                        parsed_tcs.append({
                            "id": tc.get("id", f"call_{turn}"),
                            "type": "function",
                            "function": {"name": fn_obj.get("name", ""), "arguments": a_dict},
                        })
                    halo_asst["tool_calls"] = parsed_tcs
                halo_messages.append(halo_asst)

                if not tool_calls:
                    m_xml = re.search(r"<answer>\s*(.*?)\s*</answer>", content, re.DOTALL | re.I)
                    if m_xml:
                        predicted = m_xml.group(1).strip()
                        finish_reason = "xml_answer"
                        break
                    if turn == max_turns:
                        predicted = content.strip()[-200:]
                        finish_reason = "prose_final"
                        break
                    if turn < max_turns - 1:
                        nudge = {"role": "user", "content": "Use `run_shell` to analyze the files or call `submit_answer` with your final answer."}
                        messages.append(nudge)
                        halo_messages.append(nudge)
                    continue

                submitted = False
                for tc in tool_calls:
                    tc_id = tc.get("id", f"call_{turn}")
                    fn = (tc.get("function") or {}).get("name", "")
                    raw_a = (tc.get("function") or {}).get("arguments", "{}")
                    try:
                        args = json.loads(raw_a) if isinstance(raw_a, str) else (raw_a or {})
                    except Exception:
                        args = {}
                    if fn == "submit_answer":
                        predicted = str(args.get("answer", "")).strip()
                        finish_reason = "submit_answer"
                        tmsg = {"role": "tool", "tool_call_id": tc_id, "content": "Answer recorded."}
                        messages.append(tmsg)
                        halo_messages.append(tmsg)
                        submitted = True
                        break
                    elif fn == "run_shell":
                        shell_calls += 1
                        cmd = str(args.get("command", ""))
                        try:
                            proc = subprocess.Popen(
                                ["bash", "-c", cmd], cwd=str(work_dir),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                start_new_session=True,
                                user=tool_uid, group=tool_uid, extra_groups=[],
                                env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(work_dir),
                                     "TMPDIR": str(tmp_sub), "LANG": "C.UTF-8", "OPENBLAS_NUM_THREADS": "1"},
                            )
                            try:
                                stdout_s, stderr_s = proc.communicate(timeout=45)
                                out = f"exit_code={proc.returncode}\n"
                                if stdout_s:
                                    out += f"STDOUT:\n{stdout_s}\n"
                                if stderr_s:
                                    out += f"STDERR:\n{stderr_s}\n"
                            except subprocess.TimeoutExpired:
                                try:
                                    os.killpg(proc.pid, signal.SIGKILL)
                                except ProcessLookupError:
                                    pass
                                proc.wait(timeout=5)
                                out = "ERROR: Command timed out after 45s."
                        except Exception as ex:
                            out = f"ERROR: {type(ex).__name__}: {ex}"
                        if len(out) > 6000:
                            out = out[:3000] + "\n...[truncated]...\n" + out[-2500:]
                        tmsg = {"role": "tool", "tool_call_id": tc_id, "content": out}
                        messages.append(tmsg)
                        halo_messages.append(tmsg)
                    else:
                        tmsg = {"role": "tool", "tool_call_id": tc_id, "content": f"Unknown tool: {fn}"}
                        messages.append(tmsg)
                        halo_messages.append(tmsg)
                if submitted:
                    break
        except Exception as e:
            err_msg = f"{type(e).__name__}: {e}"
            finish_reason = "error"

        shutil.rmtree(work_parent, ignore_errors=True)
        grade, gdetail = _grade_deterministic(predicted, meta["ideal"], meta["eval_mode"])
        reward = _compute_shaped_reward(grade, shell_calls, finish_reason == "submit_answer", turns, max_turns)
        return {
            "task_id": task_id,
            "env_suite": "biolab_broad",
            "rollout_idx": r_idx,
            "family": family,
            "difficulty": difficulty,
            "seed": seed,
            "provider": provider,
            "model": model,
            "ideal": meta["ideal"],
            "exact_value": meta["exact_value"],
            "eval_mode": meta["eval_mode"],
            "predicted": predicted,
            "grade": grade,
            "grade_detail": gdetail,
            "reward": reward,
            "finish_reason": finish_reason,
            "turns": turns,
            "shell_calls": shell_calls,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "api_cost": api_cost,
            "elapsed_sec": round(time.time() - r_start, 2),
            "error": err_msg,
            "messages": halo_messages,
            "tools": TOOLS,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, n_rollouts)) as ex:
        rollouts = list(ex.map(one_rollout, range(n_rollouts)))

    shutil.rmtree(base_dir, ignore_errors=True)
    c_sec = round(time.time() - t0, 2)
    n_pass = sum(r["grade"] for r in rollouts)
    pr = n_pass / max(1, len(rollouts))
    return {
        "task_id": task_id,
        "env_suite": "biolab_broad",
        "family": family,
        "difficulty": difficulty,
        "seed": seed,
        "question": meta["question"],
        "ideal": meta["ideal"],
        "exact_value": meta["exact_value"],
        "eval_mode": meta["eval_mode"],
        "n_rollouts": len(rollouts),
        "n_pass": n_pass,
        "pass_rate": round(pr, 4),
        "in_grpo_band": (2 <= n_pass <= 6) if n_rollouts == 8 else (0.15 <= pr <= 0.85),
        "container_sec": c_sec,
        "est_modal_usd": round(c_sec * MODAL_COST_PER_SEC, 5),
        "total_api_cost": round(sum(r["api_cost"] for r in rollouts), 5),
        "rollouts": rollouts,
    }


def _load_env() -> dict[str, str]:
    d = {}
    p = (Path(__file__).resolve().parents[3] / ".env" if (Path(__file__).resolve().parents[3] / ".env").exists() else Path.home() / ".env.bixbench")
    if p.exists():
        for l in p.read_text().splitlines():
            if "=" in l and not l.startswith("#"):
                k, v = l.split("=", 1)
                d[k.strip()] = v.strip()
    return d


@app.local_entrypoint()
def main(
    mode: str = "run",
    provider: str = "openrouter",
    model: str = "google/gemma-4-26b-a4b-it",
    families: str = "capsule_somatic_vcf_bed,capsule_batch_rnaseq,capsule_phylo_clock,capsule_survival_confounded,capsule_amplicon_fastq,capsule_multiomics_integration",
    difficulties: str = "2,3",
    seeds_per_cell: int = 1,
    seed_offset: int = 500,
    n_rollouts: int = 8,
    temperature: float = 0.7,
    max_turns: int = 12,
    reasoning_effort: str = "low",
    max_tokens: int = 4096,
    concurrency: int = 8,
    tag: str = "hard_caps_v1",
):
    out_dir = Path(f"{BASE}/biolab/runs")
    out_dir.mkdir(parents=True, exist_ok=True)

    if mode == "selftest":
        res = selftest_all_generators.remote()
        bad = {k: v for k, v in res.items() if not v["ok"]}
        print(f"SELFTEST: {len(res) - len(bad)}/{len(res)} families PASSED all 9 (d x seed) checks!", flush=True)
        for k, v in res.items():
            st = "OK" if v["ok"] else f"FAIL ({v['errors']})"
            print(f"  {k:32s}: {st} | ex={v['sample0']}", flush=True)
        if bad:
            raise SystemExit(1)
        return

    if mode == "build_pool":
        fam_list = [f.strip() for f in families.split(",") if f.strip()]
        diff_list = [int(x.strip()) for x in difficulties.split(",") if x.strip()]
        specs = []
        for fi, fam in enumerate(fam_list):
            for diff in diff_list:
                for s in range(seeds_per_cell):
                    specs.append((fam, diff, seed_offset + fi * 1000 + diff * 100 + s))
        # Chunk across parallel Modal containers
        chunk_sz = 40
        chunks = [specs[i : i + chunk_sz] for i in range(0, len(specs), chunk_sz)]
        handles = [generate_task_pool_chunk.spawn(c) for c in chunks]
        pool_path = out_dir / f"biolab_task_pool_{tag}.jsonl"
        tot = 0
        with open(pool_path, "w") as fp:
            for h in handles:
                for rec in h.get():
                    fp.write(json.dumps(rec) + "\n")
                    tot += 1
        print(f"Generated {tot} deterministic BioLab RL tasks -> {pool_path}", flush=True)
        return

    env = _load_env()
    if provider == "openrouter":
        base_url = "https://openrouter.ai/api/v1"
        api_key = env["OPENROUTER_API_KEY"]
    elif provider == "nebius":
        base_url = "https://api.tokenfactory.nebius.com/v1"
        api_key = env["NEBIUS_API_KEY"]
    elif provider.startswith("http"):
        base_url = provider.rstrip("/")
        api_key = os.environ.get("MODAL_VLLM_API_KEY") or env["MODAL_VLLM_API_KEY"]
        if not api_key:
            raise ValueError("MODAL_VLLM_API_KEY must be nonempty")
    else:
        raise ValueError(provider)

    fam_list = [f.strip() for f in families.split(",") if f.strip()]
    diff_list = [int(x.strip()) for x in difficulties.split(",") if x.strip()]
    specs = []
    for fi, fam in enumerate(fam_list):
        for diff in diff_list:
            for s in range(seeds_per_cell):
                specs.append((fam, diff, seed_offset + fi * 1000 + diff * 100 + s))

    summary_path = out_dir / f"biolab_{tag}_summary.jsonl"
    traces_path = out_dir / f"biolab_{tag}_trajectories.jsonl"
    sft_path = out_dir / f"biolab_{tag}_winning_sft.jsonl"

    print(
        f"Running BioLab-Broad [{tag}]: {len(specs)} tasks x {n_rollouts} rollouts = {len(specs)*n_rollouts} "
        f"| {provider} {model} eff={reasoning_effort}",
        flush=True,
    )
    tot_modal = tot_api = 0.0
    tot_pass = tot_roll = in_band = win_sft = 0

    for i in range(0, len(specs), concurrency):
        wave = specs[i : i + concurrency]
        handles = [
            (
                sp,
                run_biolab_task.spawn(
                    family=sp[0], difficulty=sp[1], seed=sp[2],
                    n_rollouts=n_rollouts, provider=provider, base_url=base_url, api_key=api_key,
                    model=model, temperature=temperature, max_turns=max_turns,
                    reasoning_effort=reasoning_effort, max_tokens=max_tokens,
                ),
            )
            for sp in wave
        ]
        for sp, h in handles:
            try:
                res = h.get()
            except Exception as e:
                print(f"  [ERR {sp}]: {e}", flush=True)
                continue
            tot_modal += res["est_modal_usd"]
            tot_api += res["total_api_cost"]
            tot_pass += res["n_pass"]
            tot_roll += res["n_rollouts"]
            if res["in_grpo_band"]:
                in_band += 1
            with open(summary_path, "a") as fs:
                fs.write(json.dumps({k: v for k, v in res.items() if k != "rollouts"}) + "\n")
            with open(traces_path, "a") as ft, open(sft_path, "a") as fw:
                for r in res["rollouts"]:
                    ft.write(json.dumps(r) + "\n")
                    if r["grade"] == 1 and r["finish_reason"] == "submit_answer":
                        fw.write(json.dumps({
                            "task_id": r["task_id"],
                            "env_suite": "biolab_broad",
                            "family": r["family"],
                            "difficulty": r["difficulty"],
                            "model": r["model"],
                            "provider": r["provider"],
                            "reward": r["reward"],
                            "turns": r["turns"],
                            "prompt": r["messages"],
                            "tools": r["tools"],
                        }) + "\n")
                        win_sft += 1
            bt = "SWEET_SPOT" if res["in_grpo_band"] else ("TOO_HARD" if res["n_pass"] <= 1 else "TOO_EASY")
            print(
                f"  [{res['task_id']:38s}] pass={res['n_pass']}/{res['n_rollouts']} ({100*res['pass_rate']:5.1f}%) "
                f"[{bt:10s}] t={res['container_sec']:5.1f}s modal=${res['est_modal_usd']:.4f} api=${res['total_api_cost']:.4f}",
                flush=True,
            )

    print(
        f"\n=== DONE BioLab [{tag}]: tasks={len(specs)} | in_4of8_band={in_band}/{len(specs)} | "
        f"rollouts={tot_pass}/{tot_roll} ({100*tot_pass/max(1,tot_roll):.1f}%) | "
        f"winning_sft={win_sft} | Modal=${tot_modal:.4f} | API=${tot_api:.4f} ===",
        flush=True,
    )
