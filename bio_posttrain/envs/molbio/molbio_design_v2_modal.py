"""
MolBio-Design-RL v2: Calibrated Multi-Turn Molecular & Synthetic Biology Design Suite (4 Envs)
Key v2 upgrade from empirical v1 calibration:
  - Gives the agent a real `run_python` Biopython/NumPy/SciPy sandbox (reading `task_data.json`)
    alongside `evaluate_design` (budget=4 strict wet-lab validations) and `submit_design`!
  - Tight biophysical tolerances calibrated so Gemma 4 26B-A4B must write real sequence/biophysics
    search/optimization algorithms (NN Tm + 3'-dimer + off-target scan, CAI + sliding GC + restriction
    site removal, Eisenberg hydrophobic moment + instability index + charge/pI optimization,
    SpCas9 PAM + off-target + synonymous PAM-disrupting HDR donor!).
"""

import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

app = modal.App("molbio-design-rl-v2")

BASE = str(Path(__file__).resolve().parents[1])
CPU_COST_PER_SEC = 2.0 * 0.0000131 + 4.0 * 0.00000222

molbio_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("biopython", "numpy", "scipy")
    .add_local_file(f"{BASE}/molbio/molbio_design_modal.py", remote_path="/root/molbio_core.py")
)

SYSTEM_PROMPT = (
    "You are an expert molecular biologist and synthetic biology engineer. "
    "The task inputs (template DNA, target protein, parent peptide, background off-targets, codon weights) are saved in `task_data.json` in your working directory.\n"
    "Tools:\n"
    "1. `run_python(code)`: execute Python (with `biopython`, `numpy`, `scipy`, `json`, `re`) in the working directory to analyze sequences, compute biophysics, and optimize candidate designs.\n"
    "2. `evaluate_design(design_json)`: run the official wet-lab compliance verifier on a candidate JSON design (STRICT budget = 4 evaluations).\n"
    "3. `submit_design(design_json)`: submit your final verified design JSON.\n"
    "Be disciplined: write clean Python to verify ALL constraints locally before spending `evaluate_design` calls, then submit promptly once `all_pass: true`."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Execute a Python script inside the task working directory containing `task_data.json`. Returns exit_code, stdout, stderr.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Python 3 source code to run."}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "evaluate_design",
            "description": "Validate candidate design_json against all official biophysical/sequence gates (budget: 4 calls).",
            "parameters": {
                "type": "object",
                "properties": {"design_json": {"type": "string", "description": "JSON string with design fields."}},
                "required": ["design_json"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_design",
            "description": "Submit your final verified design_json and finish.",
            "parameters": {
                "type": "object",
                "properties": {"design_json": {"type": "string", "description": "Final JSON string."}},
                "required": ["design_json"],
            },
        },
    },
]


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
    elif reasoning_effort and ("modal.run" in base_url or "localhost" in base_url):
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


@app.function(image=molbio_image, cpu=2.0, memory=4096, timeout=900, scaledown_window=15)
def run_molbio_v2_task(
    env_name: str,
    difficulty: int,
    seed: int,
    n_rollouts: int,
    provider: str,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float = 0.7,
    max_turns: int = 10,
    reasoning_effort: str = "low",
) -> dict:
    import concurrent.futures

    sys.path.insert(0, "/root")
    import molbio_core as mc

    t0 = time.time()
    task = mc._build_task(env_name, difficulty, seed)
    task_id = task["task_id"]
    inspect_payload = {k: v for k, v in task.items() if k != "prompt"}
    if env_name == "codon_optimization_cloning":
        inspect_payload["ecoli_codon_weights"] = mc.ECOLI_CODON_WEIGHTS
        inspect_payload["restriction_sites"] = {k: mc.RESTRICTION_SITES[k] for k in task["forbidden_enzymes"]}
    prompt_v2 = task["prompt"].replace("use `inspect_target`", "read `task_data.json` via `run_python`").replace("Use `inspect_target` and `evaluate_design` (budget 6)", "Read `task_data.json` using `run_python`, validate with `evaluate_design` (budget 4)").replace("Use `inspect_target` (returns E. coli codon weights) and `evaluate_design` (budget 6)", "Read `task_data.json` via `run_python`, validate with `evaluate_design` (budget 4)").replace("inspect via `inspect_target`", "read `task_data.json` via `run_python`")

    def one_rollout(r_idx: int) -> dict:
        r_start = time.time()
        wdir = Path(f"/tmp/mbv2_{task_id}_r{r_idx}")
        if wdir.exists():
            shutil.rmtree(wdir)
        wdir.mkdir(parents=True, exist_ok=True)
        (wdir / "task_data.json").write_text(json.dumps(inspect_payload, indent=2))

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt_v2},
        ]
        halo_messages = list(messages)
        evals_used = 0
        py_calls = 0
        submitted_design = {}
        finish_reason = "max_turns"
        turns = 0
        prompt_tokens = completion_tokens = reasoning_tokens = 0
        api_cost = 0.0
        err_msg = None

        try:
            for turn in range(1, max_turns + 1):
                turns = turn
                if turn == max_turns:
                    nudge = {"role": "user", "content": "FINAL TURN: Call `submit_design` right now with your best design_json."}
                    messages.append(nudge)
                    halo_messages.append(nudge)
                body = _chat_completion(base_url, api_key, model, messages, TOOLS, temperature, 2600, reasoning_effort)
                u = body.get("usage", {}) or {}
                prompt_tokens += int(u.get("prompt_tokens") or 0)
                completion_tokens += int(u.get("completion_tokens") or 0)
                r_tok = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or u.get("reasoning_tokens") or 0
                reasoning_tokens += int(r_tok)
                api_cost += float(u.get("cost") or 0.0)

                msg = body["choices"][0]["message"]
                content = msg.get("content") or ""
                reasoning_txt = msg.get("reasoning_content") or msg.get("reasoning") or ""
                tcs = msg.get("tool_calls") or []

                api_asst = {"role": "assistant", "content": content}
                if msg.get("reasoning_details"):
                    api_asst["reasoning_details"] = msg["reasoning_details"]
                if tcs:
                    api_asst["tool_calls"] = tcs
                messages.append(api_asst)

                halo_asst = {"role": "assistant", "content": content}
                if reasoning_txt:
                    halo_asst["reasoning_content"] = reasoning_txt
                if tcs:
                    parsed = []
                    for tc in tcs:
                        fo = tc.get("function") or {}
                        ra = fo.get("arguments", "{}")
                        try:
                            ad = json.loads(ra) if isinstance(ra, str) else (ra or {})
                        except Exception:
                            ad = {"_raw": str(ra)}
                        parsed.append({"id": tc.get("id", f"c_{turn}"), "type": "function", "function": {"name": fo.get("name", ""), "arguments": ad}})
                    halo_asst["tool_calls"] = parsed
                halo_messages.append(halo_asst)

                if not tcs:
                    if turn == max_turns:
                        finish_reason = "no_submit"
                        break
                    nudge = {"role": "user", "content": "Call `run_python`, `evaluate_design`, or `submit_design`."}
                    messages.append(nudge)
                    halo_messages.append(nudge)
                    continue

                submitted = False
                for tc in tcs:
                    tc_id = tc.get("id", f"c_{turn}")
                    fn = (tc.get("function") or {}).get("name", "")
                    ra = (tc.get("function") or {}).get("arguments", "{}")
                    try:
                        args = json.loads(ra) if isinstance(ra, str) else (ra or {})
                    except Exception:
                        args = {}
                    if fn == "run_python":
                        py_calls += 1
                        code = str(args.get("code", ""))
                        (wdir / "_run.py").write_text(code)
                        try:
                            proc = subprocess.run([sys.executable, "_run.py"], cwd=str(wdir), capture_output=True, text=True, timeout=30)
                            out_txt = f"exit_code={proc.returncode}\n"
                            if proc.stdout:
                                out_txt += f"STDOUT:\n{proc.stdout}\n"
                            if proc.stderr:
                                out_txt += f"STDERR:\n{proc.stderr}\n"
                        except subprocess.TimeoutExpired:
                            out_txt = "ERROR: Python script timed out after 30s."
                        if len(out_txt) > 5000:
                            out_txt = out_txt[:2500] + "\n...[truncated]...\n" + out_txt[-2000:]
                        tmsg = {"role": "tool", "tool_call_id": tc_id, "content": out_txt}
                        messages.append(tmsg)
                        halo_messages.append(tmsg)
                    elif fn == "evaluate_design":
                        if evals_used >= 4:
                            out_obj = {"error": "Evaluation budget (4/4) exhausted. Call submit_design."}
                        else:
                            evals_used += 1
                            dj = args.get("design_json", "{}")
                            try:
                                d_parsed = json.loads(dj) if isinstance(dj, str) else (dj or {})
                                out_obj = mc._evaluate_molbio_design(task, d_parsed)
                                out_obj["evals_remaining"] = 4 - evals_used
                            except Exception as ex:
                                out_obj = {"all_pass": False, "failed_checks": [f"json_err({ex})"], "evals_remaining": 4 - evals_used}
                        tmsg = {"role": "tool", "tool_call_id": tc_id, "content": json.dumps(out_obj)}
                        messages.append(tmsg)
                        halo_messages.append(tmsg)
                    elif fn == "submit_design":
                        dj = args.get("design_json", "{}")
                        try:
                            submitted_design = json.loads(dj) if isinstance(dj, str) else (dj or {})
                        except Exception:
                            submitted_design = {}
                        finish_reason = "submit_design"
                        tmsg = {"role": "tool", "tool_call_id": tc_id, "content": json.dumps({"status": "submitted"})}
                        messages.append(tmsg)
                        halo_messages.append(tmsg)
                        submitted = True
                        break
                    else:
                        tmsg = {"role": "tool", "tool_call_id": tc_id, "content": json.dumps({"error": f"Unknown tool: {fn}"})}
                        messages.append(tmsg)
                        halo_messages.append(tmsg)
                if submitted:
                    break
        except Exception as e:
            err_msg = f"{type(e).__name__}: {e}"
            finish_reason = "error"

        shutil.rmtree(wdir, ignore_errors=True)
        ev = mc._evaluate_molbio_design(task, submitted_design) if finish_reason == "submit_design" else {"all_pass": False, "failed_checks": [finish_reason], "metrics": {}}
        grade = 1 if ev["all_pass"] else 0
        if grade == 1:
            eff = max(0.0, 1.0 - (turns - 1) / max(1, max_turns))
            reward = round(0.70 + 0.30 * eff, 4)
        else:
            n_f = len(ev.get("failed_checks", []))
            reward = round((0.10 if finish_reason == "submit_design" else 0.0) + (0.15 if n_f == 1 else (0.08 if n_f == 2 else 0.0)), 4)

        return {
            "task_id": task_id, "env_suite": "molbio_design_v2", "rollout_idx": r_idx,
            "family": env_name, "difficulty": difficulty, "seed": seed,
            "provider": provider, "model": model, "grade": grade, "reward": reward,
            "failed_checks": ev.get("failed_checks", []), "metrics": ev.get("metrics", {}),
            "submitted_design": submitted_design, "finish_reason": finish_reason,
            "turns": turns, "py_calls": py_calls, "evals_used": evals_used,
            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "reasoning_tokens": reasoning_tokens,
            "api_cost": api_cost, "elapsed_sec": round(time.time() - r_start, 2), "error": err_msg,
            "messages": halo_messages, "tools": TOOLS,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, n_rollouts)) as ex:
        rollouts = list(ex.map(one_rollout, range(n_rollouts)))

    c_sec = round(time.time() - t0, 2)
    n_pass = sum(r["grade"] for r in rollouts)
    pr = n_pass / max(1, len(rollouts))
    return {
        "task_id": task_id, "env_suite": "molbio_design_v2", "family": env_name,
        "difficulty": difficulty, "seed": seed, "n_rollouts": len(rollouts),
        "n_pass": n_pass, "pass_rate": round(pr, 4),
        "in_grpo_band": (2 <= n_pass <= 6) if n_rollouts == 8 else (0.15 <= pr <= 0.85),
        "container_sec": c_sec, "est_modal_usd": round(c_sec * CPU_COST_PER_SEC, 5),
        "total_api_cost": round(sum(r["api_cost"] for r in rollouts), 5), "rollouts": rollouts,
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
    provider: str = "openrouter",
    model: str = "google/gemma-4-26b-a4b-it",
    envs: str = "pcr_primer_design,codon_optimization_cloning,amp_peptide_design,crispr_grna_hdr_design",
    difficulties: str = "2,3",
    seeds_per_cell: int = 1,
    seed_offset: int = 2500,
    n_rollouts: int = 8,
    temperature: float = 0.7,
    max_turns: int = 10,
    reasoning_effort: str = "low",
    concurrency: int = 6,
    tag: str = "molbio_v2_calib",
):
    out_dir = Path(f"{BASE}/molbio/runs")
    out_dir.mkdir(parents=True, exist_ok=True)
    env = _load_env()
    if provider == "openrouter":
        base_url = "https://openrouter.ai/api/v1"
        api_key = env["OPENROUTER_API_KEY"]
    elif provider == "nebius":
        base_url = "https://api.tokenfactory.nebius.com/v1"
        api_key = env["NEBIUS_API_KEY"]
    elif provider.startswith("http://") or provider.startswith("https://"):
        base_url = provider.rstrip("/")
        api_key = env.get("MODAL_VLLM_API_KEY", "gemma4-modal-key")
    else:
        raise ValueError(provider)

    env_list = [e.strip() for e in envs.split(",") if e.strip()]
    diff_list = [int(x.strip()) for x in difficulties.split(",") if x.strip()]
    specs = []
    for ei, e in enumerate(env_list):
        for d in diff_list:
            for s in range(seeds_per_cell):
                specs.append((e, d, seed_offset + ei * 1000 + d * 100 + s))

    summary_path = out_dir / f"molbio_{tag}_summary.jsonl"
    traces_path = out_dir / f"molbio_{tag}_trajectories.jsonl"
    sft_path = out_dir / f"molbio_{tag}_winning_sft.jsonl"

    print(f"Running MolBio-Design v2 [{tag}]: {len(specs)} tasks x {n_rollouts} = {len(specs)*n_rollouts} rollouts | {provider} {model}", flush=True)
    tot_modal = tot_api = 0.0
    tot_pass = tot_roll = in_band = win_sft = 0

    for i in range(0, len(specs), concurrency):
        wave = specs[i : i + concurrency]
        handles = [
            (
                sp,
                run_molbio_v2_task.spawn(
                    env_name=sp[0], difficulty=sp[1], seed=sp[2],
                    n_rollouts=n_rollouts, provider=provider, base_url=base_url, api_key=api_key,
                    model=model, temperature=temperature, max_turns=max_turns, reasoning_effort=reasoning_effort,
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
                    if r["grade"] == 1 and r["finish_reason"] == "submit_design":
                        fw.write(json.dumps({
                            "task_id": r["task_id"], "env_suite": "molbio_design_v2",
                            "family": r["family"], "difficulty": r["difficulty"],
                            "model": r["model"], "provider": r["provider"],
                            "reward": r["reward"], "turns": r["turns"],
                            "prompt": r["messages"], "tools": r["tools"],
                        }) + "\n")
                        win_sft += 1
            bt = "SWEET_SPOT" if res["in_grpo_band"] else ("TOO_HARD" if res["n_pass"] <= 1 else "TOO_EASY")
            print(
                f"  [{res['task_id']:24s}] pass={res['n_pass']}/{res['n_rollouts']} ({100*res['pass_rate']:5.1f}%) "
                f"[{bt:10s}] t={res['container_sec']:5.1f}s modal=${res['est_modal_usd']:.4f} api=${res['total_api_cost']:.4f}",
                flush=True,
            )

    print(
        f"\n=== DONE MolBio v2 [{tag}]: tasks={len(specs)} | in_4of8_band={in_band}/{len(specs)} | "
        f"rollouts={tot_pass}/{tot_roll} ({100*tot_pass/max(1,tot_roll):.1f}%) | "
        f"winning_sft={win_sft} | Modal=${tot_modal:.4f} | API=${tot_api:.4f} ===",
        flush=True,
    )
