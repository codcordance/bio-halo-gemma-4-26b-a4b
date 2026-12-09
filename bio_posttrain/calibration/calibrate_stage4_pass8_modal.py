#!/usr/bin/env python3
"""Fast pass@8 GRPO-band calibration on Modal for all 24 new Stage 4 families on Stage 3 @step-55.

Calibrates:
  - 14 zero-README messy `bix_notebook` families (8 v8 + 6 v9) using the EXACT Halo `BioChemEnvironment`
    Jupyter workflow (`list_workdir`, `edit_cell`, `submit_answer` with empty-answer refusal)
  - 10 zero-tool `lab_reasoning` families (6 v1 + 4 v2) using exact `<answer>X</answer>` RLVR grading

Uses exact Stage 4 RL rollout conditions (`temperature=0.9`, `reasoning_effort=low`, `max_turns=12`,
8 rollouts per task) to measure exact per-family and per-difficulty `pass@1`, `pass@8`, and fraction
of tasks inside the golden GRPO learning band (`1/8..6/8` = `12.5%–75%`).
"""

from __future__ import annotations

import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

import modal

_THIS = Path(__file__).resolve()
REPO_ROOT = _THIS.parents[2] if len(_THIS.parents) > 2 else _THIS.parent

app = modal.App("stage4-pass8-calibration")

calib_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "biopython"
)
if modal.is_local():
    calib_image = (
        calib_image
        .add_local_file(
            str(REPO_ROOT / "bio_posttrain/envs/biolab/biolab_bix_messy_v8.py"),
            remote_path="/root/envs/biolab_bix_messy_v8.py",
        )
        .add_local_file(
            str(REPO_ROOT / "bio_posttrain/envs/biolab/biolab_bix_messy_v9.py"),
            remote_path="/root/envs/biolab_bix_messy_v9.py",
        )
        .add_local_file(
            str(REPO_ROOT / "bio_posttrain/envs/biolab/biolab_bix_hard_v10.py"),
            remote_path="/root/envs/biolab_bix_hard_v10.py",
        )
        .add_local_file(
            str(REPO_ROOT / "bio_posttrain/envs/molbio/lab_reasoning_env.py"),
            remote_path="/root/envs/lab_reasoning_env.py",
        )
        .add_local_file(
            str(REPO_ROOT / "bio_posttrain/envs/molbio/lab_reasoning_v2.py"),
            remote_path="/root/envs/lab_reasoning_v2.py",
        )
    )

BIX_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_workdir",
            "description": "Recursively lists the contents of the working directory as a nested JSON dictionary.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_cell",
            "description": (
                "Edit the Jupyter notebook by appending or modifying a Python (or %%bash) code cell at `idx`. "
                "The notebook is automatically re-executed from Cell 0 and its updated markdown state is returned."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "contents": {"type": "string", "description": "Code block to insert into the cell."},
                    "idx": {"type": "integer", "description": "0-based cell index to edit; omit to append a new cell."},
                },
                "required": ["contents"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_answer",
            "description": "Submit the final non-empty concise answer and finish the episode.",
            "parameters": {
                "type": "object",
                "properties": {"answer": {"type": "string", "description": "Non-empty concise final answer only."}},
                "required": ["answer"],
            },
        },
    },
]

SYS_BIX = (
    "You are an expert computational biologist and bioinformatician. "
    "Use `list_workdir` to inspect files, `edit_cell` to write and run Python (or `%%bash`) analysis cells, "
    "and call `submit_answer` with a NON-EMPTY concise final answer once verified."
)

SYS_LAB = (
    "You are an expert molecular biologist, geneticist, and wet-lab scientist. "
    "Do NOT call any tools; reason concisely in a few direct steps without exhaustive recounting, "
    "and wrap your final single-letter answer in `<answer>X</answer>`."
)


def _grade_biolab(pred: str, ideal: str, eval_mode: str) -> bool:
    p = str(pred or "").strip()
    if not p:
        return False
    m_xml = re.search(r"<answer>\s*(.*?)\s*</answer>", p, re.DOTALL | re.I)
    if m_xml:
        p = m_xml.group(1).strip()
    if eval_mode == "range_verifier":
        try:
            lo, hi = ast.literal_eval(ideal)
            nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", p.replace(",", ""))
            if nums:
                val = float(nums[-1])
                return float(lo) <= val <= float(hi)
        except Exception:
            return False
        return False
    cp = re.sub(r"[^a-zA-Z0-9.\-]", "", p).lower()
    ci = re.sub(r"[^a-zA-Z0-9.\-]", "", str(ideal)).lower()
    return bool(cp and cp == ci)


def _chat(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    tools: list[dict] | None,
    temperature: float,
    max_tokens: int,
    reasoning_effort: str,
    thinking_token_budget: int | None = None,
) -> dict:
    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
        payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": reasoning_effort}
    if thinking_token_budget is not None and thinking_token_budget > 0:
        # Exact Halo 1.3.0 vLLM 0.32.0 parity: forces <channel|> at thinking_token_budget so answer is always emitted!
        payload["thinking_token_budget"] = thinking_token_budget
    if tools is not None:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    last_err = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"vLLM call failed: {last_err}")


def _run_nb_cells(cells: list[str], cwd: Path, timeout_sec: int = 25) -> str:
    runner = (
        "import json, subprocess, sys, traceback, io, contextlib\n"
        "cells = json.loads(open('_nb_cells.json', encoding='utf-8').read())\n"
        "ns = {'__name__': '__main__'}\n"
        "outputs = []\n"
        "for idx, src in enumerate(cells):\n"
        "    s = str(src)\n"
        "    if s.lstrip().startswith('%%bash'):\n"
        "        body = '\\n'.join(s.lstrip().splitlines()[1:])\n"
        "        p = subprocess.run(['bash', '-lc', body], capture_output=True, text=True)\n"
        "        out = (p.stdout or '') + (('\\nSTDERR:\\n' + p.stderr) if p.stderr else '')\n"
        "        outputs.append({'idx': idx, 'out': out[:3000], 'err': '' if p.returncode == 0 else f'exit={p.returncode}'})\n"
        "        continue\n"
        "    buf = io.StringIO()\n"
        "    err = ''\n"
        "    try:\n"
        "        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):\n"
        "            exec(compile(s, f'<cell_{idx}>', 'exec'), ns, ns)\n"
        "    except Exception:\n"
        "        err = traceback.format_exc()[-1800:]\n"
        "    outputs.append({'idx': idx, 'out': buf.getvalue()[:3000], 'err': err})\n"
        "open('_nb_outputs.json', 'w', encoding='utf-8').write(json.dumps(outputs))\n"
    )
    (cwd / "_nb_cells.json").write_text(json.dumps(cells), encoding="utf-8")
    (cwd / "_nb_runner.py").write_text(runner, encoding="utf-8")
    try:
        proc = subprocess.run([sys.executable, "_nb_runner.py"], cwd=str(cwd), capture_output=True, text=True, timeout=timeout_sec)
        err_txt = proc.stderr[-800:] if proc.returncode != 0 else ""
    except subprocess.TimeoutExpired:
        return f"### Notebook Execution Timed Out after {timeout_sec}s"
    outs = json.loads((cwd / "_nb_outputs.json").read_text()) if (cwd / "_nb_outputs.json").exists() else []
    md = []
    for idx, src in enumerate(cells):
        md.append(f"### Cell {idx}:\n```python\n{src}\n```")
        if idx < len(outs):
            o = outs[idx]
            comb = (o.get("out") or "") + (("\n" + o["err"]) if o.get("err") else "")
            if comb.strip():
                md.append(f"### Output {idx}:\n```\n{comb[:3000]}\n```")
    if not outs and err_txt:
        md.append(f"### Runner Error:\n```\n{err_txt}\n```")
    return "\n".join(md)[:14000]


@app.function(image=calib_image, cpu=1.0, memory=2048, timeout=420, scaledown_window=15)
def run_rollout(
    domain: str,
    family: str,
    difficulty: int,
    seed: int,
    rollout_idx: int,
    base_url: str,
    api_key: str,
    model_name: str,
    temperature: float = 0.9,
    reasoning_effort: str = "low",
    max_turns: int = 12,
    lab_max_tokens: int = 4096,
) -> dict:
    sys.path.insert(0, "/root/envs")
    t0 = time.time()

    if domain == "lab_reasoning":
        import lab_reasoning_env as lr
        task = lr.LAB_REASONING_GENERATORS[family](seed=seed, difficulty=difficulty)
        messages = [
            {"role": "system", "content": SYS_LAB},
            {"role": "user", "content": task["question"]},
        ]
        try:
            # Exact Halo Stage 4b RL parity: max_tokens=4096, thinking_token_budget=2048 (forces <channel|>)
            body = _chat(
                base_url, api_key, model_name, messages, None, temperature, lab_max_tokens, reasoning_effort,
                thinking_token_budget=max(512, lab_max_tokens - 2048),
            )
            choice = body["choices"][0]
            msg = choice["message"]
            txt = (msg.get("content") or "").strip()
            rc = (msg.get("reasoning_content") or msg.get("reasoning") or "")
            usage = body.get("usage") or {}
            passed, detail = lr.grade_lab_reasoning(txt, task["ideal"], task.get("eval_mode", "mcq_letter"))
            has_tag = bool(re.search(r"<answer>\s*\S.*?</answer>", txt, re.I | re.DOTALL))
            return {
                "domain": domain, "family": family, "difficulty": difficulty, "seed": seed, "rollout": rollout_idx,
                "passed": bool(passed), "submitted": has_tag, "empty_submit": False, "turns": 1,
                "detail": detail, "error": None, "sec": round(time.time() - t0, 2),
                "finish_reason": choice.get("finish_reason"),
                "completion_tokens": usage.get("completion_tokens", 0),
                "reasoning_chars": len(rc),
                "content_preview": txt[:80],
            }
        except Exception as e:
            return {
                "domain": domain, "family": family, "difficulty": difficulty, "seed": seed, "rollout": rollout_idx,
                "passed": False, "submitted": False, "empty_submit": False, "turns": 0,
                "detail": "err", "error": str(e)[:150], "sec": round(time.time() - t0, 2),
            }

    # domain == "bix_notebook"
    import biolab_bix_messy_v8 as v8
    import biolab_bix_messy_v9 as v9
    import biolab_bix_hard_v10 as v10
    reg = {**v8.BIX_MESSY_V8_GENERATORS, **v9.BIX_MESSY_V9_GENERATORS, **v10.BIX_HARD_V10_GENERATORS}
    wdir = Path(tempfile.mkdtemp(prefix=f"calib_{family}_"))
    try:
        meta = reg[family](seed=seed, difficulty=difficulty, out_dir=wdir)
        user_prompt = (
            "Here is the bioinformatics research question you need to address using a Jupyter notebook:\n\n"
            f"<question>\n{meta['question']}\n</question>\n\n"
            "Workflow:\n"
            "1. First call `list_workdir` to inspect all data files.\n"
            "2. Use `edit_cell` to write clean Python (or `%%bash`) cells to inspect data, handle traps, and compute the exact answer.\n"
            "3. Edit existing cells by `idx` when fixing bugs.\n"
            "4. Call `submit_answer` with a NON-EMPTY concise final answer string."
        )
        messages = [{"role": "system", "content": SYS_BIX}, {"role": "user", "content": user_prompt}]
        cells: list[str] = []
        passed = False
        submitted = False
        empty_submit = False
        turns = 0
        detail = "not_submitted"

        for turn in range(1, max_turns + 1):
            turns = turn
            # Trim old edit_cell tool outputs to stay safely inside 32k context
            req_msgs = []
            edit_idxs = [i for i, m in enumerate(messages) if m.get("role") == "tool" and m.get("name") == "edit_cell"]
            latest_edit = edit_idxs[-1] if edit_idxs else -1
            for i, m in enumerate(messages):
                mc = dict(m)
                if i in edit_idxs and i != latest_edit:
                    mc["content"] = "[Earlier notebook output hidden; see latest notebook state below.]"
                req_msgs.append(mc)

            body = _chat(base_url, api_key, model_name, req_msgs, BIX_TOOLS, temperature, 4096, reasoning_effort, thinking_token_budget=2048)
            msg = body["choices"][0]["message"]
            amsg: dict = {"role": "assistant", "content": msg.get("content") or ""}
            if msg.get("reasoning_content"):
                amsg["reasoning_content"] = msg["reasoning_content"]
            tcs = msg.get("tool_calls") or []
            if tcs:
                amsg["tool_calls"] = tcs
            messages.append(amsg)
            if not tcs:
                messages.append({"role": "user", "content": "Call `list_workdir`, `edit_cell`, or `submit_answer`."})
                continue

            done = False
            for tc in tcs:
                tc_id = tc.get("id", f"c_{turn}")
                fn = (tc.get("function") or {}).get("name", "")
                raw_args = (tc.get("function") or {}).get("arguments", "{}")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except Exception:
                    args = {}
                if fn == "list_workdir":
                    files = sorted(p.name for p in wdir.iterdir() if not p.name.startswith("_nb_") and not p.name.startswith("."))
                    messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn, "content": json.dumps({"files": files})})
                elif fn == "edit_cell":
                    contents = str(args.get("contents", ""))
                    idx = args.get("idx", None)
                    try:
                        idx = int(idx) if idx is not None else None
                    except Exception:
                        idx = None
                    if idx is None or idx < 0 or idx >= len(cells):
                        cells.append(contents)
                        hdr = f"Appended new cell (#{len(cells)-1})."
                    else:
                        cells[idx] = contents
                        hdr = f"Edited cell #{idx}."
                    md = _run_nb_cells(cells, wdir)
                    messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn, "content": f"{hdr}\n\n{md}"})
                elif fn == "submit_answer":
                    ans = str(args.get("answer") or "").strip()
                    if not ans:
                        empty_submit = True
                        messages.append({
                            "role": "tool", "tool_call_id": tc_id, "name": fn,
                            "content": "ERROR: submit_answer requires a non-empty 'answer' string. Call submit_answer again with your concise answer.",
                        })
                    else:
                        submitted = True
                        passed = _grade_biolab(ans, meta["ideal"], meta["eval_mode"])
                        detail = f"pred={ans[:40]}|ideal={meta['ideal']}"
                        messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn, "content": f"Submitted: {ans}"})
                        done = True
                        break
                else:
                    messages.append({"role": "tool", "tool_call_id": tc_id, "name": fn, "content": f"Unknown tool {fn}"})
            if done:
                break

        return {
            "domain": domain, "family": family, "difficulty": difficulty, "seed": seed, "rollout": rollout_idx,
            "passed": bool(passed), "submitted": submitted, "empty_submit": empty_submit, "turns": turns,
            "detail": detail, "error": None, "sec": round(time.time() - t0, 2),
        }
    except Exception as e:
        return {
            "domain": domain, "family": family, "difficulty": difficulty, "seed": seed, "rollout": rollout_idx,
            "passed": False, "submitted": False, "empty_submit": False, "turns": 0,
            "detail": "err", "error": str(e)[:150], "sec": round(time.time() - t0, 2),
        }
    finally:
        shutil.rmtree(wdir, ignore_errors=True)


def _load_env() -> dict[str, str]:
    d = dict(os.environ)
    p = Path.home() / ".env.bixbench"
    if p.exists():
        for line in p.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                d.setdefault(k.strip(), v.strip())
    return d


@app.local_entrypoint()
def main(
    base_url: str,
    model_name: str = "gemma-4-26b-a4b-bio-stage3-step55",
    output_dir: str = "/tmp/stage4_calib_round1",
    only_families: str = "",
    n_rollouts: int = 8,
    bix_seeds_per_diff: int = 1,
    lab_seeds_per_diff: int = 2,
    concurrency: int = 64,
    temperature: float = 0.9,
    reasoning_effort: str = "low",
    lab_max_tokens: int = 4096,
) -> None:
    env = _load_env()
    api_key = env.get("MODAL_VLLM_API_KEY", "")
    assert api_key, "MODAL_VLLM_API_KEY missing"

    sys.path.insert(0, str(REPO_ROOT / "bio_posttrain/envs/biolab"))
    sys.path.insert(0, str(REPO_ROOT / "bio_posttrain/envs/molbio"))
    import biolab_bix_messy_v8 as v8
    import biolab_bix_messy_v9 as v9
    import biolab_bix_hard_v10 as v10
    import lab_reasoning_env as lr

    bix_fams = sorted({**v8.BIX_MESSY_V8_GENERATORS, **v9.BIX_MESSY_V9_GENERATORS, **v10.BIX_HARD_V10_GENERATORS}.keys())
    lab_fams = sorted(lr.LAB_REASONING_GENERATORS.keys())
    only_set = {x.strip() for x in only_families.split(",") if x.strip()}

    jobs = []
    # Strictly use calibration seeds in 70000..79999 (disjoint from RL train <60000 and held-out >=90000!)
    for fi, fam in enumerate(bix_fams):
        if only_set and fam not in only_set:
            continue
        for diff in (1, 2, 3):
            for k in range(bix_seeds_per_diff):
                s = 70000 + fi * 100 + diff * 10 + k
                for r in range(n_rollouts):
                    jobs.append(("bix_notebook", fam, diff, s, r))
    for fi, fam in enumerate(lab_fams):
        if only_set and fam not in only_set:
            continue
        for diff in (1, 2, 3):
            for k in range(lab_seeds_per_diff):
                s = 75000 + fi * 100 + diff * 10 + k
                for r in range(n_rollouts):
                    jobs.append(("lab_reasoning", fam, diff, s, r))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_p = out_dir / "rollouts.jsonl"
    print(f"Launching Stage 4 pass@{n_rollouts} calibration on [{model_name}]: {len(jobs)} rollouts (conc={concurrency})", flush=True)

    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        fut_to_job = {
            pool.submit(
                run_rollout.remote, dom, fam, diff, s, r, base_url, api_key, model_name, temperature, reasoning_effort, 12, lab_max_tokens
            ): (dom, fam, diff, s, r)
            for dom, fam, diff, s, r in jobs
        }
        done = 0
        for fut in as_completed(fut_to_job):
            done += 1
            dom, fam, diff, s, r = fut_to_job[fut]
            try:
                rec = fut.result()
            except Exception as e:
                rec = {
                    "domain": dom, "family": fam, "difficulty": diff, "seed": s, "rollout": r,
                    "passed": False, "submitted": False, "empty_submit": False, "turns": 0,
                    "detail": "remote_err", "error": str(e)[:150], "sec": 0.0,
                }
            results.append(rec)
            with jsonl_p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if done % 100 == 0 or done == len(jobs):
                p_ok = sum(1 for x in results if x["passed"])
                print(f"  [Calib {done}/{len(jobs)}] overall_pass={p_ok}/{done} ({100*p_ok/done:.1f}%) t={time.time()-t0:.0f}s", flush=True)

    # Aggregate per family and per difficulty
    by_fam: dict[str, list[dict]] = defaultdict(list)
    for rec in results:
        by_fam[f"{rec['domain']}:{rec['family']}"].append(rec)

    summary = {"model": model_name, "n_rollouts": len(results), "elapsed_sec": round(time.time() - t0, 1), "families": {}}
    print("\n=== PASS@8 CALIBRATION BY FAMILY (GRPO Golden Band = 12.5%..75.0%) ===")
    print(f"{'Family':42s} | {'Pass@1':>7s} | {'Pass@8':>7s} | {'InBand':>7s} | {'d1/d2/d3':>17s} | {'Sub':>5s} | {'EmpSub':>6s}")
    print("-" * 108)
    for key in sorted(by_fam):
        recs = by_fam[key]
        by_task: dict[tuple[int, int], list[dict]] = defaultdict(list)
        by_diff: dict[int, list[dict]] = defaultdict(list)
        for x in recs:
            by_task[(x["difficulty"], x["seed"])].append(x)
            by_diff[x["difficulty"]].append(x)
        n_tasks = len(by_task)
        pass1 = sum(1 for x in recs if x["passed"]) / max(1, len(recs))
        pass8 = sum(1 for g in by_task.values() if any(x["passed"] for x in g)) / max(1, n_tasks)
        in_band = sum(1 for g in by_task.values() if 1 <= sum(1 for x in g if x["passed"]) <= n_rollouts - 2) / max(1, n_tasks)
        sub_rate = sum(1 for x in recs if x["submitted"]) / max(1, len(recs))
        emp_rate = sum(1 for x in recs if x["empty_submit"]) / max(1, len(recs))
        d_rates = {d: round(100.0 * sum(1 for x in by_diff[d] if x["passed"]) / max(1, len(by_diff[d])), 1) for d in (1, 2, 3)}
        d_str = f"{d_rates[1]:4.0f}%/{d_rates[2]:4.0f}%/{d_rates[3]:4.0f}%"
        verdict = "GOLD" if 0.125 <= pass1 <= 0.75 else ("TOO_EASY" if pass1 > 0.75 else "TOO_HARD")
        print(f"{key:42s} | {100*pass1:6.1f}% | {100*pass8:6.1f}% | {100*in_band:6.1f}% | {d_str:>17s} | {100*sub_rate:4.0f}% | {100*emp_rate:5.1f}%  [{verdict}]")
        summary["families"][key] = {
            "pass1_pct": round(100 * pass1, 1),
            "pass8_pct": round(100 * pass8, 1),
            "in_grpo_band_pct": round(100 * in_band, 1),
            "by_diff_pct": d_rates,
            "submit_pct": round(100 * sub_rate, 1),
            "empty_submit_pct": round(100 * emp_rate, 1),
            "verdict": verdict,
        }
    (out_dir / "calib_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_dir / 'calib_summary.json'}", flush=True)
