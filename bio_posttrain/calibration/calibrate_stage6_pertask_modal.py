#!/usr/bin/env python3
"""Stage 6 2-Phase Per-Task pass@8 Calibrator & Stage-3-Grade Pool Curator on Modal.

Calibrates our dense 19-family / 1,020-candidate Stage 6 pool directly against `Stage 3 @step-55`
using the EXACT Halo BioChemEnvironment tool schemas (including %%R + %%bash + Python notebooks,
pure multi-step RetroGen, zero-tool LAB-Bench V3, BioLab, and MolBio) and ZERO free submission bonus!

Two phases (100% incremental & resumable via `task_results.jsonl`):
  - `--phase scout` (~$2, ~10 min):
      Runs `pass@8` on 3 candidate tasks per `(domain, family, difficulty)` slice (48 slices ->
      144 tasks = 1,152 rollouts) to measure empirical pass@1 & core-band yield per slice BEFORE
      calibrating the full candidate pool. Drops dead `0%` or ceiling `100%` slices automatically.
  - `--phase full` (~$12-$16, ~75 min):
      Runs per-task `pass@8` across ALL remaining candidates in surviving GOLD slices, then
      curates the final Stage 6 datasets matching Stage 3 (`BALANCED_RL_POOL_TEAM_V3`) properties:
        1. `train_core_3_5.jsonl`       - strictly `3 <= n_pass <= 5` (37.5%-62.5% ONLY!)
        2. `train_balanced_stage6.jsonl` - 100% in `2..6 / 8`, >= 70% in `3..5 / 8` core, target mix
                                           40% bix_notebook / 30% retrogen / 20% lab_reasoning / 10% replay
        3. `eval_stratified_stage6.jsonl` - 40 calibrated tasks held out for in-training eval every 15 steps.
"""

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

import modal

_THIS = Path(__file__).resolve()
REPO_ROOT = _THIS.parents[2] if len(_THIS.parents) > 2 else _THIS.parent

app = modal.App("stage6-pertask-pass8-calibration")
train_vol = modal.Volume.from_name("halo-bio-train", create_if_missing=True)

calib_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("r-base-core", "r-cran-survival", "r-cran-ape")
    .pip_install("numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "biopython", "rdkit", "lifelines")
)
if modal.is_local():
    calib_image = calib_image.add_local_dir(str(REPO_ROOT / "bio_posttrain"), remote_path="/workspace/bio_posttrain")


BIX_TOOLS = [
    {"type": "function", "function": {"name": "list_workdir", "description": "Recursively lists the contents of the working directory as JSON.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "edit_cell", "description": "Append or edit a Python, %%R, or %%bash notebook cell and re-execute.", "parameters": {"type": "object", "properties": {"contents": {"type": "string"}, "idx": {"type": "integer"}}, "required": ["contents"]}}},
    {"type": "function", "function": {"name": "submit_answer", "description": "Submit your final concise computed answer.", "parameters": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}}},
]

BIOLAB_TOOLS = [
    {"type": "function", "function": {"name": "run_shell", "description": "Run a shell/Python/R command inside the task working directory.", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "submit_biolab_answer", "description": "Submit your final concise answer.", "parameters": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}}},
]

MOLBIO_TOOLS = [
    {"type": "function", "function": {"name": "run_python", "description": "Execute a Python script inside the task working directory (contains task_data.json).", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}},
    {"type": "function", "function": {"name": "evaluate_design", "description": "Evaluate a candidate MolBio design JSON (budget: 4 calls).", "parameters": {"type": "object", "properties": {"design_json": {"type": "string"}}, "required": ["design_json"]}}},
    {"type": "function", "function": {"name": "submit_design", "description": "Submit your final MolBio design JSON.", "parameters": {"type": "object", "properties": {"design_json": {"type": "string"}}, "required": ["design_json"]}}},
]

RETRO_TOOLS = [
    {"type": "function", "function": {"name": "inspect_molecule", "description": "Canonicalize SMILES and inspect properties/stock.", "parameters": {"type": "object", "properties": {"smiles": {"type": "string"}}, "required": ["smiles"]}}},
    {"type": "function", "function": {"name": "check_stock", "description": "Check stock status for a list of SMILES.", "parameters": {"type": "object", "properties": {"smiles_list": {"type": "array", "items": {"type": "string"}}}, "required": ["smiles_list"]}}},
    {"type": "function", "function": {"name": "search_disconnections", "description": "Search patent retrosynthetic disconnections for a product SMILES.", "parameters": {"type": "object", "properties": {"smiles": {"type": "string"}, "max_results": {"type": "integer"}}, "required": ["smiles"]}}},
    {"type": "function", "function": {"name": "validate_disconnection", "description": "Validate a single retrosynthetic disconnection (product -> reactants).", "parameters": {"type": "object", "properties": {"target_smiles": {"type": "string"}, "reactant_smiles": {"type": "array", "items": {"type": "string"}}}, "required": ["target_smiles", "reactant_smiles"]}}},
    {"type": "function", "function": {"name": "emit_route", "description": "Submit the complete retrosynthetic route JSON (list of {product, reactants} steps).", "parameters": {"type": "object", "properties": {"route_json": {"type": "string"}}, "required": ["route_json"]}}},
]


def _chat(base_url: str, api_key: str, model: str, messages: list[dict], tools: list[dict] | None, temperature: float = 0.9, max_tokens: int = 3072) -> dict:
    payload: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"reasoning_effort": "low", "enable_thinking": True},
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 + attempt * 2)
    raise RuntimeError("unreachable")


def _run_nb_cells(cells: list[str], cwd: Path, active_idx: int) -> str:
    runner = (
        "import json, subprocess, sys, traceback, io, contextlib\n"
        "cells = json.loads(open('_nb_cells.json', encoding='utf-8').read())\n"
        "ns = {'__name__': '__main__'}\n"
        "outputs = []\n"
        "for idx, src in enumerate(cells):\n"
        "    s = str(src)\n"
        "    if s.lstrip().startswith('%%bash'):\n"
        "        body = '\\n'.join(s.lstrip().splitlines()[1:])\n"
        "        p = subprocess.run(['bash', '-lc', body], capture_output=True, text=True, errors='replace')\n"
        "        out = (p.stdout or '') + (('\\nSTDERR:\\n' + p.stderr) if p.stderr else '')\n"
        "        outputs.append({'idx': idx, 'out': out[:2200], 'err': '' if p.returncode == 0 else f'exit={p.returncode}'})\n"
        "        continue\n"
        "    if s.lstrip().startswith('%%R') or s.lstrip().startswith('%%r'):\n"
        "        body = '\\n'.join(s.lstrip().splitlines()[1:])\n"
        "        open('_nb_tmp.R', 'w', encoding='utf-8').write(body)\n"
        "        p = subprocess.run(['Rscript', '--vanilla', '_nb_tmp.R'], capture_output=True, text=True, errors='replace')\n"
        "        out = (p.stdout or '') + (('\\nSTDERR:\\n' + p.stderr) if p.stderr else '')\n"
        "        outputs.append({'idx': idx, 'out': out[:2200], 'err': '' if p.returncode == 0 else f'exit={p.returncode}'})\n"
        "        continue\n"
        "    buf = io.StringIO(); err = ''\n"
        "    try:\n"
        "        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):\n"
        "            exec(compile(s, f'<cell_{idx}>', 'exec'), ns, ns)\n"
        "    except Exception:\n"
        "        err = traceback.format_exc()[-1200:]\n"
        "    outputs.append({'idx': idx, 'out': buf.getvalue()[:2200], 'err': err})\n"
        "open('_nb_outputs.json', 'w', encoding='utf-8').write(json.dumps(outputs))\n"
    )
    (cwd / "_nb_cells.json").write_text(json.dumps(cells), encoding="utf-8")
    (cwd / "_nb_runner.py").write_text(runner, encoding="utf-8")
    try:
        p = subprocess.run([sys.executable, "_nb_runner.py"], cwd=str(cwd), capture_output=True, text=True, errors="replace", timeout=25)
        res_txt = f"exit={p.returncode}\n{p.stdout[:1000]}\n{p.stderr[:600]}"
    except subprocess.TimeoutExpired:
        return "### Notebook Execution Error:\nTimed out after 25s"
    outs = json.loads((cwd / "_nb_outputs.json").read_text()) if (cwd / "_nb_outputs.json").exists() else []
    md = []
    if len(cells) > 1:
        pl = []
        for i in range(len(cells)):
            if i == active_idx:
                continue
            st = "ok"
            if i < len(outs):
                o = outs[i]
                if o.get("err"):
                    st = f"ERR: {o['err'].splitlines()[-1][:80]}"
                elif o.get("out", "").strip():
                    st = f"ok -> {o['out'].strip().replace(chr(10), ' | ')[:100]}"
            pl.append(f"- Cell {i}: {st}")
        md.append("### Prior Cells Summary:\n" + "\n".join(pl[-8:]))
    md.append(f"### Cell {active_idx}:\n```python\n{cells[active_idx][:1500]}\n```")
    if active_idx < len(outs):
        o = outs[active_idx]
        comb = (o.get("out") or "") + (("\n" + o["err"]) if o.get("err") else "")
        md.append(f"### Output {active_idx}:\n```\n{comb[:2200] or '(no output)'}\n```")
    elif "exit=0" not in res_txt:
        md.append(f"### Error:\n```\n{res_txt[:1000]}\n```")
    return "\n".join(md)[:4200]


def _grade_bix_or_biolab(ans: str, meta: dict) -> tuple[bool, str]:
    ans = str(ans or "").strip()
    if not ans:
        return False, "empty"
    em = meta.get("eval_mode", "str_verifier")
    ideal = str(meta["ideal"]).strip()
    if em == "range_verifier":
        lo, hi = ast.literal_eval(ideal)
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", ans.replace(",", ""))
        if nums and float(lo) <= float(nums[-1]) <= float(hi):
            return True, "range_exact"
        return False, f"range_miss({ans[:40]})"
    # Exact string/integer match (case-insensitive for IDs like GO:0006954 / GENE_0012)
    if ans.lower() == ideal.lower():
        return True, "str_exact"
    m_tag = re.search(r"<answer>\s*(.*?)\s*</answer>", ans, re.DOTALL | re.I)
    if m_tag and m_tag.group(1).strip().lower() == ideal.lower():
        return True, "str_exact_tag"
    if re.fullmatch(r"[-+]?\d+", ideal):
        nums = re.findall(r"[-+]?\b\d+\b", ans.replace(",", ""))
        if len(nums) == 1 and nums[0] == ideal:
            return True, "int_exact"
    return False, f"str_miss({ans[:40]}!={ideal})"


_RETRO_CACHE: dict | None = None


def _get_retro_runtime() -> dict:
    global _RETRO_CACHE
    if _RETRO_CACHE is not None:
        return _RETRO_CACHE
    from rdkit import RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    rdir = Path("/data/hf_jobs_cache/retrogen_v1")
    stock = set(x.strip() for x in (rdir / "stock_canonical.txt").read_text().splitlines() if x.strip())
    raw_tpls = json.loads((rdir / "top_templates.json").read_text())
    tpls = [(t["smarts"], t["freq"], AllChem.ReactionFromSmarts(t["smarts"])) for t in raw_tpls[:600]]
    tp = json.loads((rdir / "task_pools.json").read_text())
    hp = json.loads((rdir / "hardened_ludo_pools.json").read_text())
    v6p = json.loads((rdir / "v6_retro_pools.json").read_text()) if (rdir / "v6_retro_pools.json").exists() else {}
    _RETRO_CACHE = {"stock": stock, "tpls": tpls, "tp": tp, "hp": hp, "v6p": v6p}
    return _RETRO_CACHE


@app.function(
    image=calib_image,
    cpu=1.0,
    memory=3072,
    timeout=720,
    volumes={"/data": train_vol},
)
def run_one_rollout(
    row: dict,
    base_url: str,
    api_key: str,
    model: str,
    rollout_idx: int,
    max_turns: int = 12,
) -> dict:
    sys.path.insert(0, "/workspace")
    sys.path.insert(0, "/workspace/bio_posttrain/envs/biolab")
    sys.path.insert(0, "/workspace/bio_posttrain/envs/molbio")

    spec = json.loads(row["answer"]) if isinstance(row["answer"], str) else row["answer"]
    prompt = row["prompt"]
    domain = spec["domain"]
    family = spec["family"]
    diff = int(spec["difficulty"])
    seed = spec.get("seed")
    t0 = time.monotonic()

    passed = False
    submitted = False
    detail = "not_submitted"
    turns_used = 0
    wdir = Path(tempfile.mkdtemp(prefix=f"s6cal_{domain}_"))

    try:
        if domain == "lab_reasoning":
            import lab_reasoning_env as lr

            meta = lr.LAB_REASONING_GENERATORS[family](seed=int(seed), difficulty=diff)
            messages = [
                {"role": "system", "content": "You are an expert biologist. Reason step by step without external tools and output ONLY the final choice letter inside <answer>X</answer>."},
                {"role": "user", "content": prompt},
            ]
            turns_used = 1
            resp = _chat(base_url, api_key, model, messages, tools=None, temperature=0.9, max_tokens=4096)
            msg_lr = resp["choices"][0]["message"]
            txt = (msg_lr.get("content") or "").strip()
            if not txt:
                # Fallback if model put final <answer>X</answer> inside reasoning_content
                txt = (msg_lr.get("reasoning_content") or msg_lr.get("reasoning") or "").strip()
            submitted = bool(txt)
            passed, detail = lr.grade_lab_reasoning(txt, meta["ideal"], meta.get("eval_mode", "mcq_letter"))

        elif domain in ("bix_notebook", "biolab"):
            from biolab_bix_hard_v10 import BIX_HARD_V10_GENERATORS
            from biolab_bix_messy_v9 import BIX_MESSY_V9_GENERATORS
            from biolab_bix_r_v11 import BIX_R_V11_GENERATORS
            from biolab_bix_v12_stage6 import BIX_V12_STAGE6_GENERATORS
            from biolab_remy_v5 import REMY_V5_GENERATORS
            from biolab_remy_v6 import REMY_V6_GENERATORS
            from biolab_remy_v7 import REMY_V7_GENERATORS

            reg = {
                **BIX_V12_STAGE6_GENERATORS,
                **BIX_R_V11_GENERATORS,
                **BIX_HARD_V10_GENERATORS,
                **BIX_MESSY_V9_GENERATORS,
                **REMY_V5_GENERATORS,
                **REMY_V6_GENERATORS,
                **REMY_V7_GENERATORS,
            }
            meta = reg[family](seed=int(seed), difficulty=diff, out_dir=wdir)
            tools = BIX_TOOLS if domain == "bix_notebook" else BIOLAB_TOOLS
            sys_msg = (
                "You are an expert computational biologist and biostatistician working in a Jupyter notebook."
                if domain == "bix_notebook"
                else "You are an expert computational biologist working in a Linux sandbox with Python and R."
            )
            messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}]
            cells: list[str] = []

            for t in range(1, max_turns + 1):
                turns_used = t
                resp = _chat(base_url, api_key, model, messages, tools)
                msg = resp["choices"][0]["message"]
                am: dict = {"role": "assistant", "content": msg.get("content") or ""}
                tcs = msg.get("tool_calls") or []
                if tcs:
                    am["tool_calls"] = tcs
                messages.append(am)
                if not tcs:
                    nudge = (
                        "Call a tool (`list_workdir`, `edit_cell`, or `submit_answer`)."
                        if domain == "bix_notebook"
                        else "Call `run_shell` or `submit_biolab_answer`."
                    )
                    messages.append({"role": "user", "content": nudge})
                    continue
                done_ep = False
                for tc in tcs:
                    fn = tc["function"]["name"]
                    try:
                        args = json.loads(tc["function"].get("arguments") or "{}")
                    except Exception:
                        args = {}
                    if fn == "list_workdir":
                        out = json.dumps({"files": sorted(p.name for p in wdir.iterdir() if not p.name.startswith("_"))})
                    elif fn == "edit_cell":
                        c = str(args.get("contents", ""))
                        idx = args.get("idx")
                        if idx is not None and isinstance(idx, int) and 0 <= idx < len(cells):
                            cells[idx] = c
                            aidx = idx
                        else:
                            cells.append(c)
                            aidx = len(cells) - 1
                        out = _run_nb_cells(cells, wdir, aidx)
                    elif fn == "run_shell":
                        cmd = str(args.get("command", ""))
                        try:
                            p = subprocess.run(["bash", "-lc", cmd], cwd=str(wdir), capture_output=True, text=True, errors="replace", timeout=25)
                            out = f"exit={p.returncode}\nstdout:\n{p.stdout[:2500]}\nstderr:\n{p.stderr[:800]}"
                        except subprocess.TimeoutExpired:
                            out = "exit=124\nTimed out"
                    elif fn in ("submit_answer", "submit_biolab_answer"):
                        ans = str(args.get("answer") or "").strip()
                        if not ans:
                            out = "Error: answer must be non-empty."
                        else:
                            submitted = True
                            passed, detail = _grade_bix_or_biolab(ans, meta)
                            out = f"Submitted: {ans}"
                            done_ep = True
                    else:
                        out = f"Unknown tool: {fn}"
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "name": fn, "content": out})
                if done_ep:
                    break

        elif domain == "molbio":
            import molbio_v7_stage5 as mv7

            task = mv7.build_task(family, diff, int(seed))
            payload = {k: v for k, v in task.items() if k != "prompt"}
            (wdir / "task_data.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
            messages = [
                {"role": "system", "content": "You are an expert molecular biologist. Inspect `task_data.json` via `run_python`, test with `evaluate_design` (max 4 calls), and finalize with `submit_design`."},
                {"role": "user", "content": prompt},
            ]
            evals = 0
            for t in range(1, max_turns + 1):
                turns_used = t
                resp = _chat(base_url, api_key, model, messages, MOLBIO_TOOLS)
                msg = resp["choices"][0]["message"]
                am = {"role": "assistant", "content": msg.get("content") or ""}
                tcs = msg.get("tool_calls") or []
                if tcs:
                    am["tool_calls"] = tcs
                messages.append(am)
                if not tcs:
                    messages.append({"role": "user", "content": "Call `run_python`, `evaluate_design`, or `submit_design`."})
                    continue
                done_ep = False
                for tc in tcs:
                    fn = tc["function"]["name"]
                    try:
                        args = json.loads(tc["function"].get("arguments") or "{}")
                    except Exception:
                        args = {}
                    if fn == "run_python":
                        (wdir / "_run.py").write_text(str(args.get("code", "")), encoding="utf-8")
                        try:
                            p = subprocess.run([sys.executable, "_run.py"], cwd=str(wdir), capture_output=True, text=True, errors="replace", timeout=25)
                            out = f"exit={p.returncode}\nstdout:\n{p.stdout[:2500]}\nstderr:\n{p.stderr[:800]}"
                        except subprocess.TimeoutExpired:
                            out = "exit=124\nTimed out"
                    elif fn == "evaluate_design":
                        if evals >= 4:
                            out = "evaluate_design budget exhausted. Call submit_design now."
                        else:
                            evals += 1
                            try:
                                dj = args.get("design_json", "{}")
                                d_obj = json.loads(dj) if isinstance(dj, str) else dj
                                out = json.dumps(mv7.evaluate_design(task, d_obj))[:2500]
                            except Exception as exc:
                                out = f"parse_err: {exc}"
                    elif fn == "submit_design":
                        submitted = True
                        try:
                            dj = args.get("design_json", "{}")
                            d_obj = json.loads(dj) if isinstance(dj, str) else dj
                            res = mv7.evaluate_design(task, d_obj)
                            passed = bool(res.get("all_pass"))
                            detail = "pass" if passed else str(res.get("failed_checks"))[:100]
                        except Exception as exc:
                            detail = f"parse_err:{exc}"
                        out = "Design recorded."
                        done_ep = True
                    else:
                        out = f"Unknown tool: {fn}"
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "name": fn, "content": out})
                if done_ep:
                    break

        elif domain == "retrogen":
            from rdkit import Chem
            from rdkit.Chem import Descriptors, rdMolDescriptors

            rt = _get_retro_runtime()
            stock = rt["stock"]
            tpls = rt["tpls"]
            def canon(s: str) -> str | None:
                m = Chem.MolFromSmiles(s.strip()) if s else None
                return Chem.MolToSmiles(m, canonical=True) if m else None

            idx_r = int(spec["task_idx"])
            if family == "retro_curriculum_2step":
                pool = rt["tp"]["retro_curriculum_2step"]
                search_cap = 6
            elif family == "retro_curriculum_4step_hard":
                pool = rt["v6p"]["retro_curriculum_4step_hard"]
                search_cap = 8
            else:
                pool = rt["hp"]["retro_curriculum_3step_hard"]
                search_cap = 8 if family == "retro_curriculum_3step_hard" else 4

            wanted_smi = canon(spec.get("target_smiles") or "") if spec.get("target_smiles") else None
            task = None
            if wanted_smi:
                for cand in pool:
                    if canon(cand.get("target_smiles") or "") == wanted_smi:
                        task = cand
                        break
            if task is None:
                task = pool[idx_r % len(pool)]

            target = task["target_smiles"]
            ref_steps = task["reference_steps"]
            cut_cache: dict[str, list[dict]] = {}
            searches = 0

            def search_cuts(psmi: str, max_r: int = 5) -> dict:
                cs = canon(psmi)
                if not cs:
                    return {"error": f"Invalid SMILES: {psmi}"}
                if cs not in cut_cache:
                    mp = Chem.MolFromSmiles(cs)
                    cuts, seen = [], set()
                    for _, freq, rxn in tpls:
                        try:
                            outs = rxn.RunReactants((mp,))
                        except Exception:
                            continue
                        for tup in outs:
                            try:
                                rcs = []
                                ok = True
                                for m in tup:
                                    Chem.SanitizeMol(m)
                                    rc = Chem.MolToSmiles(m, canonical=True)
                                    if "." in rc or rc == cs:
                                        ok = False
                                        break
                                    rcs.append(rc)
                                k = tuple(sorted(rcs))
                                if ok and k not in seen:
                                    seen.add(k)
                                    cuts.append({"reactants": list(k), "patent_freq": freq})
                            except Exception:
                                continue
                        if len(cuts) >= 20:
                            break
                    cut_cache[cs] = cuts
                return {"product": cs, "candidates": cut_cache[cs][: min(6, max(1, int(max_r)))]}

            def val_step(psmi: str, rlist: list[str]) -> dict:
                pc = canon(psmi)
                if not pc:
                    return {"valid": False, "error": "bad_prod"}
                rcs = [canon(x) for x in rlist]
                if not rcs or any(x is None for x in rcs) or pc in rcs:
                    return {"valid": False, "error": "bad_reactants"}
                key = sorted(rcs)
                ok = any(st["product"] == pc and sorted(st["reactants"]) == key for st in ref_steps)
                if not ok:
                    search_cuts(pc, 20)
                    ok = any(sorted(c["reactants"]) == key for c in cut_cache.get(pc, []))
                return {"valid": ok, "product": pc, "reactants": rcs, "in_stock": {r: (r in stock) for r in rcs}}

            def verify_route(steps_raw: list[dict]) -> tuple[bool, str]:
                if not isinstance(steps_raw, list) or not steps_raw:
                    return False, "empty_route"
                by_p: dict[str, list[str]] = {}
                for st in steps_raw:
                    if not isinstance(st, dict):
                        return False, "bad_step_obj"
                    v = val_step(str(st.get("product", "")), list(st.get("reactants") or []))
                    if not v.get("valid"):
                        return False, f"invalid_cut:{v.get('error', 'no_match')}"
                    by_p[v["product"]] = v["reactants"]
                tc_smi = canon(target)
                if tc_smi not in by_p:
                    return False, "missing_target"
                # DFS cycle & stock-leaf verification
                visiting: set[str] = set()
                def dfs(node: str) -> tuple[bool, str]:
                    if node in visiting:
                        return False, "cycle"
                    if node not in by_p:
                        return (True, "ok") if node in stock else (False, f"non_stock:{node[:30]}")
                    visiting.add(node)
                    for child in by_p[node]:
                        ok, msg = dfs(child)
                        if not ok:
                            return False, msg
                    visiting.remove(node)
                    return True, "ok"
                return dfs(tc_smi)

            messages = [
                {"role": "system", "content": "You are an expert organic synthesis chemist. Verify every retrosynthetic step and leaf stock status before calling `emit_route`."},
                {"role": "user", "content": prompt},
            ]
            for t in range(1, max_turns + 1):
                turns_used = t
                resp = _chat(base_url, api_key, model, messages, RETRO_TOOLS)
                msg = resp["choices"][0]["message"]
                am = {"role": "assistant", "content": msg.get("content") or ""}
                tcs = msg.get("tool_calls") or []
                if tcs:
                    am["tool_calls"] = tcs
                messages.append(am)
                if not tcs:
                    messages.append({"role": "user", "content": "Call a retrosynthesis tool or `emit_route`."})
                    continue
                done_ep = False
                for tc in tcs:
                    fn = tc["function"]["name"]
                    try:
                        args = json.loads(tc["function"].get("arguments") or "{}")
                    except Exception:
                        args = {}
                    if fn == "inspect_molecule":
                        cs = canon(str(args.get("smiles", "")))
                        if not cs:
                            out = json.dumps({"valid": False})
                        else:
                            m = Chem.MolFromSmiles(cs)
                            out = json.dumps({"valid": True, "canonical_smiles": cs, "in_stock": cs in stock, "mw": round(Descriptors.MolWt(m), 2), "formula": rdMolDescriptors.CalcMolFormula(m)})
                    elif fn == "check_stock":
                        sl = args.get("smiles_list") or []
                        out = json.dumps({s: (canon(str(s)) in stock if canon(str(s)) else False) for s in sl})
                    elif fn == "search_disconnections":
                        if searches >= search_cap:
                            out = json.dumps({"error": "search_disconnections budget exhausted"})
                        else:
                            searches += 1
                            out = json.dumps(search_cuts(str(args.get("smiles", "")), int(args.get("max_results", 5))))[:2600]
                    elif fn == "validate_disconnection":
                        out = json.dumps(val_step(str(args.get("target_smiles", "")), list(args.get("reactant_smiles") or [])))
                    elif fn == "emit_route":
                        submitted = True
                        try:
                            rj = args.get("route_json", "[]")
                            steps_raw = json.loads(rj) if isinstance(rj, str) else rj
                            if isinstance(steps_raw, dict) and "steps" in steps_raw:
                                steps_raw = steps_raw["steps"]
                            passed, detail = verify_route(steps_raw)
                        except Exception as exc:
                            detail = f"parse_err:{exc}"
                        out = f"Route recorded: passed={passed} ({detail})"
                        done_ep = True
                    else:
                        out = f"Unknown tool: {fn}"
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "name": fn, "content": out})
                if done_ep:
                    break
    except Exception as exc:
        detail = f"exc:{type(exc).__name__}:{str(exc)[:100]}"
    finally:
        shutil.rmtree(wdir, ignore_errors=True)

    return {
        "task_id": spec["task_id"],
        "domain": domain,
        "family": family,
        "difficulty": diff,
        "rollout_idx": rollout_idx,
        "passed": passed,
        "submitted": submitted,
        "turns": turns_used,
        "detail": detail,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }


def _get_modal_month_usd(profile: str = "") -> float:
    """Return current monthly Modal spend in USD for the active profile (0.0 on transient CLI error)."""
    env = dict(os.environ)
    if profile:
        env["MODAL_PROFILE"] = profile
    try:
        out = subprocess.check_output(
            ["modal", "billing", "report", "--for", "this month", "--json"],
            env=env,
            stderr=subprocess.DEVNULL,
            timeout=20,
            text=True,
        )
        rows = json.loads(out)
        return round(sum(float(r.get("cost", 0.0)) for r in rows), 2)
    except Exception:
        return 0.0


def curate_stage6_pools(
    candidates_by_id: dict[str, dict],
    task_stats: dict[str, dict],
    output_dir: Path,
    seed: int = 202606,
) -> dict:
    """Curate strict `2..5/8` (ZERO 6/8!) and `3..5/8` core pools from per-task pass@8 results."""
    rng = random.Random(seed)
    core_3_5: list[dict] = []
    pure_2_5_by_dom: dict[str, list[tuple[int, dict]]] = defaultdict(list)

    for tid, st in task_stats.items():
        if tid not in candidates_by_id:
            continue
        np = int(st["n_pass"])
        nr = int(st["n_rollouts"])
        if nr < 6:
            continue
        np8 = round(np * 8 / nr)
        row = candidates_by_id[tid]
        dom = st["domain"]
        if 3 <= np8 <= 5:
            core_3_5.append(row)
            pure_2_5_by_dom[dom].append((0, row))  # priority 0 = strict 3-5/8 core
        elif np8 == 2:
            pure_2_5_by_dom[dom].append((1, row))  # priority 1 = 2/8 hard frontier (NO 6/8!)

    # Strict 2..5/8 balanced pool (RetroGen #1 priority, zero 6/8!)
    target_caps = {
        "retrogen": 180,
        "bix_notebook": 140,
        "lab_reasoning": 115,
        "molbio": 45,
        "biolab": 35,
    }
    balanced_all: list[dict] = []
    chosen_stats: Counter[str] = Counter()
    chosen_npass: Counter[int] = Counter()
    for dom, cap in target_caps.items():
        items = pure_2_5_by_dom.get(dom, [])
        core_items = [r for prio, r in items if prio == 0]
        hard2_items = [r for prio, r in items if prio == 1]
        rng.shuffle(core_items)
        rng.shuffle(hard2_items)
        picked = core_items[:cap]
        if len(picked) < cap:
            picked.extend(hard2_items[: cap - len(picked)])
        for r in picked:
            tid = json.loads(r["answer"])["task_id"]
            st = task_stats[tid]
            np8 = round(int(st["n_pass"]) * 8 / max(1, int(st["n_rollouts"])))
            chosen_stats[dom] += 1
            chosen_npass[np8] += 1
            balanced_all.append(r)

    rng.shuffle(balanced_all)
    # Split off ~36 stratified 2..5/8 eval tasks for in-training eval every 15 steps!
    eval_rows: list[dict] = []
    train_rows: list[dict] = []
    eval_quota = {"retrogen": 12, "bix_notebook": 10, "lab_reasoning": 8, "molbio": 3, "biolab": 3}
    eval_taken: Counter[str] = Counter()
    for r in balanced_all:
        dom = json.loads(r["answer"])["domain"]
        if eval_taken[dom] < eval_quota.get(dom, 0):
            eval_rows.append(r)
            eval_taken[dom] += 1
        else:
            train_rows.append(r)

    rng.shuffle(core_3_5)
    (output_dir / "train_core_3_5.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in core_3_5) + "\n", encoding="utf-8")
    (output_dir / "train_pure_2_5_stage6.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    (output_dir / "train_balanced_stage6.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    (output_dir / "eval_stratified_stage6.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8")

    n_core_in_bal = sum(chosen_npass[k] for k in (3, 4, 5))
    total_bal = max(1, len(balanced_all))
    summary = {
        "total_calibrated_tasks_ge6": sum(1 for st in task_stats.values() if int(st["n_rollouts"]) >= 6),
        "strict_core_3_5_total": len(core_3_5),
        "pure_2_5_total": len(balanced_all),
        "train_pure_2_5_count": len(train_rows),
        "eval_stratified_count": len(eval_rows),
        "in_core_3_5_pct_of_pure_2_5": round(100.0 * n_core_in_bal / total_bal, 1),
        "pure_2_5_by_domain": dict(chosen_stats),
        "pure_2_5_n_pass_dist": {str(k): v for k, v in sorted(chosen_npass.items())},
    }
    (output_dir / "curation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


@app.local_entrypoint()
def main(
    candidates_path: str = "/tmp/stage6_candidates/candidates.jsonl",
    base_url: str = "",
    model: str = "gemma-4-26b-a4b-stage3-step55",
    phase: str = "scout",
    n_rollouts: int = 8,
    scout_per_slice: int = 3,
    concurrency: int = 64,
    output_dir: str = "/tmp/stage6_calibration",
    gold_slices_json: str = "",
    max_total_usd: float = 78.0,
    target_pure_2_5: int = 450,
) -> None:
    api_key = os.environ.get("MODAL_VLLM_API_KEY", "")
    assert base_url, "Pass --base-url https://<profile>--gemma4-vllm-server-serve.us-east.modal.run/v1"
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = [json.loads(l) for l in Path(candidates_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    by_id = {json.loads(r["answer"])["task_id"]: r for r in all_rows}
    # Also load original scout candidates if present so scout 2-5/8 tasks are always preserved!
    orig_cand = Path("/tmp/stage6_candidates/candidates.jsonl")
    if orig_cand.exists() and orig_cand != Path(candidates_path):
        for l in orig_cand.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                tid = json.loads(r["answer"])["task_id"]
                by_id.setdefault(tid, r)

    # Load incremental already-completed rollouts
    rollouts_file = out_dir / "rollouts.jsonl"
    done_pairs: set[tuple[str, int]] = set()
    rollouts_by_tid: dict[str, list[dict]] = defaultdict(list)
    if rollouts_file.exists():
        for line in rollouts_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["task_id"], int(r["rollout_idx"]))
            if key not in done_pairs:
                done_pairs.add(key)
                rollouts_by_tid[r["task_id"]].append(r)

    def _run_jobs(jobs: list[tuple[dict, int]], conc: int, label: str) -> None:
        if not jobs:
            return
        t0 = time.monotonic()
        completed = 0
        print(f"  [{label}] launching {len(jobs)} rollouts (conc={conc})...", flush=True)
        with rollouts_file.open("a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=conc) as pool:
                futs = [
                    pool.submit(run_one_rollout.remote, row, base_url, api_key, model, ridx)
                    for row, ridx in jobs
                ]
                for fut in as_completed(futs):
                    try:
                        res = fut.result(timeout=760)
                    except Exception as exc:
                        print(f"  [warn] rollout future error: {exc}", flush=True)
                        continue
                    key = (res["task_id"], int(res["rollout_idx"]))
                    if key not in done_pairs:
                        done_pairs.add(key)
                        fout.write(json.dumps(res) + "\n")
                        fout.flush()
                        rollouts_by_tid[res["task_id"]].append(res)
                    completed += 1
                    if completed % 80 == 0 or completed == len(jobs):
                        print(f"    [{label}] {completed}/{len(jobs)} ({time.monotonic() - t0:.0f}s)", flush=True)

    def _count_pure_2_5() -> tuple[int, dict]:
        dom_c: Counter[str] = Counter()
        for tid, rl in rollouts_by_tid.items():
            if len(rl) < 6 or tid not in by_id:
                continue
            np8 = round(sum(1 for x in rl if x["passed"]) * 8 / len(rl))
            if 2 <= np8 <= 5:
                dom_c[rl[0]["domain"]] += 1
        return sum(dom_c.values()), dict(dom_c)

    if phase == "full_4to8":
        # 1. Fast 1-turn lab_reasoning FIRST (< $2 for all 440 tasks!)
        rng_shuf = random.Random(202606)
        by_dom_rows: dict[str, list[dict]] = defaultdict(list)
        for r in all_rows:
            a = json.loads(r["answer"])
            tid = a["task_id"]
            # Skip tasks already fully screened (either >=6 rollouts or early-stopped 0/4 or 4/4)
            rl = rollouts_by_tid.get(tid, [])
            if len(rl) >= 6:
                continue
            if len(rl) >= 4:
                np4 = sum(1 for x in rl if x["passed"])
                if np4 == 0 or np4 == 4:
                    continue
            by_dom_rows[a["domain"]].append(r)
        for d in by_dom_rows:
            rng_shuf.shuffle(by_dom_rows[d])

        # Stage A: All lab_reasoning (1-turn, super fast at conc=96!)
        lab_rows = by_dom_rows.pop("lab_reasoning", [])
        if lab_rows:
            jobs_a = [(r, ridx) for r in lab_rows for ridx in range(4) if (json.loads(r["answer"])["task_id"], ridx) not in done_pairs]
            _run_jobs(jobs_a, conc=96, label="LAB Pass-A (4-rollout screen)")
            survivors_lab = [
                r for r in lab_rows
                if 1 <= sum(1 for x in rollouts_by_tid.get(json.loads(r["answer"])["task_id"], []) if x["passed"]) <= 3
                and len(rollouts_by_tid.get(json.loads(r["answer"])["task_id"], [])) >= 3
            ]
            jobs_b = [(r, ridx) for r in survivors_lab for ridx in range(4, 8) if (json.loads(r["answer"])["task_id"], ridx) not in done_pairs]
            _run_jobs(jobs_b, conc=96, label=f"LAB Pass-B (confirm {len(survivors_lab)} survivors)")
            n25, d25 = _count_pure_2_5()
            usd = _get_modal_month_usd()
            print(f"=== After LAB: pure_2_5={n25} {d25} | modal_usd=${usd:.2f} / ${max_total_usd:.2f} ===", flush=True)

        # Stage B: Interleaved multi-turn chunks (RetroGen #1 priority + BixBench + MolBio + BioLab)
        chunk_mix = [("retrogen", 22), ("bix_notebook", 16), ("molbio", 6), ("biolab", 4)]
        chunk_idx = 0
        while any(by_dom_rows.values()):
            usd = _get_modal_month_usd()
            n25, d25 = _count_pure_2_5()
            if usd >= max_total_usd:
                print(f"[BUDGET GUARD] Reached ${usd:.2f} >= ${max_total_usd:.2f} cap! Stopping cleanly with {n25} pure 2-5/8 tasks.", flush=True)
                break
            if n25 >= target_pure_2_5:
                print(f"[TARGET REACHED] Hit {n25} >= {target_pure_2_5} pure 2-5/8 tasks (${usd:.2f})! Stopping cleanly.", flush=True)
                break
            chunk: list[dict] = []
            for dom, take in chunk_mix:
                lst = by_dom_rows.get(dom, [])
                chunk.extend(lst[:take])
                by_dom_rows[dom] = lst[take:]
            if not chunk:
                # Drain any remaining multi-turn domain
                for dom in list(by_dom_rows.keys()):
                    lst = by_dom_rows[dom]
                    chunk.extend(lst[:48])
                    by_dom_rows[dom] = lst[48:]
                    if chunk:
                        break
            if not chunk:
                break
            chunk_idx += 1
            jobs_a = [(r, ridx) for r in chunk for ridx in range(4) if (json.loads(r["answer"])["task_id"], ridx) not in done_pairs]
            _run_jobs(jobs_a, conc=concurrency, label=f"Chunk-{chunk_idx} Pass-A ({len(chunk)} tasks x4)")
            survivors = []
            for r in chunk:
                tid = json.loads(r["answer"])["task_id"]
                rl = rollouts_by_tid.get(tid, [])
                if len(rl) >= 3:
                    np4 = sum(1 for x in rl if x["passed"])
                    if 1 <= np4 <= 3:
                        survivors.append(r)
            usd_mid = _get_modal_month_usd()
            if usd_mid < max_total_usd + 1.5 and survivors:
                jobs_b = [(r, ridx) for r in survivors for ridx in range(4, 8) if (json.loads(r["answer"])["task_id"], ridx) not in done_pairs]
                _run_jobs(jobs_b, conc=concurrency, label=f"Chunk-{chunk_idx} Pass-B ({len(survivors)}/{len(chunk)} survived -> x8)")
            n25, d25 = _count_pure_2_5()
            usd_end = _get_modal_month_usd()
            print(f"=== After Chunk-{chunk_idx}: pure_2_5={n25} {d25} | modal_usd=${usd_end:.2f} / ${max_total_usd:.2f} ===", flush=True)
    else:
        if phase == "scout":
            slice_counts: Counter[str] = Counter()
            selected_rows = []
            for row in all_rows:
                a = json.loads(row["answer"])
                sk = f"{a['domain']}:{a['family']}:d{a['difficulty']}"
                if slice_counts[sk] < scout_per_slice:
                    selected_rows.append(row)
                    slice_counts[sk] += 1
        else:
            allowed_slices: set[str] | None = None
            if gold_slices_json and Path(gold_slices_json).exists():
                allowed_slices = set(json.loads(Path(gold_slices_json).read_text())["gold_slices"])
            selected_rows = []
            for row in all_rows:
                a = json.loads(row["answer"])
                sk = f"{a['domain']}:{a['family']}:d{a['difficulty']}"
                if allowed_slices is None or sk in allowed_slices:
                    selected_rows.append(row)

        jobs = [
            (row, ridx)
            for row in selected_rows
            for ridx in range(n_rollouts)
            if (json.loads(row["answer"])["task_id"], ridx) not in done_pairs
        ]
        _run_jobs(jobs, conc=concurrency, label=f"Stage6 {phase.upper()}")

    # Aggregate per-task & per-slice metrics
    task_stats: dict[str, dict] = {}
    slice_agg: dict[str, dict] = defaultdict(lambda: {"n_tasks": 0, "n_rollouts": 0, "n_pass": 0, "n_sub": 0, "in_core_3_5": 0, "in_band_2_6": 0})
    for tid, rlist in rollouts_by_tid.items():
        if not rlist:
            continue
        r0 = rlist[0]
        np = sum(1 for x in rlist if x["passed"])
        ns = sum(1 for x in rlist if x["submitted"])
        nr = len(rlist)
        sk = f"{r0['domain']}:{r0['family']}:d{r0['difficulty']}"
        task_stats[tid] = {
            "task_id": tid,
            "domain": r0["domain"],
            "family": r0["family"],
            "difficulty": r0["difficulty"],
            "n_rollouts": nr,
            "n_pass": np,
            "n_sub": ns,
            "pass_rate": round(np / max(1, nr), 4),
            "in_core_3_5": 3 <= np <= 5,
            "in_band_2_6": 2 <= np <= 6,
        }
        sa = slice_agg[sk]
        sa["n_tasks"] += 1
        sa["n_rollouts"] += nr
        sa["n_pass"] += np
        sa["n_sub"] += ns
        if 3 <= np <= 5:
            sa["in_core_3_5"] += 1
        if 2 <= np <= 6:
            sa["in_band_2_6"] += 1

    gold_slices = []
    slice_summary = {}
    print("\n=== SLICE SUMMARY ===", flush=True)
    for sk in sorted(slice_agg):
        sa = slice_agg[sk]
        p1 = 100.0 * sa["n_pass"] / max(1, sa["n_rollouts"])
        sub1 = 100.0 * sa["n_sub"] / max(1, sa["n_rollouts"])
        band_pct = 100.0 * sa["in_band_2_6"] / max(1, sa["n_tasks"])
        verdict = "GOLD" if (10.0 <= p1 <= 85.0 or band_pct >= 33.0) else ("TOO_HARD" if p1 < 10.0 else "TOO_EASY")
        if verdict == "GOLD":
            gold_slices.append(sk)
        slice_summary[sk] = {
            "n_tasks": sa["n_tasks"],
            "pass1_pct": round(p1, 1),
            "submit_pct": round(sub1, 1),
            "in_core_3_5": sa["in_core_3_5"],
            "in_band_2_6": sa["in_band_2_6"],
            "verdict": verdict,
        }
        print(f"  {sk:50s} | p@1={p1:5.1f}% | sub={sub1:5.1f}% | 3-5/8={sa['in_core_3_5']}/{sa['n_tasks']} | 2-6/8={sa['in_band_2_6']}/{sa['n_tasks']} -> {verdict}", flush=True)

    (out_dir / "slice_summary.json").write_text(json.dumps({"gold_slices": gold_slices, "slices": slice_summary}, indent=2) + "\n", encoding="utf-8")
    (out_dir / "task_stats.json").write_text(json.dumps(task_stats, indent=2) + "\n", encoding="utf-8")

    cur_summary = curate_stage6_pools(by_id, task_stats, out_dir)
    print("\n=== STAGE 6 CURATION SUMMARY ===", flush=True)
    print(json.dumps(cur_summary, indent=2), flush=True)
