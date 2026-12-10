#!/usr/bin/env python3
"""Fast pass@8 GRPO-band calibration on Modal for ALL 7 new Stage 5 V6 families on @stage4b-step5.

Calibrates (exact Halo BioChemEnvironment tool schemas, compact notebook output, & verifiers):
  - BixBench R v11 (2 families x d1/d2/d3): bix_v11_r_ancova_interaction, bix_v11_r_deseq_spearman_qc
  - MolBio V7 (3 families x d1/d2/d3): molbio_prime_base_edit, molbio_silent_rs_mutagenesis, molbio_qpcr_taqman
  - RetroGen V6 (2 families x d2): retro_convergent_depth (3-step LLS<=2), retro_forward_bugfix_hard (3-step surgical repair)
"""

from __future__ import annotations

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

app = modal.App("stage5-v6-pass8-calibration")
train_vol = modal.Volume.from_name("halo-bio-train", create_if_missing=True)

calib_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("r-base-core")
    .pip_install("numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "biopython", "rdkit")
)
if modal.is_local():
    calib_image = calib_image.add_local_dir(str(REPO_ROOT / "bio_posttrain"), remote_path="/workspace/bio_posttrain")


BIX_TOOLS = [
    {"type": "function", "function": {"name": "list_workdir", "description": "Recursively lists the contents of the working directory as JSON.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "edit_cell", "description": "Append or edit a Python (or %%bash) notebook cell and re-execute.", "parameters": {"type": "object", "properties": {"contents": {"type": "string"}, "idx": {"type": "integer"}}, "required": ["contents"]}}},
    {"type": "function", "function": {"name": "submit_answer", "description": "Submit your final concise computed answer.", "parameters": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}}},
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


def _chat(base_url: str, api_key: str, model: str, messages: list[dict], tools: list[dict], temperature: float = 0.9) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": temperature,
        "max_tokens": 3072,
        "chat_template_kwargs": {"reasoning_effort": "low", "enable_thinking": True},
        "extra_body": {"thinking_token_budget": 2048},
    }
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
        except Exception as exc:
            if attempt == 2:
                raise
            time.sleep(2 + attempt * 2)
    raise RuntimeError("unreachable")


def _run_nb_cells(cells: list[str], cwd: Path, active_idx: int) -> str:
    runner = (
        "import json, subprocess, sys, traceback, io, contextlib\n"
        "cells = json.loads(open('_nb_cells.json').read())\n"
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
        "    buf = io.StringIO(); err = ''\n"
        "    try:\n"
        "        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):\n"
        "            exec(compile(s, f'<cell_{idx}>', 'exec'), ns, ns)\n"
        "    except Exception:\n"
        "        err = traceback.format_exc()[-1200:]\n"
        "    outputs.append({'idx': idx, 'out': buf.getvalue()[:2200], 'err': err})\n"
        "open('_nb_outputs.json', 'w').write(json.dumps(outputs))\n"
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
        for i, src in enumerate(cells):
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


@app.function(
    image=calib_image,
    cpu=2.0,
    memory=4096,
    timeout=600,
    volumes={"/data": train_vol},
)
def run_one_rollout(
    spec: dict,
    base_url: str,
    api_key: str,
    model: str,
    rollout_idx: int,
    max_turns: int = 10,
) -> dict:
    sys.path.insert(0, "/workspace")
    sys.path.insert(0, "/workspace/bio_posttrain/envs/biolab")
    sys.path.insert(0, "/workspace/bio_posttrain/envs/molbio")

    domain = spec["domain"]
    family = spec["family"]
    diff = int(spec["difficulty"])
    seed = int(spec["seed"])
    t0 = time.monotonic()

    passed = False
    submitted = False
    detail = "not_submitted"
    turns_used = 0
    wdir = Path(tempfile.mkdtemp(prefix=f"cal_{domain}_{family}_"))

    try:
        if domain == "bix_notebook":
            from biolab_bix_r_v11 import BIX_R_V11_GENERATORS
            import ast

            meta = BIX_R_V11_GENERATORS[family](seed=seed, difficulty=diff, out_dir=wdir)
            prompt = (
                "Here is the bioinformatics research question you need to address using a Jupyter notebook:\n\n"
                f"<question>\n{meta['question']}\n</question>\n\n"
                "Workflow:\n1. Call `list_workdir` to inspect all workspace files.\n"
                "2. Use `edit_cell` to write small, clean Python or R (`%%bash` with `Rscript`) code cells.\n"
                "3. Once verified, call `submit_answer` with your concise computed answer."
            )
            messages = [
                {"role": "system", "content": "You are an expert computational biologist and biostatistician working in a Jupyter notebook."},
                {"role": "user", "content": prompt},
            ]
            cells: list[str] = []
            for t in range(1, max_turns + 1):
                turns_used = t
                resp = _chat(base_url, api_key, model, messages, BIX_TOOLS)
                msg = resp["choices"][0]["message"]
                am = {"role": "assistant", "content": msg.get("content") or ""}
                tcs = msg.get("tool_calls") or []
                if tcs:
                    am["tool_calls"] = tcs
                messages.append(am)
                if not tcs:
                    messages.append({"role": "user", "content": "Call a tool (`list_workdir`, `edit_cell`, or `submit_answer`)."})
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
                    elif fn == "submit_answer":
                        ans = str(args.get("answer") or "").strip()
                        if not ans:
                            out = "Error: answer must be non-empty."
                        else:
                            submitted = True
                            em = meta.get("eval_mode", "str_verifier")
                            ideal = str(meta["ideal"])
                            if em == "range_verifier":
                                lo, hi = ast.literal_eval(ideal)
                                nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", ans.replace(",", ""))
                                if nums and float(lo) <= float(nums[-1]) <= float(hi):
                                    passed, detail = True, "range_exact"
                                else:
                                    detail = f"range_miss({ans})"
                            else:
                                nums = re.findall(r"\b\d+\b", ans)
                                if ans.strip() == ideal or (len(nums) == 1 and nums[0] == ideal):
                                    passed, detail = True, "str_exact"
                                else:
                                    detail = f"str_miss({ans}!={ideal})"
                            out = f"Submitted: {ans}"
                            done_ep = True
                    else:
                        out = f"Unknown tool: {fn}"
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "name": fn, "content": out})
                if done_ep:
                    break

        elif domain == "molbio":
            import molbio_v7_stage5 as mv7

            task = mv7.build_task(family, diff, seed)
            payload = {k: v for k, v in task.items() if k != "prompt"}
            (wdir / "task_data.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
            messages = [
                {"role": "system", "content": "You are an expert molecular biologist. Inspect `task_data.json` via `run_python`, test with `evaluate_design` (max 4 calls), and finalize with `submit_design`."},
                {"role": "user", "content": task["prompt"]},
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
                            detail = "pass" if passed else str(res.get("failed_checks"))[:120]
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
            from rdkit import Chem, RDLogger
            from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

            RDLogger.DisableLog("rdApp.*")
            rdir = Path("/data/hf_jobs_cache/retrogen_v1")
            stock = set(x.strip() for x in (rdir / "stock_canonical.txt").read_text().splitlines() if x.strip())
            raw_tpls = json.loads((rdir / "top_templates.json").read_text())
            tpls = [(t["smarts"], t["freq"], AllChem.ReactionFromSmarts(t["smarts"])) for t in raw_tpls[:600]]
            v6p = json.loads((rdir / "v6_retro_pools.json").read_text())
            hp = json.loads((rdir / "hardened_ludo_pools.json").read_text())

            def canon(s: str) -> str | None:
                m = Chem.MolFromSmiles(s.strip()) if s else None
                return Chem.MolToSmiles(m, canonical=True) if m else None

            if family == "retro_convergent_depth":
                pool = v6p["retro_convergent_depth"]
                task = pool[int(spec["task_idx"]) % len(pool)]
                search_cap = 6
                prompt = (
                    f"Plan a complete, valid **convergent** multi-step retrosynthetic route (>= 3 reaction steps, "
                    f"longest linear sequence LLS <= 2 so at least two branches converge) from purchasable stock "
                    f"building blocks for:\n\nTarget SMILES: `{task['target_smiles']}`\n\n"
                    "Stock status is hidden in `search_disconnections`; verify leaves with `check_stock` / `validate_disconnection` "
                    "and finish with `emit_route`."
                )
            else:
                # retro_forward_bugfix_hard
                pool = hp["retro_curriculum_3step_hard"]
                idx_b = int(spec["task_idx"]) % len(pool)
                task = dict(pool[idx_b])
                steps = task["reference_steps"]
                broken = [dict(s) for s in steps]
                ci = 1 + (idx_b % (len(broken) - 1))
                rcs = list(broken[ci]["reactants"])
                rcs[-1] = "C1CCCCC1N(=O)=O" if (idx_b % 2 == 0) else (rcs[-1] + "I")
                broken[ci] = {"product": broken[ci]["product"], "reactants": rcs}
                search_cap = 4
                prompt = (
                    f"Diagnose and repair the broken 3-step retrosynthetic route for target `{task['target_smiles']}`.\n"
                    f"Broken candidate route JSON:\n```json\n{json.dumps(broken, indent=2)}\n```\n"
                    f"One branch contains a chemistry/stock error. With at most {search_cap} `search_disconnections` calls, "
                    "verify each step with `validate_disconnection` and `check_stock`, fix the broken branch, and submit the "
                    "complete repaired route via `emit_route`."
                )

            target = task["target_smiles"]
            ref_steps = task["reference_steps"]
            cut_cache: dict[str, list[dict]] = {}
            searches = 0

            def search_cuts(psmi: str, max_r: int = 3) -> dict:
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
                                        ok = False; break
                                    rcs.append(rc)
                                k = tuple(sorted(rcs))
                                if ok and k not in seen:
                                    seen.add(k)
                                    cuts.append({"reactants": list(k), "patent_freq": freq})
                            except Exception:
                                continue
                        if len(cuts) >= 16:
                            break
                    cut_cache[cs] = cuts
                return {"product": cs, "candidates": cut_cache[cs][: min(3, max(1, int(max_r)))]}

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
                    search_cuts(pc, 16)
                    ok = any(sorted(c["reactants"]) == key for c in cut_cache.get(pc, []))
                ss = {r: (r in stock) for r in rcs}
                return {"valid": ok, "product": pc, "reactants": rcs, "stock_status": ss, "all_in_stock": all(ss.values())}

            messages = [
                {"role": "system", "content": "You are an expert organic retrosynthesis chemist. Always verify steps and stock leaves before calling `emit_route`."},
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
                        out = json.dumps({"valid": bool(cs), "canonical_smiles": cs, "in_stock": bool(cs and cs in stock)})
                    elif fn == "check_stock":
                        out = json.dumps({s: {"canonical": canon(s), "in_stock": bool(canon(s) and canon(s) in stock)} for s in (args.get("smiles_list") or [])[:25]})
                    elif fn == "search_disconnections":
                        if searches >= search_cap:
                            out = f"search_disconnections exhausted (cap={search_cap})."
                        else:
                            searches += 1
                            out = json.dumps(search_cuts(str(args.get("smiles", "")), int(args.get("max_results") or 3)))[:3000]
                    elif fn == "validate_disconnection":
                        out = json.dumps(val_step(str(args.get("target_smiles", "")), [str(x) for x in (args.get("reactant_smiles") or [])]))
                    elif fn == "emit_route":
                        submitted = True
                        try:
                            parsed = json.loads(args.get("route_json", "[]")) if isinstance(args.get("route_json"), str) else args.get("route_json")
                            steps_in = parsed.get("steps") if isinstance(parsed, dict) else parsed
                            p2s = {}
                            ok_all = bool(isinstance(steps_in, list) and steps_in)
                            for s_in in (steps_in or []):
                                v = val_step(s_in.get("product", ""), s_in.get("reactants") or [])
                                if not v["valid"]:
                                    ok_all, detail = False, "invalid_cut"; break
                                p2s[v["product"]] = v
                            if ok_all and target not in p2s:
                                ok_all, detail = False, "target_missing"
                            if ok_all:
                                vis = set()
                                def dfs(m: str) -> str | None:
                                    if m in vis: return "cycle"
                                    if m in p2s:
                                        vis.add(m)
                                        for rc in p2s[m]["reactants"]:
                                            e = dfs(rc)
                                            if e: return e
                                        vis.remove(m)
                                        return None
                                    return None if m in stock else "non_stock_leaf"
                                err = dfs(target)
                                if err:
                                    detail = err
                                elif family == "retro_convergent_depth":
                                    def dd(m: str) -> int:
                                        return 0 if m not in p2s else 1 + max((dd(rc) for rc in p2s[m]["reactants"]), default=0)
                                    lls = dd(target)
                                    if len(p2s) < 3 or lls > 2:
                                        detail = f"non_convergent(n={len(p2s)},lls={lls})"
                                    else:
                                        passed, detail = True, "pass"
                                else:
                                    passed, detail = True, "pass"
                        except Exception as exc:
                            detail = f"parse_err:{exc}"
                        out = "Route recorded."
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
        "domain": domain,
        "family": family,
        "difficulty": diff,
        "seed": seed,
        "task_idx": spec.get("task_idx"),
        "rollout_idx": rollout_idx,
        "passed": passed,
        "submitted": submitted,
        "turns": turns_used,
        "detail": detail,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }


@app.local_entrypoint()
def main(
    base_url: str,
    model: str = "google/gemma-4-26b-a4b-it",
    output_path: str = "/home/remy/halo-private/bio_posttrain/reports/stage5_v6_pass8_calibration.json",
    n_tasks_per_slice: int = 3,
    n_rollouts: int = 8,
    concurrency: int = 48,
) -> None:
    api_key = os.environ.get("MODAL_VLLM_API_KEY", "")
    assert api_key, "MODAL_VLLM_API_KEY missing"

    jobs: list[tuple[dict, int]] = []
    # 2 BixBench R v11 families x d1/d2/d3
    for fam in ("bix_v11_r_ancova_interaction", "bix_v11_r_deseq_spearman_qc"):
        for d in (1, 2, 3):
            for ti in range(n_tasks_per_slice):
                spec = {"domain": "bix_notebook", "family": fam, "difficulty": d, "seed": 75000 + d * 100 + ti}
                for r in range(n_rollouts):
                    jobs.append((spec, r))
    # 3 MolBio V7 families x d1/d2/d3
    for fam in ("molbio_prime_base_edit", "molbio_silent_rs_mutagenesis", "molbio_qpcr_taqman"):
        for d in (1, 2, 3):
            for ti in range(n_tasks_per_slice):
                spec = {"domain": "molbio", "family": fam, "difficulty": d, "seed": 76000 + d * 100 + ti}
                for r in range(n_rollouts):
                    jobs.append((spec, r))
    # 2 RetroGen V6 families (use task_idx 85..87 or 180..185 disjoint from train!)
    for fam, start_idx in (("retro_convergent_depth", 85), ("retro_forward_bugfix_hard", 180)):
        for ti in range(n_tasks_per_slice * 2):  # 6 tasks x 8 rollouts = 48 rollouts each!
            spec = {"domain": "retrogen", "family": fam, "difficulty": 2, "seed": 77000 + ti, "task_idx": start_idx + ti}
            for r in range(n_rollouts):
                jobs.append((spec, r))

    print(f"Launching Stage 5 V6 pass@8 calibration: {len(jobs)} rollouts across 7 new families (conc={concurrency})...", flush=True)
    t0 = time.monotonic()
    results = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = {pool.submit(run_one_rollout.remote, spec, base_url, api_key, model, ridx): (spec, ridx) for spec, ridx in jobs}
        for fut in as_completed(futs):
            spec, ridx = futs[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                results.append({
                    "domain": spec["domain"],
                    "family": spec["family"],
                    "difficulty": int(spec["difficulty"]),
                    "seed": int(spec["seed"]),
                    "task_idx": spec.get("task_idx"),
                    "rollout_idx": ridx,
                    "passed": False,
                    "submitted": False,
                    "turns": 0,
                    "detail": f"modal_err:{type(exc).__name__}",
                    "elapsed_sec": 600.0,
                })
            if len(results) % 48 == 0 or len(results) == len(jobs):
                n_p = sum(1 for x in results if x["passed"])
                print(f"  [{len(results)}/{len(jobs)}] pass@1={100*n_p/len(results):.1f}% t={time.monotonic()-t0:.0f}s", flush=True)

    # Aggregate by (domain, family, difficulty)
    by_slice: dict[str, list[dict]] = defaultdict(list)
    for x in results:
        by_slice[f"{x['domain']}:{x['family']}:d{x['difficulty']}"].append(x)

    summary = {}
    print("\n=== STAGE 5 V6 PASS@8 CALIBRATION SUMMARY ===", flush=True)
    for key in sorted(by_slice):
        rows = by_slice[key]
        by_task = defaultdict(list)
        for x in rows:
            by_task[(x["seed"], x.get("task_idx"))].append(x["passed"])
        pass1 = 100.0 * sum(x["passed"] for x in rows) / len(rows)
        pass8 = 100.0 * sum(1 for vs in by_task.values() if any(vs)) / len(by_task)
        in_band = 100.0 * sum(1 for vs in by_task.values() if 1 <= sum(vs) <= len(vs) - 2) / len(by_task)
        sub = 100.0 * sum(x["submitted"] for x in rows) / len(rows)
        verdict = "GOLD" if (12.5 <= pass1 <= 75.0) else ("TOO_EASY" if pass1 > 75.0 else "TOO_HARD")
        summary[key] = {
            "n_rollouts": len(rows),
            "pass1_pct": round(pass1, 1),
            "pass8_pct": round(pass8, 1),
            "in_band_pct": round(in_band, 1),
            "submit_pct": round(sub, 1),
            "verdict": verdict,
        }
        print(f"  {key:52s} | pass@1={pass1:5.1f}% | pass@8={pass8:5.1f}% | inBand={in_band:5.1f}% | sub={sub:5.1f}% | {verdict}", flush=True)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps({"elapsed_sec": round(time.monotonic() - t0, 1), "summary": summary, "rows": results}, indent=2), encoding="utf-8")
    print(f"Saved report to {output_path}", flush=True)
