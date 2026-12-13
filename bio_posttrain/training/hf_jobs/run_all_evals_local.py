#!/usr/bin/env python3
"""Local 23-vCPU evaluator for MolBio (54 eps), RetroGen (54 eps), RetroBench-150, and BixBench on HF Jobs `h200`.

Runs directly against a local vLLM server (`http://127.0.0.1:8000/v1`) inside the HF Job container
with ZERO Modal dependency and ZERO external GPU overhead.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from functools import partial
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "bio_posttrain" / "eval"))

from bio_posttrain.training.halo_bio_env import (  # noqa: E402
    _atom_economy,
    _canon,
    load_molbio_modules,
    load_retrogen_runtime,
)
from heldout_manifest import build_heldout_manifest  # noqa: E402


def _chat(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    tools: list[dict] | None,
    temperature: float,
    max_tokens: int,
    reasoning_effort: str,
    seed: int | None = None,
    thinking_token_budget: int = 0,
) -> dict:
    headers = {"Content-Type": "application/json"}
    eff_key = api_key or os.environ.get("_EVAL_API_KEY", "")
    if eff_key:
        headers["Authorization"] = f"Bearer {eff_key}"
    eff_override = os.environ.get("_EVAL_REASONING_EFFORT", "")
    if eff_override:
        reasoning_effort = eff_override
    is_openai = "api.openai.com" in base_url
    is_mistral = "api.mistral.ai" in base_url
    clean_msgs = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages] if (is_openai or is_mistral) else messages
    payload: dict[str, Any] = {
        "model": model,
        "messages": clean_msgs,
        ("max_completion_tokens" if is_openai else "max_tokens"): max_tokens,
    }
    if seed is not None:
        payload["random_seed" if is_mistral else "seed"] = seed
    if tools is not None:
        payload["tools"] = tools
    if is_openai:
        eff = "none" if reasoning_effort in ("off", "none", "") else reasoning_effort
        if tools and eff != "none":
            from bio_posttrain.eval.openai_responses_compat import responses_chat_completion
            return responses_chat_completion(base_url, eff_key, model, clean_msgs, tools, max_tokens, eff)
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
        if reasoning_effort and reasoning_effort != "off":
            payload["reasoning_effort"] = reasoning_effort
            payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": reasoning_effort}
            if thinking_token_budget > 0:
                payload["thinking_token_budget"] = thinking_token_budget
        elif "nebius.com" not in base_url:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

    data = json.dumps(payload).encode("utf-8")
    url = f"{base_url.rstrip('/')}/chat/completions"
    last_err = None
    for attempt in range(9):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            if "choices" in body and body["choices"]:
                msg = body["choices"][0].get("message") or {}
                if isinstance(msg.get("content"), list):
                    msg["content"] = "".join(b.get("text", "") for b in msg["content"] if isinstance(b, dict) and b.get("type") == "text")
                return body
            last_err = f"Empty choices: {str(body)[:200]}"
            time.sleep(2 * (attempt + 1))
        except urllib.error.HTTPError as e:
            err_txt = e.read().decode("utf-8", errors="replace")[:300]
            last_err = f"HTTP {e.code}: {err_txt}"
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(25, 1.5 * (2 ** attempt)))
                continue
            raise RuntimeError(last_err) from e
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(min(15, 2 * (attempt + 1)))
    raise RuntimeError(f"Chat failed: {last_err}")


def _run_cmd(cmd: list[str], cwd: Path, timeout_sec: int = 45) -> str:
    env = os.environ.copy()
    env["TMPDIR"] = str(cwd / ".tmp")
    (cwd / ".tmp").mkdir(exist_ok=True)
    proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace", start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout_sec)
        res = f"exit_code={proc.returncode}\n"
        if out:
            res += f"STDOUT:\n{out[:2500]}\n"
        if err:
            res += f"STDERR:\n{err[:1200]}\n"
        return res
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()
        return f"exit_code=124\nSTDERR:\nCommand timed out after {timeout_sec}s.\n"


# ---------------------------------------------------------------------------
# 1. MolBio Held-Out (18 tasks x 3 seeds = 54 eps)
# ---------------------------------------------------------------------------

MOLBIO_TOOLS = [
    {"type": "function", "function": {"name": "run_python", "description": "Execute Python code in the working directory containing task_data.json.", "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}},
    {"type": "function", "function": {"name": "evaluate_design", "description": "Evaluate candidate design_json (budget 4).", "parameters": {"type": "object", "properties": {"design_json": {"type": "string"}}, "required": ["design_json"]}}},
    {"type": "function", "function": {"name": "submit_design", "description": "Submit final design_json.", "parameters": {"type": "object", "properties": {"design_json": {"type": "string"}}, "required": ["design_json"]}}},
]

MOLBIO_SYS = (
    "You are an expert molecular and synthetic biologist. Read `task_data.json` via `run_python`, "
    "design and verify candidates with `evaluate_design` (budget 4), then call `submit_design` with your final `design_json`."
)


def eval_molbio(base_url: str, model: str, out_dir: Path, seeds: list[int], concurrency: int = 24, max_turns: int = 20, max_tokens: int = 8192, thinking_token_budget: int = 6144) -> dict:
    manifest = [t for t in build_heldout_manifest() if t.suite == "molbio"]
    mods = load_molbio_modules()
    mc = mods["core"]

    def _one(spec, eval_seed: int) -> dict:
        fam, diff, tseed = spec.family, spec.difficulty, spec.index
        if fam in (mods["v4"].ENV_NAME, mods["v5"].ENV_NAME):
            ver = mods["v4"] if fam == mods["v4"].ENV_NAME else mods["v5"]
            task = ver.build_task(mc._build_task("pcr_primer_design", diff, tseed), tseed)
            eval_fn = partial(ver.evaluate_design, base_verifier=mc._evaluate_molbio_design)
        elif fam == mods["v3"].ENV_NAME:
            task = mods["v3"].build_task(fam, diff, tseed)
            eval_fn = mods["v3"].evaluate_design
        elif fam in mods["v6"].REMY_V6_ENVS:
            task = mods["v6"].build_task(fam, diff, tseed)
            eval_fn = mods["v6"].evaluate_design
        else:
            task = mc._build_task(fam, diff, tseed)
            eval_fn = mc._evaluate_molbio_design

        wdir = Path(tempfile.mkdtemp(prefix=f"eval_mb_{fam}_"))
        try:
            payload = {k: v for k, v in task.items() if k != "prompt"}
            if fam == "codon_optimization_cloning":
                payload["ecoli_codon_weights"] = mc.ECOLI_CODON_WEIGHTS
                payload["restriction_sites"] = {k: mc.RESTRICTION_SITES[k] for k in task["forbidden_enzymes"]}
            (wdir / "task_data.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
            prompt = task["prompt"].replace("use `inspect_target`", "read `task_data.json` via `run_python`").replace("inspect via `inspect_target`", "read `task_data.json` via `run_python`")
            msgs = [{"role": "system", "content": MOLBIO_SYS}, {"role": "user", "content": prompt}]
            evals_used = 0
            passed = False
            submitted = False
            for turn in range(1, max_turns + 1):
                if turn == max_turns and msgs[-1].get("role") != "user":
                    msgs.append({"role": "user", "content": "FINAL TURN: Call `submit_design` now with your best design_json."})
                try:
                    body = _chat(base_url, "", model, _trim_msgs(msgs, 120000), MOLBIO_TOOLS, 0.7, max_tokens, "low", seed=eval_seed * 100 + turn, thinking_token_budget=thinking_token_budget)
                except Exception:
                    break
                m = body["choices"][0]["message"]
                am = {"role": "assistant", "content": m.get("content") or ""}
                if m.get("reasoning_content"):
                    am["reasoning_content"] = m["reasoning_content"]
                tcs = m.get("tool_calls") or []
                if tcs:
                    am["tool_calls"] = tcs
                msgs.append(am)
                if not tcs:
                    msgs.append({"role": "user", "content": "Use `run_python`, `evaluate_design`, or `submit_design`."})
                    continue
                for tc in tcs:
                    fn = (tc.get("function") or {}).get("name", "")
                    ra = (tc.get("function") or {}).get("arguments", "{}")
                    try:
                        args = json.loads(ra) if isinstance(ra, str) else (ra or {})
                    except Exception:
                        args = {}
                    if fn == "run_python":
                        (wdir / "_s.py").write_text(str(args.get("code", "")), encoding="utf-8")
                        out = _run_cmd([sys.executable, str(wdir / "_s.py")], wdir, 25)
                    elif fn == "evaluate_design":
                        if evals_used >= 4:
                            out = "Budget exhausted; call submit_design."
                        else:
                            evals_used += 1
                            try:
                                d = json.loads(args["design_json"]) if isinstance(args.get("design_json"), str) else args.get("design_json", {})
                                out = json.dumps(eval_fn(task, d))[:3000]
                            except Exception as e:
                                out = f"ERROR: {e}"
                    elif fn == "submit_design":
                        submitted = True
                        try:
                            d = json.loads(args["design_json"]) if isinstance(args.get("design_json"), str) else args.get("design_json", {})
                            ev = eval_fn(task, d)
                            passed = bool(ev.get("all_pass") if "all_pass" in ev else ev.get("passed"))
                        except Exception:
                            passed = False
                        out = "Recorded."
                    else:
                        out = f"Unknown tool: {fn}"
                    msgs.append({"role": "tool", "tool_call_id": tc.get("id", f"c_{turn}"), "name": fn, "content": out})
                    if submitted:
                        break
                if submitted:
                    break
            return {"family": fam, "difficulty": diff, "seed": eval_seed, "passed": int(passed), "submitted": int(submitted)}
        finally:
            shutil.rmtree(wdir, ignore_errors=True)

    jobs = [(spec, s) for s in seeds for spec in manifest]
    rows = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_one, sp, s) for sp, s in jobs]
        for f in as_completed(futs):
            rows.append(f.result())
    n_pass = sum(r["passed"] for r in rows)
    by_d = {}
    for d in sorted({r["difficulty"] for r in rows}):
        sub = [r for r in rows if r["difficulty"] == d]
        by_d[f"d{d}_pct"] = round(100.0 * sum(r["passed"] for r in sub) / len(sub), 2)
    summary = {"suite": "molbio_heldout", "pass": n_pass, "total": len(rows), "pct": round(100.0 * n_pass / len(rows), 2), "submit_rate_pct": round(100.0 * sum(r["submitted"] for r in rows) / len(rows), 2), **by_d}
    (out_dir / "molbio_summary.json").write_text(json.dumps(summary, indent=2))
    print("MOLBIO:", json.dumps(summary), flush=True)
    return summary


# ---------------------------------------------------------------------------
# 2. RetroGen Held-Out (18x3 = 54 eps) & RetroBench-150 Official Test
# ---------------------------------------------------------------------------

RETRO_TOOLS = [
    {"type": "function", "function": {"name": "inspect_molecule", "description": "Inspect SMILES properties & stock status.", "parameters": {"type": "object", "properties": {"smiles": {"type": "string"}}, "required": ["smiles"]}}},
    {"type": "function", "function": {"name": "check_stock", "description": "Check purchasable stock for SMILES list.", "parameters": {"type": "object", "properties": {"smiles_list": {"type": "array", "items": {"type": "string"}}}, "required": ["smiles_list"]}}},
    {"type": "function", "function": {"name": "search_disconnections", "description": "Search patent retrosynthetic disconnections.", "parameters": {"type": "object", "properties": {"smiles": {"type": "string"}, "max_results": {"type": "integer"}}, "required": ["smiles"]}}},
    {"type": "function", "function": {"name": "validate_disconnection", "description": "Validate a single disconnection.", "parameters": {"type": "object", "properties": {"target_smiles": {"type": "string"}, "reactant_smiles": {"type": "array", "items": {"type": "string"}}}, "required": ["target_smiles", "reactant_smiles"]}}},
    {"type": "function", "function": {"name": "emit_route", "description": "Emit final complete synthesis route JSON.", "parameters": {"type": "object", "properties": {"route_json": {"type": "string"}}, "required": ["route_json"]}}},
]

RETRO_SYS = (
    "You are an expert synthetic organic chemist. Use `inspect_molecule`, `check_stock`, "
    "`search_disconnections`, and `validate_disconnection` to plan a valid stock-grounded synthesis route, "
    "then call `emit_route` with `route_json` = JSON list of `{\"product\": ..., \"reactants\": [...]}` steps."
)


def _run_retro_episode(rt: dict, base_url: str, model: str, target_smi: str, prompt: str, excluded: set[str], ref_steps: list[dict], family: str, task_meta: dict, temperature: float, seed: int, hide_stock: bool = False, search_cap: int = 6, max_turns: int = 25, max_tokens: int = 8192, cut_fn=None, thinking_token_budget: int = 6144) -> dict:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors

    def _get_cuts(cs: str) -> list[dict]:
        if cut_fn is not None:
            return cut_fn(cs)
        with rt["lock"]:
            cached = rt["cut_cache"].get(cs)
            if cached is None:
                mp = Chem.MolFromSmiles(cs)
                cuts, seen = [], set()
                for _, freq, rxn in rt["templates"]:
                    try:
                        ps = rxn.RunReactants((mp,), maxProducts=64)
                    except Exception:
                        continue
                    for tup in ps:
                        try:
                            rcs, ok = [], True
                            for m in tup:
                                Chem.SanitizeMol(m)
                                rc = Chem.MolToSmiles(m, canonical=True)
                                if "." in rc or rc == cs:
                                    ok = False
                                    break
                                rcs.append(rc)
                            key = tuple(sorted(rcs))
                            if ok and key not in seen:
                                seen.add(key)
                                cuts.append({"reactants": list(key), "patent_freq": freq, "atom_economy_pct": _atom_economy(cs, list(key))})
                        except Exception:
                            continue
                    if len(cuts) >= 16:
                        break
                rt["cut_cache"][cs] = cuts
                cached = cuts
        return cached

    def search_cuts(psmi: str, max_res: int) -> dict:
        cs = _canon(psmi)
        if not cs:
            return {"error": f"Invalid SMILES: {psmi}"}
        cached = _get_cuts(cs)
        out = []
        for c in cached[: max(1, min(12, max_res))]:
            it = dict(c)
            if not hide_stock:
                it["all_in_stock"] = all(r in rt["stock"] and r not in excluded for r in c["reactants"])
                it["any_excluded"] = any(r in excluded for r in c["reactants"])
            out.append(it)
        return {"product": cs, "n_candidates": len(out), "candidates": out}

    def val_step(psmi: str, rsmis: list[str]) -> dict:
        pc = _canon(psmi)
        if not pc:
            return {"valid": False, "error": "invalid_product"}
        rcs = [_canon(x) for x in rsmis]
        if not rcs or any(x is None for x in rcs) or pc in rcs:
            return {"valid": False, "error": "invalid_reactants"}
        key = sorted(rcs)
        ok = any(st["product"] == pc and sorted(st["reactants"]) == key for st in ref_steps)
        if not ok:
            cuts = _get_cuts(pc)
            ok = any(sorted(c["reactants"]) == key for c in cuts)
        ss = {r: (r in rt["stock"] and r not in excluded) for r in rcs}
        return {"valid": ok, "product": pc, "reactants": rcs, "atom_economy_pct": _atom_economy(pc, rcs), "stock_status": ss, "all_in_stock": all(ss.values()), "excluded_reactants_used": [r for r in rcs if r in excluded]}

    msgs = [{"role": "system", "content": RETRO_SYS}, {"role": "user", "content": prompt}]
    searches = 0
    passed = False
    submitted = False
    turns_used = 0
    for turn in range(1, max_turns + 1):
        turns_used = turn
        if turn == max_turns and msgs[-1].get("role") != "user":
            msgs.append({"role": "user", "content": "FINAL TURN: Call `emit_route` now with your complete route_json."})
        try:
            body = _chat(base_url, "", model, _trim_msgs(msgs, 120000), RETRO_TOOLS, temperature, max_tokens, "low", seed=seed * 100 + turn, thinking_token_budget=thinking_token_budget)
        except Exception:
            break
        m = body["choices"][0]["message"]
        am = {"role": "assistant", "content": m.get("content") or ""}
        if m.get("reasoning_content"):
            am["reasoning_content"] = m["reasoning_content"]
        tcs = m.get("tool_calls") or []
        if tcs:
            am["tool_calls"] = tcs
        msgs.append(am)
        if not tcs:
            msgs.append({"role": "user", "content": "Use the retrosynthesis tools or call `emit_route`."})
            continue
        for tc in tcs:
            fn = (tc.get("function") or {}).get("name", "")
            ra = (tc.get("function") or {}).get("arguments", "{}")
            try:
                args = json.loads(ra) if isinstance(ra, str) else (ra or {})
            except Exception:
                args = {}
            if fn == "inspect_molecule":
                cs = _canon(str(args.get("smiles", "")))
                if not cs:
                    out = json.dumps({"valid": False})
                else:
                    mol = Chem.MolFromSmiles(cs)
                    out = json.dumps({"valid": True, "canonical_smiles": cs, "formula": rdMolDescriptors.CalcMolFormula(mol), "mw": round(float(Descriptors.MolWt(mol)), 2), "in_stock": cs in rt["stock"] and cs not in excluded, "is_excluded": cs in excluded})
            elif fn == "check_stock":
                out = json.dumps({str(s): {"in_stock": (_canon(str(s)) in rt["stock"] and _canon(str(s)) not in excluded)} for s in (args.get("smiles_list") or [])[:30]})
            elif fn == "search_disconnections":
                if searches >= search_cap:
                    out = "search_disconnections exhausted/disabled; use validate_disconnection and check_stock."
                else:
                    searches += 1
                    out = json.dumps(search_cuts(str(args.get("smiles", "")), int(args.get("max_results") or (3 if hide_stock else 6))))[:3500]
            elif fn == "validate_disconnection":
                out = json.dumps(val_step(str(args.get("target_smiles", "")), [str(x) for x in (args.get("reactant_smiles") or [])]))
            elif fn == "emit_route":
                submitted = True
                try:
                    rj = args.get("route_json", "[]")
                    parsed = json.loads(rj) if isinstance(rj, str) else rj
                    steps = parsed.get("steps") if isinstance(parsed, dict) else parsed
                    if isinstance(steps, list) and steps:
                        p2s = {}
                        ok_all = True
                        for st in steps:
                            v = val_step(st.get("product", ""), st.get("reactants") or [])
                            if not v["valid"] or v["excluded_reactants_used"]:
                                ok_all = False
                                break
                            p2s[v["product"]] = v
                        if ok_all and target_smi in p2s:
                            vis, aes = set(), []
                            def dfs(ms):
                                if ms in vis: return False
                                if ms in p2s:
                                    vis.add(ms); aes.append(p2s[ms]["atom_economy_pct"])
                                    ok_r = all(dfs(r) for r in p2s[ms]["reactants"])
                                    vis.remove(ms); return ok_r
                                return ms in rt["stock"] and ms not in excluded
                            if dfs(target_smi):
                                passed = True
                                if family in ("retro_green_constrained", "retro_green_multi_excl_hard"):
                                    if (sum(aes) / max(1, len(aes))) < float(task_meta.get("min_atom_economy", 0.0)):
                                        passed = False
                                if family in ("retro_reagent_partner", "retro_partner_blind_hard"):
                                    g = task_meta.get("given_reactant")
                                    if g and g not in p2s[target_smi]["reactants"]:
                                        passed = False
                except Exception:
                    passed = False
                out = "Route recorded."
            else:
                out = f"Unknown tool: {fn}"
            msgs.append({"role": "tool", "tool_call_id": tc.get("id", f"c_{turn}"), "name": fn, "content": out})
            if submitted:
                break
        if submitted:
            break
    return {"family": family, "passed": int(passed), "submitted": int(submitted), "turns": turns_used}


_WORKER_TPLS: list | None = None


def _init_rdkit_worker(data_dir: str) -> None:
    global _WORKER_TPLS
    from rdkit import RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")
    raw_tpls = json.loads((Path(data_dir) / "top_templates.json").read_text())
    _WORKER_TPLS = [(t["smarts"], t["freq"], AllChem.ReactionFromSmarts(t["smarts"])) for t in raw_tpls[:600]]


def _rdkit_compute_cuts(cs: str) -> list[dict]:
    from rdkit import Chem
    assert _WORKER_TPLS is not None
    mp = Chem.MolFromSmiles(cs)
    if mp is None:
        return []
    cuts, seen = [], set()
    for _, freq, rxn in _WORKER_TPLS:
        try:
            ps = rxn.RunReactants((mp,), maxProducts=64)
        except Exception:
            continue
        for tup in ps:
            try:
                rcs, ok = [], True
                for m in tup:
                    Chem.SanitizeMol(m)
                    rc = Chem.MolToSmiles(m, canonical=True)
                    if "." in rc or rc == cs:
                        ok = False
                        break
                    rcs.append(rc)
                key = tuple(sorted(rcs))
                if ok and key not in seen:
                    seen.add(key)
                    cuts.append({"reactants": list(key), "patent_freq": freq, "atom_economy_pct": _atom_economy(cs, list(key))})
            except Exception:
                continue
        if len(cuts) >= 16:
            break
    return cuts


class _SharedCutService:
    """Thread-safe RDKit cut cache backed by a multi-core ProcessPoolExecutor.

    Allows 64+ concurrent vLLM episode threads while parallelizing RDKit C++ SMARTS
    matching across 16 CPU cores and deduplicating identical intermediate SMILES.
    """

    def __init__(self, data_dir: str, n_workers: int = 16) -> None:
        self._lock = __import__("threading").Lock()
        self._cache: dict[str, list[dict]] = {}
        self._inflight: dict[str, Any] = {}
        self._pool = ProcessPoolExecutor(
            max_workers=min(n_workers, max(1, (os.cpu_count() or 16) - 2)),
            initializer=_init_rdkit_worker,
            initargs=(data_dir,),
        )

    def get_cuts(self, cs: str) -> list[dict]:
        with self._lock:
            if cs in self._cache:
                return self._cache[cs]
            fut = self._inflight.get(cs)
            if fut is None:
                fut = self._pool.submit(_rdkit_compute_cuts, cs)
                self._inflight[cs] = fut
        try:
            cuts = fut.result(timeout=60)
        except Exception:
            cuts = []
        with self._lock:
            self._cache[cs] = cuts
            self._inflight.pop(cs, None)
        return cuts

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


def eval_retrogen_heldout(base_url: str, model: str, out_dir: Path, seeds: list[int], concurrency: int = 48, max_turns: int = 20, max_tokens: int = 8192, thinking_token_budget: int = 6144) -> dict:
    data_dir = os.environ.get("RETROGEN_CACHE_DIR", "/data/hf_jobs_cache/retrogen_v1")
    rt = load_retrogen_runtime(data_dir)
    manifest = [t for t in build_heldout_manifest() if t.suite == "retrogen"]
    jobs = [(spec, s) for s in seeds for spec in manifest]

    cut_svc = _SharedCutService(data_dir, n_workers=16)

    def _one(spec, eval_seed: int) -> dict:
        pool = rt["pools"][spec.family]
        task = pool[spec.index % len(pool)]
        t = task["target_smiles"]
        excl = set(task.get("excluded_stock") or [])
        hide = spec.family in ("retro_partner_blind_hard", "retro_green_multi_excl_hard", "retro_curriculum_3step_hard")
        cap = 0 if (spec.family == "retro_partner_blind_hard" and spec.difficulty >= 3) else max(10, max_turns)
        prompt = f"Task: {spec.family} (Difficulty {spec.difficulty}/3)\nTarget SMILES: `{t}`\n"
        if excl:
            prompt += f"Excluded stock SMILES (MUST NOT USE): {sorted(excl)}\n"
        if task.get("min_atom_economy"):
            prompt += f"Minimum average atom economy: {task['min_atom_economy']}%\n"
        if task.get("given_reactant"):
            prompt += f"Required coupling partner in final step: `{task['given_reactant']}`\n"
        if task.get("broken_steps"):
            prompt += f"Broken route to diagnose and repair: {json.dumps(task['broken_steps'])}\n"
        prompt += "Plan a complete stock-grounded retrosynthetic route and submit via `emit_route`."
        return _run_retro_episode(rt, base_url, model, t, prompt, excl, task.get("reference_steps") or [], spec.family, task, 0.7, eval_seed, hide_stock=hide, search_cap=cap, max_turns=max_turns, max_tokens=max_tokens, cut_fn=cut_svc.get_cuts, thinking_token_budget=thinking_token_budget)

    rows = []
    t0 = time.time()
    res_path = out_dir / "retrogen_rows.jsonl"
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_one, sp, s) for sp, s in jobs]
            for i, f in enumerate(as_completed(futs), 1):
                r = f.result()
                rows.append(r)
                with res_path.open("a", encoding="utf-8") as fp:
                    fp.write(json.dumps(r) + "\n")
                if i % 18 == 0 or i == len(jobs):
                    ok = sum(x["passed"] for x in rows)
                    print(f"  RetroGen {i}/{len(jobs)}: {ok}/{i} ({100*ok/i:.1f}%) [{time.time()-t0:.0f}s]", flush=True)
    finally:
        cut_svc.shutdown()
    n_pass = sum(r["passed"] for r in rows)
    by_fam = {f: round(100.0 * sum(r["passed"] for r in rows if r["family"] == f) / sum(1 for r in rows if r["family"] == f), 2) for f in sorted({r["family"] for r in rows})}
    summary = {"suite": "retrogen_heldout", "max_turns": max_turns, "max_tokens": max_tokens, "pass": n_pass, "total": len(rows), "pct": round(100.0 * n_pass / len(rows), 2), "submit_rate_pct": round(100.0 * sum(r["submitted"] for r in rows) / len(rows), 2), "by_family": by_fam, "elapsed_sec": round(time.time() - t0, 1)}
    (out_dir / "retrogen_summary.json").write_text(json.dumps(summary, indent=2))
    print("RETROGEN:", json.dumps(summary), flush=True)
    return summary


def eval_retrobench_150(base_url: str, model: str, out_dir: Path, concurrency: int = 64, max_turns: int = 25, max_tokens: int = 8192, temperature: float = 0.6, thinking_token_budget: int = 6144) -> dict:
    data_dir = os.environ.get("RETROGEN_CACHE_DIR", "/data/hf_jobs_cache/retrogen_v1")
    rt = load_retrogen_runtime(data_dir)
    local_rb = Path(f"{data_dir}/retrobench_official_test_150.jsonl")
    if local_rb.exists():
        test_rows = [json.loads(l) for l in local_rb.read_text(encoding="utf-8").splitlines() if l.strip()][:150]
    else:
        url = "https://huggingface.co/datasets/LiteFold/RetroEnv-Curated/resolve/main/tasks-private/test.jsonl"
        req = urllib.request.Request(url, headers={"User-Agent": "halo-eval/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            test_rows = [json.loads(l) for l in r.read().decode("utf-8").splitlines() if l.strip()][:150]

    cut_svc = _SharedCutService(data_dir, n_workers=16)

    def _one(idx: int, row: dict) -> dict:
        t = _canon(row["target_smiles"])
        ref_steps = []
        for route in (row.get("reference_routes") or []):
            for st in (route.get("steps") or []):
                pc = _canon(st.get("product", ""))
                rcs = [_canon(x) for x in (st.get("reactants") or [])]
                if pc and rcs and all(x is not None for x in rcs):
                    ref_steps.append({"product": pc, "reactants": rcs})
        prompt = f"Task: Official RetroBench Test Synthesis\nTarget SMILES: `{t}`\nPlan a complete stock-grounded retrosynthetic route from purchasable leaves to `{t}` using the tools and call `emit_route`."
        res = _run_retro_episode(rt, base_url, model, t, prompt, set(), ref_steps, "retrobench_test", {}, temperature, 42 + idx, hide_stock=False, search_cap=max(16, max_turns), max_turns=max_turns, max_tokens=max_tokens, cut_fn=cut_svc.get_cuts, thinking_token_budget=thinking_token_budget)
        res["task_idx"] = idx
        res["target_smiles"] = t
        return res

    rows = []
    t0 = time.time()
    res_path = out_dir / "retrobench_150_rows.jsonl"
    print(f"  RetroBench-150 starting: {len(test_rows)} targets, {concurrency} concurrent vLLM episodes + 16 RDKit workers, T={temperature}, max_turns={max_turns}, max_tokens={max_tokens}", flush=True)
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_one, i, row) for i, row in enumerate(test_rows)]
            for i, f in enumerate(as_completed(futs), 1):
                r = f.result()
                rows.append(r)
                with res_path.open("a", encoding="utf-8") as fp:
                    fp.write(json.dumps(r) + "\n")
                if i % 10 == 0 or i == len(test_rows):
                    ok = sum(x["passed"] for x in rows)
                    sub = sum(x["submitted"] for x in rows)
                    avg_t = sum(x["turns"] for x in rows) / i
                    print(f"  RetroBench-150 {i}/{len(test_rows)}: pass={ok}/{i} ({100*ok/i:.1f}%) sub={sub}/{i} ({100*sub/i:.1f}%) avg_turns={avg_t:.1f} [{time.time()-t0:.0f}s]", flush=True)
    finally:
        cut_svc.shutdown()
    n_pass = sum(r["passed"] for r in rows)
    n_sub = sum(r["submitted"] for r in rows)
    cum_by_turn = {
        f"le_{k}": round(100.0 * sum(r["passed"] for r in rows if r["turns"] <= k) / max(1, len(rows)), 2)
        for k in (10, 12, 16, 20, max_turns)
    }
    summary = {
        "suite": "retrobench_150",
        "temperature": temperature,
        "max_turns": max_turns,
        "max_tokens": max_tokens,
        "pass": n_pass,
        "total": len(rows),
        "pct": round(100.0 * n_pass / len(rows), 2),
        "submitted": n_sub,
        "submit_rate_pct": round(100.0 * n_sub / len(rows), 2),
        "emitted_precision_pct": round(100.0 * n_pass / max(1, n_sub), 2),
        "cumulative_pass_pct_by_turn": cum_by_turn,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "retrobench_150_summary.json").write_text(json.dumps(summary, indent=2))
    print("RETROBENCH-150:", json.dumps(summary), flush=True)
    return summary


# ---------------------------------------------------------------------------
# 3. BixBench OOD (59 unique capsules or full 205) locally on 23 vCPU / 256 GB RAM
# ---------------------------------------------------------------------------

BIX_TOOLS = [
    {"type": "function", "function": {"name": "run_shell", "description": "Execute a bash command inside the data directory.", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "submit_answer", "description": "Submit concise final answer.", "parameters": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}}},
]

BIX_SYS = (
    "You are an expert computational biologist and bioinformatician. "
    "You have access to a bash shell (`run_shell`) in the working directory containing biological data files "
    "for a research question. First inspect the files in the directory, then write and execute Python, R, or bash "
    "commands via `run_shell` to perform the required analysis and verify your calculations. "
    "When you have the final answer, call `submit_answer` with a concise, exact answer. Never fabricate or guess tool outputs."
)


def _trim_msgs(messages: list[dict], max_chars: int = 64000) -> list[dict]:
    if sum(len(json.dumps(m, ensure_ascii=False)) for m in messages) <= max_chars or len(messages) <= 4:
        return messages
    tr = [dict(m) for m in messages]
    for i in range(2, max(2, len(tr) - 6)):
        if tr[i].get("role") == "tool" and len(str(tr[i].get("content") or "")) > 600:
            c = str(tr[i]["content"])
            tr[i]["content"] = c[:300] + "\n...[trimmed]...\n" + c[-200:]
        elif tr[i].get("role") == "assistant" and tr[i].get("reasoning_content"):
            tr[i]["reasoning_content"] = ""
    while sum(len(json.dumps(m, ensure_ascii=False)) for m in tr) > max_chars and len(tr) > 6:
        del tr[2]
    return tr


def _grade_bix(nebius_key: str, question: str, target: str, predicted: str, eval_mode: str) -> tuple[int, str]:
    if not predicted or not predicted.strip():
        return 0, "empty"
    if eval_mode == "range_verifier":
        try:
            lo, hi = ast.literal_eval(target)
            cleaned = predicted.strip().replace(",", "")
            m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", cleaned)
            if m and len(cleaned) <= 40 and float(lo) <= float(m.group(0)) <= float(hi):
                return 1, "range_exact"
        except Exception:
            pass
        tpl = "You are given a question, target range (lower,upper) and predicted answer. Output only <grade> correct </grade>, <grade> incorrect </grade>, or <grade> refused </grade>.\nQuestion: {question}\nTarget Range: {target}\nPredicted Answer: {predicted}"
    else:
        if eval_mode == "str_verifier":
            ct = re.sub(r"[^a-zA-Z0-9]", "", target).lower()
            cp = re.sub(r"[^a-zA-Z0-9]", "", predicted).lower()
            if cp and (cp == ct or (len(cp) >= 3 and cp in ct)):
                return 1, "str_exact"
        tpl = "You are given a question, target answer and predicted answer. Output only <grade> correct </grade>, <grade> incorrect </grade>, or <grade> refused </grade>.\nQuestion: {question}\nTarget Answer: {target}\nPredicted Answer: {predicted}"
    body = _chat("https://api.tokenfactory.nebius.com/v1", nebius_key, "google/gemma-3-27b-it", [{"role": "user", "content": tpl.format(question=question, target=target, predicted=predicted)}], None, 0.0, 256, "")
    txt = (body["choices"][0]["message"].get("content") or "").strip()
    m = re.search(r"<grade>\s*(.*?)\s*</grade>", txt, re.DOTALL | re.I)
    v = m.group(1).strip().lower() if m else "incorrect"
    return (1 if v == "correct" else 0), f"llm:{v}"


def eval_bixbench_local(base_url: str, model: str, out_dir: Path, one_per_capsule: bool = True, max_questions: int = 59, concurrency: int = 16, episode_timeout: int = 900, max_tokens: int = 8192, temperature: float = 0.6, thinking_token_budget: int = 6144) -> dict:
    nebius_key = os.environ.get("NEBIUS_API_KEY", "")
    assert nebius_key, "NEBIUS_API_KEY required for BixBench grading"
    bix_path = Path("/tmp/bixbench.jsonl")
    if not bix_path.exists():
        urllib.request.urlretrieve("https://huggingface.co/datasets/futurehouse/BixBench/resolve/main/BixBench.jsonl", bix_path)
    all_rows = [json.loads(l) for l in bix_path.read_text().splitlines() if l.strip()]
    by_cap = defaultdict(list)
    for r in all_rows:
        by_cap[r["capsule_uuid"]].append(r)

    selected = []
    for cuuid, qs in sorted(by_cap.items(), key=lambda kv: kv[1][0]["short_id"]):
        qs_s = sorted(qs, key=lambda x: x["question_id"])
        if one_per_capsule:
            qs_s = qs_s[:1]
        for q in qs_s:
            selected.append(q)
            if len(selected) >= max_questions:
                break
        if len(selected) >= max_questions:
            break

    zip_cache = Path("/tmp/bix_zips")
    zip_cache.mkdir(parents=True, exist_ok=True)
    zip_locks: dict[str, Any] = defaultdict(lambda: __import__("threading").Lock())

    def _one(q: dict) -> dict:
        df = q["data_folder"]
        zp = zip_cache / df
        with zip_locks[df]:
            if not zp.exists() or zp.stat().st_size == 0:
                tmp = zip_cache / f"{df}.{os.getpid()}.tmp"
                req = urllib.request.Request(f"https://huggingface.co/datasets/futurehouse/BixBench/resolve/main/{df}", headers={"User-Agent": "bix-local/1.0"})
                with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f)
                tmp.replace(zp)

        wdir = Path(tempfile.mkdtemp(prefix=f"bix_{q['question_id']}_"))
        t0 = time.time()
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(wdir)
            entries = [p for p in wdir.iterdir() if not p.name.startswith("__MACOSX")]
            root = entries[0] if len(entries) == 1 and entries[0].is_dir() else wdir
            msgs = [{"role": "system", "content": BIX_SYS}, {"role": "user", "content": f"Research Question:\n{q['question']}\n\nStart by inspecting the files using `run_shell`."}]
            predicted, finish_reason, turns, shell_calls, err = "", "max_turns", 0, 0, None
            try:
                for turn in range(1, 26):
                    if time.time() - t0 > episode_timeout:
                        finish_reason = "episode_timeout"
                        break
                    turns = turn
                    if turn == 24:
                        msgs.append({"role": "user", "content": "You have 2 turns left. Wrap up and call `submit_answer`."})
                    elif turn == 25:
                        msgs.append({"role": "user", "content": "FINAL TURN: Call `submit_answer` right now with your concise final answer."})
                    body = _chat(base_url, "", model, _trim_msgs(msgs, 120000), BIX_TOOLS, temperature, max_tokens, "medium", thinking_token_budget=thinking_token_budget)
                    m = body["choices"][0]["message"]
                    am = {"role": "assistant", "content": m.get("content") or ""}
                    if m.get("reasoning_content"):
                        am["reasoning_content"] = m["reasoning_content"]
                    tcs = m.get("tool_calls") or []
                    if tcs:
                        am["tool_calls"] = tcs
                    msgs.append(am)
                    if not tcs:
                        txt = (m.get("content") or "").strip()
                        mx = re.search(r"<answer>\s*(.*?)\s*</answer>", txt, re.DOTALL | re.I)
                        if mx:
                            predicted, finish_reason = mx.group(1).strip(), "xml_answer"
                            break
                        if turn == 25:
                            predicted, finish_reason = txt[-400:], "prose_final"
                            break
                        msgs.append({"role": "user", "content": "Please use `run_shell` or call `submit_answer`."})
                        continue
                    sub = False
                    for tc in tcs:
                        fn = (tc.get("function") or {}).get("name", "")
                        ra = (tc.get("function") or {}).get("arguments", "{}")
                        try:
                            args = json.loads(ra) if isinstance(ra, str) else (ra or {})
                        except Exception:
                            args = {}
                        if fn == "submit_answer":
                            predicted, finish_reason, sub = str(args.get("answer", "")).strip(), "submit_answer", True
                            msgs.append({"role": "tool", "tool_call_id": tc.get("id", f"c_{turn}"), "name": fn, "content": "Recorded."})
                            break
                        elif fn == "run_shell":
                            shell_calls += 1
                            out = _run_cmd(["bash", "-lc", str(args.get("command", ""))], root, 90)
                            msgs.append({"role": "tool", "tool_call_id": tc.get("id", f"c_{turn}"), "name": fn, "content": out})
                        else:
                            msgs.append({"role": "tool", "tool_call_id": tc.get("id", f"c_{turn}"), "name": fn, "content": f"Unknown tool: {fn}"})
                    if sub:
                        break
            except Exception as ex:
                err, finish_reason = f"{type(ex).__name__}: {ex}", "error"

            if not predicted and finish_reason in ("max_turns", "episode_timeout", "prose_final") and shell_calls > 0:
                try:
                    emsgs = _trim_msgs(msgs + [{"role": "user", "content": "Provide your best concise final answer wrapped in <answer>...</answer> tags."}], 60000)
                    eb = _chat(base_url, "", model, emsgs, None, 0.0, 512, "")
                    et = (eb["choices"][0]["message"].get("content") or "").strip()
                    mx = re.search(r"<answer>\s*(.*?)\s*</answer>", et, re.DOTALL | re.I)
                    predicted = mx.group(1).strip() if mx else et[:300]
                    finish_reason = f"{finish_reason}_extracted"
                except Exception:
                    pass
            grade, detail = _grade_bix(nebius_key, q["question"], str(q["ideal"]), predicted, q.get("eval_mode", "llm_verifier")) if predicted else (0, "ungraded")
            return {"question_id": q["question_id"], "grade": grade, "grade_detail": detail, "finish_reason": finish_reason, "turns": turns, "elapsed_sec": round(time.time() - t0, 1), "error": err}
        finally:
            shutil.rmtree(wdir, ignore_errors=True)

    rows = []
    res_path = out_dir / "bixbench_results.jsonl"
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_one, q) for q in selected]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            rows.append(r)
            with res_path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(r) + "\n")
            if i % 15 == 0 or i == len(selected):
                ok = sum(x["grade"] for x in rows)
                print(f"  BixBench {i}/{len(selected)}: {ok}/{i} ({100*ok/i:.2f}%)", flush=True)

    n_ok = sum(r["grade"] for r in rows)
    subs = [r for r in rows if r["finish_reason"] == "submit_answer"]
    sub_ok = sum(r["grade"] for r in subs)
    summary = {
        "suite": f"bixbench_{len(rows)}",
        "n_questions": len(rows),
        "n_correct": n_ok,
        "accuracy_pct": round(100.0 * n_ok / max(1, len(rows)), 2),
        "submit_count": len(subs),
        "submit_rate_pct": round(100.0 * len(subs) / max(1, len(rows)), 2),
        "submit_precision_pct": round(100.0 * sub_ok / max(1, len(subs)), 2),
        "finish_reasons": dict(Counter(r["finish_reason"] for r in rows)),
    }
    (out_dir / "bixbench_summary.json").write_text(json.dumps(summary, indent=2))
    print("BIXBENCH:", json.dumps(summary), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--suites", default="molbio,retrogen,retrobench150,bixbench59")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--molbio-max-turns", type=int, default=20)
    ap.add_argument("--retro-max-turns", type=int, default=25)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--thinking-token-budget", type=int, default=6144)
    ap.add_argument("--api-key-env", default="")
    ap.add_argument("--reasoning-effort", default="")
    ap.add_argument("--concurrency", type=int, default=0)
    args = ap.parse_args()
    if args.api_key_env:
        os.environ["_EVAL_API_KEY"] = os.environ.get(args.api_key_env, "")
    if args.reasoning_effort:
        os.environ["_EVAL_REASONING_EFFORT"] = args.reasoning_effort

    args.output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    wanted = {x.strip().lower() for x in args.suites.split(",") if x.strip()}
    combined = {}
    if "molbio" in wanted:
        kw = {"concurrency": args.concurrency} if args.concurrency > 0 else {}
        combined["molbio"] = eval_molbio(args.base_url, args.model, args.output_dir, seeds, max_turns=args.molbio_max_turns, max_tokens=args.max_tokens, thinking_token_budget=args.thinking_token_budget, **kw)
    if "retrogen" in wanted:
        kw = {"concurrency": args.concurrency} if args.concurrency > 0 else {}
        combined["retrogen"] = eval_retrogen_heldout(args.base_url, args.model, args.output_dir, seeds, max_turns=args.molbio_max_turns, max_tokens=args.max_tokens, thinking_token_budget=args.thinking_token_budget, **kw)
    if "retrobench150" in wanted:
        kw = {"concurrency": args.concurrency} if args.concurrency > 0 else {}
        combined["retrobench150"] = eval_retrobench_150(args.base_url, args.model, args.output_dir, max_turns=args.retro_max_turns, max_tokens=args.max_tokens, thinking_token_budget=args.thinking_token_budget, **kw)
    if "bixbench59" in wanted:
        combined["bixbench59"] = eval_bixbench_local(args.base_url, args.model, args.output_dir, one_per_capsule=True, max_questions=59, max_tokens=args.max_tokens, thinking_token_budget=args.thinking_token_budget)
    if "bixbench205" in wanted:
        combined["bixbench205"] = eval_bixbench_local(args.base_url, args.model, args.output_dir, one_per_capsule=False, max_questions=205, max_tokens=args.max_tokens, thinking_token_budget=args.thinking_token_budget)
    (args.output_dir / "all_local_evals.json").write_text(json.dumps(combined, indent=2))


if __name__ == "__main__":
    main()
