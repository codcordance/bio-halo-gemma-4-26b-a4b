#!/usr/bin/env python3
"""Stratified Weakness & Reasoning-Effort Diagnostic Suite for Stage 6 Checkpoint.

Runs 3 high-signal OOD diagnostic phases on 1x H200 (local vLLM bf16) to pinpoint exact
capability gaps before designing & calibrating Stage 6 Wave 2 on NVIDIA Brev:
  1. LAB-Bench Stratified 250 Qs (all 33 CloningScenarios + 60 SeqQA + 50 ProtocolQA +
     50 LitQA2 + 57 DbQA) at `medium` (tb=8192/max=10240) and `high` (tb=12288/max=14336),
     logging exact finish_reason, reasoning_tokens, content_tokens, and content_tail on `none`.
  2. RetroBench-150 Stratified 50 Targets (indices 0,3,6,...,147, max_turns=25) at `medium`
     and `high`, logging exact failure taxonomy (invalid_cut / non_stock_leaf / no_emit).
  3. Official LiteFold/RetroEnv-Curated Test Split (60 stratified tasks = 20 easy / 20 medium /
     20 hard, max_turns=30, 102,915 PaRoutes stock + templates-visible.json + official
     stock_retrieve / reaction_precedent_search / validate_disconnection / emit_routes tree
     protocol) at `low` (tb=6144/max=8192) and `medium` (tb=8192/max=10240).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import gzip
import json
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

from huggingface_hub import HfApi, hf_hub_download

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "bio_posttrain" / "eval"))

from bio_posttrain.eval.run_labbench_eval import (  # noqa: E402
    SYSTEM_PROMPT as LAB_SYS,
    load_labbench_items,
    parse_letter,
)
from bio_posttrain.training.halo_bio_env import (  # noqa: E402
    _atom_economy,
    _canon,
    load_retrogen_runtime,
)
from bio_posttrain.training.hf_jobs.run_all_evals_local import (  # noqa: E402
    RETRO_SYS,
    RETRO_TOOLS,
    _SharedCutService,
    _trim_msgs,
)


def _chat(
    base_url: str,
    model: str,
    messages: list[dict],
    tools: list[dict] | None,
    temperature: float,
    max_tokens: int,
    reasoning_effort: str,
    thinking_token_budget: int,
    seed: int,
) -> dict:
    is_openai = "api.openai.com" in base_url
    is_mistral = "api.mistral.ai" in base_url
    clean_msgs = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages] if (is_openai or is_mistral) else messages
    if is_openai:
        api_key = os.environ.get("OPENAI_API_KEY", "")
        eff = "none" if reasoning_effort in ("off", "none", "") else reasoning_effort
        if tools and eff != "none":
            from bio_posttrain.eval.openai_responses_compat import responses_chat_completion
            return responses_chat_completion(base_url, api_key, model, clean_msgs, tools, max_tokens, eff)
    payload: dict[str, Any] = {
        "model": model,
        "messages": clean_msgs,
        ("max_completion_tokens" if is_openai else "max_tokens"): max_tokens,
        ("random_seed" if is_mistral else "seed"): seed,
    }
    if tools is not None:
        payload["tools"] = tools
    if is_openai:
        eff = "none" if reasoning_effort in ("off", "none", "") else reasoning_effort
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
        if reasoning_effort == "off":
            payload["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "off"}
        elif reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
            payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": reasoning_effort}
            if thinking_token_budget > 0:
                payload["thinking_token_budget"] = thinking_token_budget

    data = json.dumps(payload).encode("utf-8")
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if is_openai and os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['OPENAI_API_KEY']}"
    elif is_mistral and os.environ.get("MISTRAL_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['MISTRAL_API_KEY']}"
    last_err = None
    for attempt in range(8):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=360) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            if "choices" in body and body["choices"]:
                msg = body["choices"][0].get("message") or {}
                if isinstance(msg.get("content"), list):
                    txt_parts, think_parts = [], []
                    for blk in msg["content"]:
                        if isinstance(blk, dict):
                            if blk.get("type") == "thinking":
                                for t in (blk.get("thinking") or []):
                                    if isinstance(t, dict) and t.get("text"):
                                        think_parts.append(str(t["text"]))
                                    elif isinstance(t, str):
                                        think_parts.append(t)
                            elif blk.get("text"):
                                txt_parts.append(str(blk["text"]))
                        elif isinstance(blk, str):
                            txt_parts.append(blk)
                    msg["content"] = "\n".join(txt_parts)
                    if think_parts and not msg.get("reasoning_content"):
                        msg["reasoning_content"] = "\n".join(think_parts)
                return body
            last_err = f"Empty choices: {str(body)[:200]}"
            time.sleep(2 * (attempt + 1))
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {str(exc)[:200]}"
            time.sleep(min(25, 1.5 * (2 ** attempt)))
    raise RuntimeError(f"Chat failed: {last_err}")


def upload_phase(out_dir: Path, run_tag: str, phase: str) -> None:
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        return
    try:
        api = HfApi(token=tok)
        api.upload_folder(
            folder_path=str(out_dir),
            path_in_repo=f"hf_jobs_evals/{run_tag}",
            repo_id="hackhalogemmabio/halo-ft-gemma-bio-datasets",
            repo_type="dataset",
            commit_message=f"Upload diagnostic sweep ({run_tag} - {phase})",
        )
        print(f"DIAG_UPLOAD_COMPLETE ({phase}): hf_jobs_evals/{run_tag}", flush=True)
    except Exception as exc:
        print(f"WARN upload ({phase}): {exc}", flush=True)


# ---------------------------------------------------------------------------
# Phase 1: Stratified LAB-Bench 250 Qs across medium & high reasoning effort
# ---------------------------------------------------------------------------

def run_labbench_effort_sweep(base_url: str, model: str, out_dir: Path, run_tag: str) -> dict:
    quotas = {"CloningScenarios": 33, "SeqQA": 60, "ProtocolQA": 50, "LitQA2": 50, "DbQA": 57}
    all_items = load_labbench_items(list(quotas.keys()), seed=42, max_per_subset=0)
    by_sub = defaultdict(list)
    for it in all_items:
        by_sub[it["subset"]].append(it)
    rng = random.Random(2026)
    selected = []
    for sub, q in quotas.items():
        pool = list(by_sub[sub])
        if len(pool) > q:
            pool = rng.sample(pool, q)
        selected.extend(pool)

    configs = [
        ("medium", 8192, 10240, 48),
        ("high", 12288, 14336, 40),
    ]
    out_all: dict[str, Any] = {}
    phase_dir = out_dir / "labbench_effort_sweep"
    phase_dir.mkdir(parents=True, exist_ok=True)

    for effort, tb, max_tok, conc in configs:
        t0 = time.monotonic()
        print(f"=== [Phase 1] LAB-Bench 250 Qs | effort={effort} tb={tb} max_tokens={max_tok} T=0.6 conc={conc} ===", flush=True)

        def _one(it: dict) -> dict:
            try:
                body = _chat(
                    base_url,
                    model,
                    [{"role": "system", "content": LAB_SYS}, {"role": "user", "content": it["user_prompt"]}],
                    None,
                    0.6,
                    max_tok,
                    effort,
                    tb,
                    42,
                )
                ch = body["choices"][0]
                msg = ch["message"]
                content = (msg.get("content") or "").strip()
                reasoning = (msg.get("reasoning_content") or "").strip()
                usage = body.get("usage") or {}
                fr = ch.get("finish_reason")
                err = None
            except Exception as exc:
                content, reasoning, usage, fr, err = "", "", {}, "error", str(exc)[:180]
            pred = parse_letter(content, it["valid_letters"])
            return {
                "id": it["id"],
                "subset": it["subset"],
                "gold": it["gold_letter"],
                "pred": pred,
                "correct": int(pred == it["gold_letter"]),
                "abstained": int(pred == it["abstain_letter"]),
                "finish_reason": fr,
                "completion_tokens": usage.get("completion_tokens", 0),
                "reasoning_chars": len(reasoning),
                "content_chars": len(content),
                "content_tail": content[-160:] if pred is None else "",
                "error": err,
            }

        rows = []
        with ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [pool.submit(_one, it) for it in selected]
            for i, f in enumerate(as_completed(futs), 1):
                rows.append(f.result())
                if i % 50 == 0 or i == len(selected):
                    ok = sum(r["correct"] for r in rows)
                    nn = sum(1 for r in rows if r["pred"] is None)
                    print(f"  [LAB {effort}] {i}/{len(selected)} ({time.monotonic()-t0:.0f}s) | acc={100*ok/i:.1f}% | none={nn}", flush=True)

        by_s = {}
        for sub in quotas:
            sr = [r for r in rows if r["subset"] == sub]
            nn = sum(1 for r in sr if r["pred"] is None)
            ok = sum(r["correct"] for r in sr)
            by_s[sub] = {
                "n": len(sr),
                "acc_pct": round(100.0 * ok / max(1, len(sr)), 2),
                "none": nn,
                "none_pct": round(100.0 * nn / max(1, len(sr)), 1),
                "acc_parsed_pct": round(100.0 * ok / max(1, len(sr) - nn), 2),
                "avg_comp_tok": round(sum(r["completion_tokens"] for r in sr) / max(1, len(sr)), 0),
                "finish_reasons": dict(Counter(r["finish_reason"] for r in sr)),
            }
        n_ok = sum(r["correct"] for r in rows)
        n_none = sum(1 for r in rows if r["pred"] is None)
        summary = {
            "effort": effort,
            "thinking_token_budget": tb,
            "max_tokens": max_tok,
            "n": len(rows),
            "overall_acc_pct": round(100.0 * n_ok / len(rows), 2),
            "macro_acc_pct": round(sum(v["acc_pct"] for v in by_s.values()) / len(by_s), 2),
            "none_count": n_none,
            "none_pct": round(100.0 * n_none / len(rows), 2),
            "acc_parsed_pct": round(100.0 * n_ok / max(1, len(rows) - n_none), 2),
            "finish_reasons": dict(Counter(r["finish_reason"] for r in rows)),
            "none_zero_content": sum(1 for r in rows if r["pred"] is None and r["content_chars"] == 0),
            "elapsed_sec": round(time.monotonic() - t0, 1),
            "by_subset": by_s,
        }
        (phase_dir / f"labbench_250_{effort}_summary.json").write_text(json.dumps(summary, indent=2))
        (phase_dir / f"labbench_250_{effort}_rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        print(f"DIAG_LAB_{effort.upper()}:", json.dumps(summary), flush=True)
        out_all[effort] = summary
        upload_phase(out_dir, run_tag, f"labbench_{effort}")

    return out_all


# ---------------------------------------------------------------------------
# Phase 2: Stratified RetroBench-150 (50 targets) across medium & high
# ---------------------------------------------------------------------------

def _run_retro_diag_episode(
    rt: dict,
    cut_fn,
    base_url: str,
    model: str,
    idx: int,
    row: dict,
    effort: str,
    tb: int,
    max_tokens: int,
    max_turns: int = 25,
) -> dict:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors

    target_smi = _canon(row["target_smiles"])
    ref_steps = []
    for route in (row.get("reference_routes") or []):
        for st in (route.get("steps") or []):
            pc = _canon(st.get("product", ""))
            rcs = [_canon(x) for x in (st.get("reactants") or [])]
            if pc and rcs and all(x is not None for x in rcs):
                ref_steps.append({"product": pc, "reactants": rcs})

    def search_cuts(psmi: str, max_res: int) -> dict:
        cs = _canon(psmi)
        if not cs:
            return {"error": f"Invalid SMILES: {psmi}"}
        cached = cut_fn(cs)
        out = []
        for c in cached[: max(1, min(12, max_res))]:
            it = dict(c)
            it["all_in_stock"] = all(r in rt["stock"] for r in c["reactants"])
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
            ok = any(sorted(c["reactants"]) == key for c in cut_fn(pc))
        ss = {r: (r in rt["stock"]) for r in rcs}
        return {"valid": ok, "product": pc, "reactants": rcs, "atom_economy_pct": _atom_economy(pc, rcs), "stock_status": ss, "all_in_stock": all(ss.values())}

    prompt = (
        f"Task: Official RetroBench Test Synthesis\nTarget SMILES: `{target_smi}`\n"
        f"Plan a complete stock-grounded retrosynthetic route from purchasable leaves to `{target_smi}` using the tools and call `emit_route`."
    )
    msgs = [{"role": "system", "content": RETRO_SYS}, {"role": "user", "content": prompt}]
    passed, submitted, turns_used, total_comp_tok = False, False, 0, 0
    fail_reason = "no_emit"
    searches = 0
    for turn in range(1, max_turns + 1):
        turns_used = turn
        if turn == max_turns and msgs[-1].get("role") != "user":
            msgs.append({"role": "user", "content": "FINAL TURN: Call `emit_route` now with your complete route_json."})
        try:
            body = _chat(base_url, model, _trim_msgs(msgs, 120000), RETRO_TOOLS, 0.6, max_tokens, effort, tb, 42 + idx * 100 + turn)
        except Exception as exc:
            fail_reason = f"api_err:{type(exc).__name__}"
            break
        total_comp_tok += (body.get("usage") or {}).get("completion_tokens", 0)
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
                    out = json.dumps({"valid": True, "canonical_smiles": cs, "formula": rdMolDescriptors.CalcMolFormula(mol), "mw": round(float(Descriptors.MolWt(mol)), 2), "in_stock": cs in rt["stock"]})
            elif fn == "check_stock":
                out = json.dumps({str(s): {"in_stock": (_canon(str(s)) in rt["stock"])} for s in (args.get("smiles_list") or [])[:30]})
            elif fn == "search_disconnections":
                if searches >= max_turns:
                    out = "search_disconnections exhausted; use validate_disconnection and check_stock."
                else:
                    searches += 1
                    out = json.dumps(search_cuts(str(args.get("smiles", "")), int(args.get("max_results") or 6)))[:3500]
            elif fn == "validate_disconnection":
                out = json.dumps(val_step(str(args.get("target_smiles", "")), [str(x) for x in (args.get("reactant_smiles") or [])]))
            elif fn == "emit_route":
                submitted = True
                try:
                    rj = args.get("route_json", "[]")
                    parsed = json.loads(rj) if isinstance(rj, str) else rj
                    steps = parsed.get("steps") if isinstance(parsed, dict) else parsed
                    if not isinstance(steps, list) or not steps:
                        fail_reason = "empty_steps"
                    else:
                        p2s = {}
                        ok_all = True
                        for st in steps:
                            v = val_step(st.get("product", ""), st.get("reactants") or [])
                            if not v["valid"]:
                                ok_all = False
                                fail_reason = "invalid_cut"
                                break
                            p2s[v["product"]] = v
                        if ok_all:
                            if target_smi not in p2s:
                                fail_reason = "target_not_produced"
                            else:
                                vis = set()
                                err_r = [None]
                                def dfs(ms):
                                    if ms in vis:
                                        err_r[0] = "cycle"
                                        return False
                                    if ms in p2s:
                                        vis.add(ms)
                                        ok_r = all(dfs(r) for r in p2s[ms]["reactants"])
                                        vis.remove(ms)
                                        return ok_r
                                    if ms not in rt["stock"]:
                                        err_r[0] = "non_stock_leaf"
                                        return False
                                    return True
                                if dfs(target_smi):
                                    passed = True
                                    fail_reason = "pass"
                                else:
                                    fail_reason = err_r[0] or "non_stock_leaf"
                except Exception:
                    fail_reason = "parse_error"
                out = "Route recorded."
            else:
                out = f"Unknown tool: {fn}"
            msgs.append({"role": "tool", "tool_call_id": tc.get("id", f"c_{turn}"), "name": fn, "content": out})
            if submitted:
                break
        if submitted:
            break
    diff_info = row.get("difficulty") if isinstance(row.get("difficulty"), dict) else {}
    return {
        "task_idx": idx,
        "tier": diff_info.get("tier", "unknown"),
        "min_depth": diff_info.get("min_depth", -1),
        "passed": int(passed),
        "submitted": int(submitted),
        "turns": turns_used,
        "fail_reason": fail_reason,
        "completion_tokens": total_comp_tok,
    }


def run_retrobench_effort_sweep(base_url: str, model: str, out_dir: Path, run_tag: str) -> dict:
    data_dir = "/data/hf_jobs_cache/retrogen_v1"
    rt = load_retrogen_runtime(data_dir)
    p = hf_hub_download("LiteFold/RetroEnv-Curated", "tasks-private/test.jsonl", repo_type="dataset")
    all_rows = [json.loads(l) for l in open(p) if l.strip()][:150]
    selected = [(i, all_rows[i]) for i in range(0, len(all_rows), 3)][:50]

    cut_svc = _SharedCutService(data_dir, n_workers=16)
    phase_dir = out_dir / "retrobench_effort_sweep"
    phase_dir.mkdir(parents=True, exist_ok=True)
    out_all: dict[str, Any] = {}
    try:
        for effort, tb, max_tok, conc in [("medium", 8192, 10240, 48), ("high", 12288, 14336, 36)]:
            t0 = time.monotonic()
            print(f"=== [Phase 2] RetroBench-50 | effort={effort} tb={tb} max_tokens={max_tok} max_turns=25 conc={conc} ===", flush=True)
            rows = []
            with ThreadPoolExecutor(max_workers=conc) as pool:
                futs = [pool.submit(_run_retro_diag_episode, rt, cut_svc.get_cuts, base_url, model, idx, r, effort, tb, max_tok, 25) for idx, r in selected]
                for i, f in enumerate(as_completed(futs), 1):
                    rows.append(f.result())
                    if i % 10 == 0 or i == len(selected):
                        ok = sum(x["passed"] for x in rows)
                        print(f"  [RetroBench-50 {effort}] {i}/{len(selected)}: pass={ok}/{i} ({100*ok/i:.1f}%) [{time.monotonic()-t0:.0f}s]", flush=True)
            n_ok = sum(r["passed"] for r in rows)
            by_tier = {}
            for tier in ("easy", "medium", "hard"):
                tr = [r for r in rows if r["tier"] == tier]
                if tr:
                    by_tier[tier] = {"pass": sum(x["passed"] for x in tr), "total": len(tr), "pct": round(100.0 * sum(x["passed"] for x in tr) / len(tr), 2)}
            summary = {
                "effort": effort,
                "thinking_token_budget": tb,
                "max_tokens": max_tok,
                "pass": n_ok,
                "total": len(rows),
                "pct": round(100.0 * n_ok / len(rows), 2),
                "submit_rate_pct": round(100.0 * sum(r["submitted"] for r in rows) / len(rows), 2),
                "avg_turns": round(sum(r["turns"] for r in rows) / len(rows), 2),
                "by_tier": by_tier,
                "fail_reasons": dict(Counter(r["fail_reason"] for r in rows)),
                "elapsed_sec": round(time.monotonic() - t0, 1),
            }
            (phase_dir / f"retrobench_50_{effort}_summary.json").write_text(json.dumps(summary, indent=2))
            (phase_dir / f"retrobench_50_{effort}_rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            print(f"DIAG_RETRO50_{effort.upper()}:", json.dumps(summary), flush=True)
            out_all[effort] = summary
            upload_phase(out_dir, run_tag, f"retro50_{effort}")
    finally:
        cut_svc.shutdown()
    return out_all


# ---------------------------------------------------------------------------
# Phase 3: Official LiteFold/RetroEnv-Curated Test Split (60 stratified tasks)
# ---------------------------------------------------------------------------

OFFICIAL_RETROENV_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "stock_retrieve",
            "description": "Look up whether a molecule SMILES is in the frozen PaRoutes purchasable stock inventory (102,915 leaves). Use mode='exact' for exact stock check.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "SMILES string to query in stock"},
                    "mode": {"type": "string", "enum": ["exact"], "description": "Lookup mode"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reaction_precedent_search",
            "description": "Search the frozen visible reaction/template library for literature reaction precedents that produce the given product SMILES.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_smiles": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["product_smiles"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_disconnection",
            "description": "Validate whether a proposed retrosynthetic disconnection (product_smiles <- reactants) is supported by the frozen reaction library.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_smiles": {"type": "string"},
                    "reactants": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["product_smiles", "reactants"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "emit_routes",
            "description": "Submit 1 to 5 complete recursive synthesis trees (`molecule -> reaction -> molecule`) whose every leaf is in stock.",
            "parameters": {
                "type": "object",
                "properties": {
                    "submission": {
                        "type": "object",
                        "properties": {"routes": {"type": "array", "items": {"type": "object"}}},
                        "required": ["routes"],
                    }
                },
                "required": ["submission"],
            },
        },
    },
]

_CURATED_TPLS: list | None = None


def _init_curated_worker(tpl_path: str) -> None:
    global _CURATED_TPLS
    from rdkit import RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")
    raw = json.load(open(tpl_path))
    items = sorted(raw.items(), key=lambda kv: -kv[1])[:1200]
    compiled = []
    for sm, freq in items:
        try:
            rxn = AllChem.ReactionFromSmarts(sm)
            if rxn is not None:
                compiled.append((sm, int(freq), rxn))
        except Exception:
            continue
    _CURATED_TPLS = compiled


def _curated_compute_cuts(cs: str) -> list[dict]:
    from rdkit import Chem
    assert _CURATED_TPLS is not None
    mp = Chem.MolFromSmiles(cs)
    if mp is None:
        return []
    cuts, seen = [], set()
    for sm, freq, rxn in _CURATED_TPLS:
        try:
            ps = rxn.RunReactants((mp,), maxProducts=48)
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
                    cuts.append({"reactants": list(key), "template_freq": freq})
            except Exception:
                continue
        if len(cuts) >= 20:
            break
    return cuts


class _CuratedCutService:
    def __init__(self, tpl_path: str, n_workers: int = 16) -> None:
        self._lock = threading.Lock()
        self._cache: dict[str, list[dict]] = {}
        self._inflight: dict[str, Any] = {}
        self._pool = ProcessPoolExecutor(
            max_workers=min(n_workers, max(1, (os.cpu_count() or 16) - 2)),
            initializer=_init_curated_worker,
            initargs=(tpl_path,),
        )

    def get_cuts(self, cs: str) -> list[dict]:
        with self._lock:
            if cs in self._cache:
                return self._cache[cs]
            fut = self._inflight.get(cs)
            if fut is None:
                fut = self._pool.submit(_curated_compute_cuts, cs)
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


def run_official_retroenv_curated_diag(base_url: str, model: str, out_dir: Path, run_tag: str) -> dict:
    stock_p = hf_hub_download("LiteFold/RetroEnv-Curated", "stocks/paroutes-archive-leaves.smi", repo_type="dataset")
    tpl_vis_p = hf_hub_download("LiteFold/RetroEnv-Curated", "library/templates-visible.json", repo_type="dataset")
    rxn_p = hf_hub_download("LiteFold/RetroEnv-Curated", "library/reactions.jsonl.gz", repo_type="dataset")
    pub_p = hf_hub_download("LiteFold/RetroEnv-Curated", "tasks-public/test.jsonl", repo_type="dataset")
    priv_p = hf_hub_download("LiteFold/RetroEnv-Curated", "tasks-private/test.jsonl", repo_type="dataset")

    stock = {line.strip().split()[0] for line in open(stock_p) if line.strip()}
    # Build exact visible corpus reaction lookup: product_smiles -> list of reactant lists
    vis_rxns: dict[str, list[list[str]]] = defaultdict(list)
    with gzip.open(rxn_p, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if not r.get("visible", True):
                continue
            ps = r.get("product") or r.get("product_smiles")
            rcs = r.get("reactants") or []
            if ps and rcs:
                vis_rxns[ps].append(sorted(rcs))

    pub_by_id = {json.loads(l)["task_id"]: json.loads(l) for l in open(pub_p) if l.strip()}
    priv_rows = [json.loads(l) for l in open(priv_p) if l.strip()]
    by_tier: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for pr in priv_rows:
        tier = pr["difficulty"]["tier"]
        by_tier[tier].append((pub_by_id[pr["task_id"]], pr))

    selected: list[tuple[dict, dict, str]] = []
    for tier in ("easy", "medium", "hard"):
        for pub, pr in by_tier[tier][:20]:
            selected.append((pub, pr, tier))

    cut_svc = _CuratedCutService(tpl_vis_p, n_workers=16)
    phase_dir = out_dir / "retroenv_curated_official"
    phase_dir.mkdir(parents=True, exist_ok=True)
    out_all: dict[str, Any] = {}

    def _eval_one(pub: dict, pr: dict, tier: str, effort: str, tb: int, max_tokens: int) -> dict:
        target = _canon(pub["target_smiles"])
        max_depth = int(pub.get("max_depth", 6))
        excluded = set((pub.get("constraints") or {}).get("excluded_stock") or [])
        ref_steps = []
        for route in (pr.get("reference_routes") or []):
            for st in (route.get("steps") or []):
                pc = _canon(st.get("product", ""))
                rcs = [_canon(x) for x in (st.get("reactants") or [])]
                if pc and rcs and all(x is not None for x in rcs):
                    ref_steps.append((pc, sorted(rcs)))

        def _is_valid_step(psmi: str, rsmis: list[str]) -> bool:
            pc = _canon(psmi)
            rcs = [_canon(x) for x in rsmis]
            if not pc or not rcs or any(x is None for x in rcs) or pc in rcs:
                return False
            key = sorted(rcs)
            if any(p == pc and rk == key for p, rk in ref_steps):
                return True
            if key in vis_rxns.get(pc, []):
                return True
            return any(sorted(c["reactants"]) == key for c in cut_svc.get_cuts(pc))

        def _verify_tree(node: Any, depth: int = 0) -> tuple[bool, str]:
            if not isinstance(node, dict):
                return False, "schema_not_dict"
            smi = _canon(str(node.get("smiles", "")))
            if not smi:
                return False, "invalid_smiles"
            children = node.get("children") or []
            if not children:
                if smi in stock and smi not in excluded:
                    return True, "ok"
                return False, "non_stock_leaf"
            if depth >= max_depth:
                return False, "depth_exceeded"
            rxn_node = children[0]
            if not isinstance(rxn_node, dict):
                return False, "schema_bad_rxn"
            precs = rxn_node.get("children") or []
            if not precs:
                return False, "schema_empty_precursors"
            prec_smis = []
            for ch in precs:
                if not isinstance(ch, dict):
                    return False, "schema_bad_prec"
                cs = _canon(str(ch.get("smiles", "")))
                if not cs:
                    return False, "invalid_prec_smiles"
                prec_smis.append(cs)
            if not _is_valid_step(smi, prec_smis):
                return False, "invalid_reaction"
            for ch in precs:
                ok_c, reason_c = _verify_tree(ch, depth + 1)
                if not ok_c:
                    return False, reason_c
            return True, "ok"

        prompt = (
            f"Plan a retrosynthesis for the target {target}.\n"
            f"Return 1 to {pub.get('max_routes', 5)} synthesis trees by calling `emit_routes` exactly once. "
            f"Each route's longest linear sequence may have at most {max_depth} reaction(s).\n\n"
            "The stock is not in this prompt: `stock_retrieve` is its only access surface. Every leaf must be in stock "
            "and may claim in_stock=true only after an exact lookup hit; intermediates need not be in stock.\n\n"
            'Each tree alternates molecule -> reaction -> molecule. A molecule is '
            '{"type":"mol","smiles":"...","in_stock":false,"children":[]}. '
            'A reaction has type="reaction", is_reaction=true, metadata (explanation, reaction_class, confidence), '
            'and its precursor molecules as children. Every item in submission.routes is a root molecule object '
            'whose smiles equals the target.'
        )
        msgs = [{"role": "user", "content": prompt}]
        passed, submitted, turns_used = False, False, 0
        fail_reason = "no_emit"
        max_turns = 30

        for turn in range(1, max_turns + 1):
            turns_used = turn
            if turn == max_turns and msgs[-1].get("role") != "user":
                msgs.append({"role": "user", "content": "FINAL TURN: Call `emit_routes` now with your synthesis tree."})
            try:
                body = _chat(base_url, model, _trim_msgs(msgs, 120000), OFFICIAL_RETROENV_TOOLS, 0.6, max_tokens, effort, tb, 700 + turn)
            except Exception as exc:
                fail_reason = f"api_err:{type(exc).__name__}"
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
                msgs.append({"role": "user", "content": "Use `stock_retrieve`, `reaction_precedent_search`, `validate_disconnection`, or call `emit_routes`."})
                continue
            for tc in tcs:
                fn = (tc.get("function") or {}).get("name", "")
                ra = (tc.get("function") or {}).get("arguments", "{}")
                try:
                    args = json.loads(ra) if isinstance(ra, str) else (ra or {})
                except Exception:
                    args = {}
                if fn == "stock_retrieve":
                    cs = _canon(str(args.get("query", "")))
                    hit = bool(cs and cs in stock and cs not in excluded)
                    out = json.dumps({"query": args.get("query", ""), "canonical_smiles": cs, "in_stock": hit})
                elif fn == "reaction_precedent_search":
                    cs = _canon(str(args.get("product_smiles", "")))
                    lim = max(1, min(10, int(args.get("limit") or 5)))
                    if not cs:
                        out = json.dumps({"error": "invalid_smiles"})
                    else:
                        precs = [{"reactants": r, "source": "corpus"} for r in vis_rxns.get(cs, [])[:lim]]
                        if len(precs) < lim:
                            for c in cut_svc.get_cuts(cs)[: lim - len(precs)]:
                                precs.append({"reactants": c["reactants"], "template_freq": c["template_freq"], "source": "template"})
                        out = json.dumps({"product": cs, "precedents": precs})[:3500]
                elif fn == "validate_disconnection":
                    ps = str(args.get("product_smiles", ""))
                    rcs = [str(x) for x in (args.get("reactants") or [])]
                    ok_v = _is_valid_step(ps, rcs)
                    out = json.dumps({"valid": ok_v, "product": _canon(ps), "reactants": [_canon(x) for x in rcs]})
                elif fn == "emit_routes":
                    submitted = True
                    try:
                        sub = args.get("submission") or args
                        if isinstance(sub, str):
                            sub = json.loads(sub)
                        routes = sub.get("routes") if isinstance(sub, dict) else None
                        if not isinstance(routes, list) or not routes:
                            fail_reason = "schema_empty_routes"
                        else:
                            last_err = "schema_error"
                            for rt_tree in routes:
                                if not isinstance(rt_tree, dict) or _canon(str(rt_tree.get("smiles", ""))) != target:
                                    last_err = "root_mismatch"
                                    continue
                                ok_t, err_t = _verify_tree(rt_tree, 0)
                                if ok_t:
                                    passed = True
                                    fail_reason = "pass"
                                    break
                                last_err = err_t
                            if not passed:
                                fail_reason = last_err
                    except Exception:
                        fail_reason = "schema_parse_error"
                    out = "Submission recorded."
                else:
                    out = f"Unknown tool: {fn}"
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", f"c_{turn}"), "name": fn, "content": out})
                if submitted:
                    break
            if submitted:
                break

        return {
            "task_id": pub["task_id"],
            "tier": tier,
            "max_depth": max_depth,
            "passed": int(passed),
            "submitted": int(submitted),
            "turns": turns_used,
            "fail_reason": fail_reason,
        }

    try:
        for effort, tb, max_tok, conc in [("low", 6144, 8192, 48), ("medium", 8192, 10240, 48)]:
            t0 = time.monotonic()
            print(f"=== [Phase 3] Official LiteFold/RetroEnv-Curated 60 tasks (20/20/20) | effort={effort} tb={tb} max_turns=30 ===", flush=True)
            rows = []
            with ThreadPoolExecutor(max_workers=conc) as pool:
                futs = [pool.submit(_eval_one, pub, pr, tier, effort, tb, max_tok) for pub, pr, tier in selected]
                for i, f in enumerate(as_completed(futs), 1):
                    rows.append(f.result())
                    if i % 15 == 0 or i == len(selected):
                        ok = sum(x["passed"] for x in rows)
                        sub = sum(x["submitted"] for x in rows)
                        print(f"  [RetroEnv-Curated {effort}] {i}/{len(selected)}: pass={ok}/{i} ({100*ok/i:.1f}%) sub={sub}/{i} [{time.monotonic()-t0:.0f}s]", flush=True)
            n_ok = sum(r["passed"] for r in rows)
            by_t = {}
            for tier in ("easy", "medium", "hard"):
                tr = [r for r in rows if r["tier"] == tier]
                by_t[tier] = {"pass": sum(x["passed"] for x in tr), "total": len(tr), "pct": round(100.0 * sum(x["passed"] for x in tr) / max(1, len(tr)), 2)}
            summary = {
                "benchmark": "LiteFold/RetroEnv-Curated (official test split, 20 easy / 20 medium / 20 hard)",
                "effort": effort,
                "thinking_token_budget": tb,
                "max_tokens": max_tok,
                "max_turns": 30,
                "pass": n_ok,
                "total": len(rows),
                "pct": round(100.0 * n_ok / len(rows), 2),
                "submit_rate_pct": round(100.0 * sum(r["submitted"] for r in rows) / len(rows), 2),
                "avg_turns": round(sum(r["turns"] for r in rows) / len(rows), 2),
                "by_tier": by_t,
                "fail_reasons": dict(Counter(r["fail_reason"] for r in rows)),
                "elapsed_sec": round(time.monotonic() - t0, 1),
            }
            (phase_dir / f"retroenv_curated_60_{effort}_summary.json").write_text(json.dumps(summary, indent=2))
            (phase_dir / f"retroenv_curated_60_{effort}_rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            print(f"DIAG_RETROENV_OFFICIAL_{effort.upper()}:", json.dumps(summary), flush=True)
            out_all[effort] = summary
            upload_phase(out_dir, run_tag, f"retroenv_official_{effort}")
    finally:
        cut_svc.shutdown()
    return out_all


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--run-tag", required=True)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    combined = {
        "labbench_effort_sweep": run_labbench_effort_sweep(args.base_url, args.model, args.output_dir, args.run_tag),
        "retrobench_effort_sweep": run_retrobench_effort_sweep(args.base_url, args.model, args.output_dir, args.run_tag),
        "retroenv_curated_official": run_official_retroenv_curated_diag(args.base_url, args.model, args.output_dir, args.run_tag),
    }
    (args.output_dir / "diagnostic_master_summary.json").write_text(json.dumps(combined, indent=2))
    upload_phase(args.output_dir, args.run_tag, "final_diagnostic_complete")
    print("DIAGNOSTIC_ALL_DONE:", json.dumps({k: list(v.keys()) for k, v in combined.items()}), flush=True)


if __name__ == "__main__":
    main()
