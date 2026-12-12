#!/usr/bin/env python3
"""Multi-effort 2-phase adaptive `pass@8` calibrator for Stage 7 (`V8`) on HF Jobs (`1x H200`, local vLLM 0.32.0).

Matches Halo 1.3.0 `BioChemEnvironment` bit-for-bit across all 6 domains:
  - `bix_notebook` (`list_workdir`, `edit_cell`, `submit_answer`)
  - `biolab` (`run_shell`, `submit_answer`)
  - `molbio` (`run_python`, `evaluate_design`, `submit_design`)
  - `retrogen` (`inspect_molecule`, `check_stock`, `search_disconnections`, `validate_disconnection`, `emit_route`)
  - `retro_curated` (`stock_retrieve`, `reaction_precedent_search`, `validate_disconnection`, `emit_routes`)
  - `lab_reasoning` (zero-tool verifiable reasoning + post-`<channel|>` conciseness check `<= 1600` chars)

Adaptive 2-phase `scout -> full` calibration:
  1. Runs `k_scout` (default 4) rollouts per candidate at `T=1.0, top_p=1.0` with the row's
     `reasoning_effort` (`low` / `medium` / `high`) and matched `thinking_token_budget`.
  2. Immediately stops tasks that score `0/4` (too hard) or `4/4` (saturated), saving ~45-55% GPU compute.
  3. Promotes every task in `[min_promote, max_promote]` (default `1..3 / 4`) to `k_full=8` rollouts
     for an exact, unbiased `pass@8` measurement (`2..5 / 8` target band).

Shardable across multiple parallel HF Jobs (`--shard-idx 0 --num-shards 3`) with incremental
disk checkpointing, automatic resume, and periodic HF dataset upload.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait, FIRST_COMPLETED
from functools import partial
import json
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "bio_posttrain" / "envs" / "biolab"))
sys.path.insert(0, str(REPO_ROOT / "bio_posttrain" / "envs" / "molbio"))

from bio_posttrain.training import halo_bio_env as hbe

# ---------------------------------------------------------------------------
# Effort-matched generation contract (mirrors Stage 7 Halo recipe)
# ---------------------------------------------------------------------------
EFFORT_BUDGETS: dict[str, tuple[int, int]] = {
    # (thinking_token_budget, max_tokens) — always reserves 2,048 tokens answer room
    "low": (4096, 6144),
    "medium": (6144, 8192),
    "high": (8192, 10240),
}

# Exact OpenAI tool schemas matching BioChemEnvironment._build_tool_registry()
ALL_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_workdir",
            "description": "List all files and subdirectories in the bix_notebook task workspace.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_cell",
            "description": "Append or edit a notebook cell (`contents`, optional `idx`) and execute the notebook.",
            "parameters": {
                "type": "object",
                "properties": {
                    "contents": {"type": "string", "description": "Python, %%bash, or %%R code cell contents."},
                    "idx": {"type": "integer", "description": "Optional 0-based cell index to overwrite."},
                },
                "required": ["contents"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Execute a bash command inside the biolab task workspace.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "Bash command to execute."}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_answer",
            "description": "Submit the final concise answer for biolab or bix_notebook and finish.",
            "parameters": {
                "type": "object",
                "properties": {"answer": {"type": "string", "description": "Non-empty concise final answer."}},
                "required": ["answer"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Run a Python script inside the molbio task workspace containing task_data.json.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Python code to execute."}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "evaluate_design",
            "description": "Evaluate a candidate MolBio design JSON against the biophysical verifier (budget: 4 calls).",
            "parameters": {
                "type": "object",
                "properties": {"design_json": {"type": "string", "description": "JSON string of candidate design."}},
                "required": ["design_json"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_design",
            "description": "Submit your final MolBio design JSON and finish the episode.",
            "parameters": {
                "type": "object",
                "properties": {"design_json": {"type": "string", "description": "JSON string of final design."}},
                "required": ["design_json"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_molecule",
            "description": "Canonicalize a SMILES string and inspect formula, MW, heavy atoms, rings, and stock status.",
            "parameters": {
                "type": "object",
                "properties": {"smiles": {"type": "string", "description": "Molecule SMILES string."}},
                "required": ["smiles"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_stock",
            "description": "Check purchasable stock and exclusion status for a list of SMILES strings.",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles_list": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of SMILES strings to check.",
                    }
                },
                "required": ["smiles_list"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_disconnections",
            "description": "Search patent retrosynthetic disconnections for a product SMILES.",
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles": {"type": "string", "description": "Product SMILES to disconnect."},
                    "max_results": {"type": "integer", "description": "Max candidate disconnections (1-12)."},
                },
                "required": ["smiles"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_disconnection",
            "description": "Validate a single retrosynthetic disconnection (product -> reactants) against the frozen reaction library.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_smiles": {"type": "string", "description": "Product SMILES (retrogen)."},
                    "reactant_smiles": {"type": "array", "items": {"type": "string"}, "description": "Reactants (retrogen)."},
                    "product_smiles": {"type": "string", "description": "Product SMILES (retro_curated)."},
                    "reactants": {"type": "array", "items": {"type": "string"}, "description": "Reactants (retro_curated)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "emit_route",
            "description": "Submit the final complete retrosynthetic route JSON (list of {product, reactants} steps) and finish.",
            "parameters": {
                "type": "object",
                "properties": {"route_json": {"type": "string", "description": "JSON string of the route steps list."}},
                "required": ["route_json"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stock_retrieve",
            "description": "Check exact stock membership in the frozen PaRoutes building-block inventory (102,915 leaves).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Molecule SMILES to check in stock."},
                    "mode": {"type": "string", "description": "Lookup mode ('exact')."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reaction_precedent_search",
            "description": "Search the frozen visible reaction/template library for precedents producing `product_smiles`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_smiles": {"type": "string", "description": "Product SMILES."},
                    "limit": {"type": "integer", "description": "Max precedents (1-10)."},
                },
                "required": ["product_smiles"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "emit_routes",
            "description": "Submit 1 to 5 recursive synthesis trees (`molecule -> reaction -> molecule`) via `submission.routes`.",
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

# ---------------------------------------------------------------------------
# Fast parallel RDKit worker pool for RetroGen & RetroEnv-Curated cuts
# ---------------------------------------------------------------------------
_W_RETRO_TPLS: list[tuple[str, int, Any]] = []
_W_CURATED_TPLS: list[tuple[str, int, Any]] = []


def _init_rdkit_worker(retrogen_cache_dir: str, curated_tpl_path: str) -> None:
    from rdkit import RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    global _W_RETRO_TPLS, _W_CURATED_TPLS

    rg_path = Path(retrogen_cache_dir) / "top_templates.json"
    if rg_path.exists():
        raw = json.loads(rg_path.read_text(encoding="utf-8"))
        for r in raw[:600]:
            sm = r.get("smarts") or r.get("template")
            if sm:
                try:
                    rxn = AllChem.ReactionFromSmarts(sm)
                    if rxn is not None:
                        _W_RETRO_TPLS.append((sm, int(r.get("freq", r.get("count", 1))), rxn))
                except Exception:
                    pass

    ct_path = Path(curated_tpl_path) if curated_tpl_path else None
    if ct_path is not None and ct_path.is_file():
        raw = json.loads(ct_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            items = sorted(raw.items(), key=lambda kv: -int(kv[1]))[:1200]
            for sm, freq in items:
                try:
                    rxn = AllChem.ReactionFromSmarts(sm)
                    if rxn is not None:
                        _W_CURATED_TPLS.append((sm, int(freq), rxn))
                except Exception:
                    pass
        else:
            for r in raw[:1200]:
                sm = r.get("smarts") or r.get("reaction_smarts") or r.get("template")
                if sm:
                    try:
                        rxn = AllChem.ReactionFromSmarts(sm)
                        if rxn is not None:
                            _W_CURATED_TPLS.append((sm, int(r.get("count", r.get("freq", 1))), rxn))
                    except Exception:
                        pass


def _worker_compute_cuts(kind: str, cs: str) -> list[dict[str, Any]]:
    from rdkit import Chem

    mp = Chem.MolFromSmiles(cs)
    if mp is None:
        return []
    tpls = _W_RETRO_TPLS if kind == "retrogen" else _W_CURATED_TPLS
    limit = 16 if kind == "retrogen" else 20
    cuts: list[dict[str, Any]] = []
    seen: set[tuple[str, ...]] = set()
    for _, freq, rxn in tpls:
        try:
            ps = rxn.RunReactants((mp,), maxProducts=48)
        except Exception:
            continue
        for tup in ps:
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
                key = tuple(sorted(rcs))
                if ok and key not in seen:
                    seen.add(key)
                    if kind == "retrogen":
                        cuts.append({
                            "reactants": list(key),
                            "patent_freq": freq,
                            "atom_economy_pct": hbe._atom_economy(cs, list(key)),
                        })
                    else:
                        cuts.append({"reactants": list(key), "template_freq": freq})
            except Exception:
                continue
        if len(cuts) >= limit:
            break
    return cuts


class _FastCutService:
    """Thread-safe deduplicating RDKit cut cache backed by spawn ProcessPoolExecutor (zero fork deadlock)."""

    def __init__(self, retrogen_cache_dir: str, curated_tpl_path: str, max_workers: int = 12):
        self._pool = ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_rdkit_worker,
            initargs=(retrogen_cache_dir, curated_tpl_path),
        )
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self._inflight: dict[tuple[str, str], Any] = {}

    def get_cuts(self, kind: str, cs: str) -> list[dict[str, Any]]:
        key = (kind, cs)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
            fut = self._inflight.get(key)
            if fut is None:
                fut = self._pool.submit(_worker_compute_cuts, kind, cs)
                self._inflight[key] = fut
        try:
            res = fut.result(timeout=60)
        except Exception:
            res = []
        with self._lock:
            self._cache[key] = res
            self._inflight.pop(key, None)
        return res

    def close(self) -> None:
        self._pool.shutdown(wait=False)


# ---------------------------------------------------------------------------
# Lightweight OpenAI HTTP client (vLLM 0.32.0 with thinking_token_budget)
# ---------------------------------------------------------------------------
def call_vllm_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    effort: str,
    temperature: float,
    top_p: float,
    tools: list[dict[str, Any]] | None = None,
    timeout: int = 240,
) -> dict[str, Any]:
    tb, max_tok = EFFORT_BUDGETS[effort]
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tok,
        "reasoning_effort": effort,
        "thinking_token_budget": tb,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"vLLM call failed after 3 retries: {last_err}")


# ---------------------------------------------------------------------------
# Standalone episode runner (exact BioChemEnvironment semantics)
# ---------------------------------------------------------------------------
def _run_notebook_cells(cells: list[str], cwd: Path, active_idx: int | None, cmd_timeout: int) -> str:
    # Reuse BioChemEnvironment's exact method via lightweight dummy holder
    dummy = type("_NB", (), {"cmd_timeout": cmd_timeout})()
    return hbe.BioChemEnvironment._run_notebook_cells(dummy, cells, cwd, active_idx=active_idx)


def _list_dir_recursive(path: Path) -> dict[str, Any]:
    return hbe.BioChemEnvironment._list_dir_recursive(path)


def run_single_episode(
    row: dict[str, Any],
    rollout_idx: int,
    base_url: str,
    model: str,
    retrogen_cache_dir: str,
    cut_svc: _FastCutService,
    max_turns: int = 16,
    cmd_timeout: int = 25,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> dict[str, Any]:
    t0 = time.time()
    spec = json.loads(row["answer"]) if isinstance(row["answer"], str) else dict(row["answer"])
    domain = str(spec["domain"]).lower()
    family = str(spec["family"])
    difficulty = int(spec.get("difficulty", 2))
    effort = str(row.get("reasoning_effort") or "low").lower()
    if effort not in EFFORT_BUDGETS:
        effort = "low"

    wdir: Path | None = None
    nb_cells: list[str] = []
    molbio_task = None
    molbio_eval_fn = None
    molbio_evals_used = 0
    ideal = ""
    eval_mode = "str_verifier"
    retro_task: dict[str, Any] = {}
    retro_excluded: set[str] = set()
    retro_search_cap = 6
    retro_searches_used = 0
    retro_hide_stock = False
    curated_task: dict[str, Any] = {}
    curated_excluded: set[str] = set()

    try:
        if domain in ("biolab", "bix_notebook"):
            reg = hbe.load_biolab_registry()
            wdir = Path(tempfile.mkdtemp(prefix=f"cal_{domain}_{family}_"))
            meta = reg[family](seed=int(spec["seed"]), difficulty=difficulty, out_dir=wdir)
            ideal = str(meta["ideal"])
            eval_mode = str(meta.get("eval_mode", "str_verifier"))
        elif domain == "lab_reasoning":
            lr = hbe.load_lab_reasoning_module()
            meta = lr.LAB_REASONING_GENERATORS[family](seed=int(spec["seed"]), difficulty=difficulty)
            ideal = str(meta["ideal"])
            eval_mode = str(meta.get("eval_mode", "mcq_letter"))
        elif domain == "molbio":
            seed = int(spec["seed"])
            mods = hbe.load_molbio_modules()
            mc = mods["core"]
            if family in (mods["v4"].ENV_NAME, mods["v5"].ENV_NAME):
                ver = mods["v4"] if family == mods["v4"].ENV_NAME else mods["v5"]
                molbio_task = ver.build_task(mc._build_task("pcr_primer_design", difficulty, seed), seed)
                molbio_eval_fn = partial(ver.evaluate_design, base_verifier=mc._evaluate_molbio_design)
            elif family == mods["v3"].ENV_NAME:
                molbio_task = mods["v3"].build_task(family, difficulty, seed)
                molbio_eval_fn = mods["v3"].evaluate_design
            elif family in mods["v6"].REMY_V6_ENVS:
                molbio_task = mods["v6"].build_task(family, difficulty, seed)
                molbio_eval_fn = mods["v6"].evaluate_design
            elif family in mods["v7"].MOLBIO_V7_ENVS:
                molbio_task = mods["v7"].build_task(family, difficulty, seed)
                molbio_eval_fn = mods["v7"].evaluate_design
            else:
                molbio_task = mc._build_task(family, difficulty, seed)
                molbio_eval_fn = mc._evaluate_molbio_design
            wdir = Path(tempfile.mkdtemp(prefix=f"cal_molbio_{family}_"))
            payload = {k: v for k, v in molbio_task.items() if k != "prompt"}
            if family == "codon_optimization_cloning":
                payload["ecoli_codon_weights"] = mc.ECOLI_CODON_WEIGHTS
                payload["restriction_sites"] = {k: mc.RESTRICTION_SITES[k] for k in molbio_task["forbidden_enzymes"]}
            (wdir / "task_data.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        elif domain == "retrogen":
            rt = hbe.load_retrogen_runtime(retrogen_cache_dir)
            pool = rt["pools"].get(family) or []
            wanted = hbe._canon(spec.get("target_smiles") or "") if spec.get("target_smiles") else None
            retro_task = next((c for c in pool if wanted and c.get("target_smiles") == wanted), None) or pool[int(spec.get("task_idx") or 0) % len(pool)]
            retro_excluded = set(retro_task.get("excluded_stock") or [])
            if family == "retro_partner_blind_hard" and difficulty >= 3:
                retro_search_cap = 0
            elif family == "retro_forward_bugfix_hard":
                retro_search_cap = 4
            elif family in ("retro_curriculum_3step_hard", "retro_curriculum_4step_hard"):
                retro_search_cap = 8
            else:
                retro_search_cap = 6
            retro_hide_stock = family in (
                "retro_partner_blind_hard",
                "retro_green_multi_excl_hard",
                "retro_curriculum_2step",
                "retro_curriculum_3step_hard",
                "retro_curriculum_4step_hard",
                "retro_convergent_depth",
                "retro_forward_bugfix_hard",
            )
        elif domain == "retro_curated":
            rt_c = hbe.load_retro_curated_runtime()
            tid = str(spec.get("curated_id") or spec.get("task_id") or "")
            curated_task = rt_c["train_by_id"].get(tid) or rt_c["train_list"][int(spec.get("task_idx") or 0) % len(rt_c["train_list"])]
            curated_excluded = set((curated_task.get("constraints") or {}).get("excluded_stock") or [])
        else:
            raise ValueError(f"Unsupported domain: {domain}")

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": hbe.SYSTEM_PROMPT},
            {"role": "user", "content": row["prompt"]},
        ]
        # Zero-tool for lab_reasoning; all Halo schemas for multi-turn (matches Halo NativeToolUseEnvironment)
        tools_for_call = None if domain == "lab_reasoning" else ALL_TOOL_SCHEMAS
        ep_max_turns = 1 if domain == "lab_reasoning" else max_turns

        passed = False
        submitted = False
        concise_ok = True
        raw_chars = 0
        detail = "not_submitted"
        turns_used = 0
        total_comp_tokens = 0
        finish_reason = ""

        def _retro_validate(psmi: str, rsmis: list[str]) -> dict[str, Any]:
            rt = hbe.load_retrogen_runtime(retrogen_cache_dir)
            pc = hbe._canon(psmi)
            if pc is None:
                return {"valid": False, "error": f"Invalid product SMILES: {psmi}"}
            rcs = []
            for rs in rsmis:
                rc = hbe._canon(rs)
                if rc is None:
                    return {"valid": False, "error": f"Invalid reactant SMILES: {rs}"}
                rcs.append(rc)
            if not rcs or pc in rcs:
                return {"valid": False, "error": "Empty reactants or self-loop"}
            key = sorted(rcs)
            ref_steps = retro_task.get("reference_steps") or []
            tpl_match = any(st["product"] == pc and sorted(st["reactants"]) == key for st in ref_steps)
            if not tpl_match:
                for c in cut_svc.get_cuts("retrogen", pc):
                    if sorted(c["reactants"]) == key:
                        tpl_match = True
                        break
            stock_status = {r: (r in rt["stock"] and r not in retro_excluded) for r in rcs}
            return {
                "valid": tpl_match,
                "product": pc,
                "reactants": rcs,
                "atom_economy_pct": hbe._atom_economy(pc, rcs),
                "stock_status": stock_status,
                "all_in_stock": all(stock_status.values()),
                "excluded_reactants_used": [r for r in rcs if r in retro_excluded],
            }

        def _curated_valid_step(psmi: str, rsmis: list[str]) -> bool:
            rt_c = hbe.load_retro_curated_runtime()
            pc = hbe._canon(psmi)
            rcs = [hbe._canon(x) for x in rsmis]
            if not pc or not rcs or any(x is None for x in rcs) or pc in rcs:
                return False
            key = sorted(rcs)
            if key in rt_c["vis_rxns"].get(pc, []):
                return True
            return any(sorted(c["reactants"]) == key for c in cut_svc.get_cuts("retro_curated", pc))

        for turn in range(1, ep_max_turns + 1):
            if (time.time() - t0) > 780.0:
                finish_reason = "episode_timeout"
                detail = "episode_timeout_780s"
                break
            turns_used = turn
            resp = call_vllm_chat(
                base_url=base_url,
                model=model,
                messages=messages,
                effort=effort,
                temperature=temperature,
                top_p=top_p,
                tools=tools_for_call,
            )
            choice = resp["choices"][0]
            msg = choice["message"]
            finish_reason = str(choice.get("finish_reason") or "")
            usage = resp.get("usage") or {}
            total_comp_tokens += int(usage.get("completion_tokens") or 0)

            content = msg.get("content") or ""
            tool_calls = msg.get("tool_calls") or []
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if msg.get("reasoning_content"):
                assistant_msg["reasoning_content"] = msg["reasoning_content"]
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)

            if domain == "lab_reasoning":
                lr = hbe.load_lab_reasoning_module()
                passed, detail = lr.grade_lab_reasoning(content, ideal, eval_mode)
                raw_chars = len(content)
                concise_ok = raw_chars <= 1600
                submitted = bool(
                    re.search(r"<answer>\s*.*?\s*</answer>", content, re.DOTALL | re.I)
                    or re.search(r"\[ANSWER\]\s*.*?\s*\[/ANSWER\]", content, re.DOTALL | re.I)
                )
                break

            if not tool_calls:
                if turn < ep_max_turns:
                    messages.append({
                        "role": "user",
                        "content": "Please use the appropriate tool to continue or submit your final answer.",
                    })
                continue

            terminal = False
            for tc in tool_calls:
                fn = tc["function"]["name"]
                raw_args = tc["function"].get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception as exc:
                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": f"Argument parse error: {exc}"})
                    continue

                try:
                    if fn == "list_workdir" and domain == "bix_notebook":
                        out = json.dumps(_list_dir_recursive(wdir), indent=2)
                    elif fn == "edit_cell" and domain == "bix_notebook":
                        c_idx = args.get("idx")
                        try:
                            c_idx = int(c_idx) if c_idx is not None else None
                        except Exception:
                            c_idx = None
                        if c_idx is None or c_idx < 0 or c_idx >= len(nb_cells):
                            nb_cells.append(str(args.get("contents", "")))
                            active_idx = len(nb_cells) - 1
                            hdr = f"Appended new cell (#{active_idx})."
                        else:
                            nb_cells[c_idx] = str(args.get("contents", ""))
                            active_idx = c_idx
                            hdr = f"Edited cell #{c_idx}."
                        md = _run_notebook_cells(nb_cells, wdir, active_idx, cmd_timeout)
                        out = f"{hdr}\n\nMarkdown representation of notebook contents (/workspace/notebook.ipynb):\n\n{md}"
                    elif fn == "run_shell" and domain == "biolab":
                        out = hbe._run_subprocess_cmd(["bash", "-lc", str(args.get("command", ""))], cwd=wdir, timeout_sec=cmd_timeout)
                    elif fn == "submit_answer" and domain in ("biolab", "bix_notebook"):
                        raw_pred = str(args.get("answer") or "").strip()
                        m_xml = re.search(r"<answer>\s*(.*?)\s*</answer>", raw_pred, re.DOTALL | re.I)
                        pred = m_xml.group(1).strip() if m_xml else raw_pred
                        if not pred:
                            out = "Refused: submit_answer requires a non-empty 'answer' string."
                        else:
                            passed, detail = hbe.grade_biolab_deterministic(pred, ideal, eval_mode)
                            submitted = True
                            terminal = True
                            out = f"Submitted answer: {pred}"
                    elif fn == "run_python" and domain == "molbio":
                        script = wdir / "_run.py"
                        script.write_text(str(args.get("code", "")), encoding="utf-8")
                        out = hbe._run_subprocess_cmd([sys.executable, str(script)], cwd=wdir, timeout_sec=cmd_timeout)
                    elif fn == "evaluate_design" and domain == "molbio":
                        if molbio_evals_used >= 4:
                            out = "Refused: evaluate_design budget (4) exhausted. Call submit_design now."
                        else:
                            molbio_evals_used += 1
                            design = hbe.BioChemEnvironment._parse_json_obj(args.get("design_json"))
                            out = json.dumps(molbio_eval_fn(molbio_task, design), ensure_ascii=False)[:3000]
                    elif fn == "submit_design" and domain == "molbio":
                        try:
                            design = hbe.BioChemEnvironment._parse_json_obj(args.get("design_json"))
                            res = molbio_eval_fn(molbio_task, design)
                            passed = bool(res.get("all_pass") if "all_pass" in res else res.get("passed"))
                            fails = res.get("failed_checks", res.get("failures", []))
                            detail = "molbio_pass" if passed else f"molbio_fail:{str(fails)[:120]}"
                        except Exception as exc:
                            passed, detail = False, f"molbio_parse_err:{exc}"
                        submitted = True
                        terminal = True
                        out = "Design recorded."
                    elif fn == "inspect_molecule" and domain == "retrogen":
                        from rdkit import Chem
                        from rdkit.Chem import Descriptors, rdMolDescriptors

                        rt = hbe.load_retrogen_runtime(retrogen_cache_dir)
                        cs = hbe._canon(str(args.get("smiles", "")))
                        if cs is None:
                            out = json.dumps({"valid": False, "error": "Invalid SMILES"})
                        else:
                            m = Chem.MolFromSmiles(cs)
                            out = json.dumps({
                                "valid": True,
                                "canonical_smiles": cs,
                                "formula": rdMolDescriptors.CalcMolFormula(m),
                                "mw": round(float(Descriptors.MolWt(m)), 2),
                                "heavy_atoms": int(m.GetNumHeavyAtoms()),
                                "rings": int(Descriptors.RingCount(m)),
                                "in_stock": (cs in rt["stock"]) and (cs not in retro_excluded),
                                "is_excluded": cs in retro_excluded,
                            })
                    elif fn == "check_stock" and domain == "retrogen":
                        rt = hbe.load_retrogen_runtime(retrogen_cache_dir)
                        res_d = {}
                        for s in (args.get("smiles_list") or [])[:30]:
                            cs = hbe._canon(str(s))
                            if cs is None:
                                res_d[str(s)] = {"valid": False}
                            else:
                                res_d[str(s)] = {
                                    "valid": True,
                                    "canonical_smiles": cs,
                                    "in_stock": (cs in rt["stock"]) and (cs not in retro_excluded),
                                    "is_excluded": cs in retro_excluded,
                                }
                        out = json.dumps(res_d)
                    elif fn == "search_disconnections" and domain == "retrogen":
                        if retro_searches_used >= retro_search_cap:
                            out = f"Refused: search_disconnections cap ({retro_search_cap}) reached."
                        else:
                            retro_searches_used += 1
                            rt = hbe.load_retrogen_runtime(retrogen_cache_dir)
                            cs = hbe._canon(str(args.get("smiles", "")))
                            if cs is None:
                                out = json.dumps({"error": "Invalid SMILES"})
                            else:
                                cached = cut_svc.get_cuts("retrogen", cs)
                                lim = min(int(args.get("max_results") or 6), 3 if retro_hide_stock else 6)
                                out_cuts = []
                                for c in cached[: max(1, lim)]:
                                    item = dict(c)
                                    if not retro_hide_stock:
                                        item["all_in_stock"] = all((r in rt["stock"] and r not in retro_excluded) for r in c["reactants"])
                                        item["any_excluded"] = any(r in retro_excluded for r in c["reactants"])
                                    out_cuts.append(item)
                                out = json.dumps({"product": cs, "n_candidates": len(out_cuts), "candidates": out_cuts})[:3500]
                    elif fn == "validate_disconnection" and domain in ("retrogen", "retro_curated"):
                        psmi = args.get("product_smiles") or args.get("target_smiles") or ""
                        rsmis = [str(x) for x in (args.get("reactants") if args.get("reactants") is not None else (args.get("reactant_smiles") or []))]
                        if domain == "retro_curated":
                            ok_v = _curated_valid_step(psmi, rsmis)
                            out = json.dumps({"valid": ok_v, "product": hbe._canon(psmi), "reactants": [hbe._canon(x) for x in rsmis]})
                        else:
                            out = json.dumps(_retro_validate(psmi, rsmis))
                    elif fn == "emit_route" and domain == "retrogen":
                        rt = hbe.load_retrogen_runtime(retrogen_cache_dir)
                        rj = args.get("route_json")
                        target = retro_task["target_smiles"]
                        passed, detail = False, "invalid_json"
                        try:
                            parsed = json.loads(rj) if isinstance(rj, str) else rj
                            steps = parsed.get("steps") if isinstance(parsed, dict) else parsed
                            if isinstance(steps, list) and steps:
                                prod_to_step = {}
                                ok_s = True
                                for st in steps:
                                    if not isinstance(st, dict):
                                        ok_s, detail = False, "malformed_step"
                                        break
                                    v = _retro_validate(st.get("product", ""), st.get("reactants") or [])
                                    if not v["valid"]:
                                        ok_s, detail = False, "invalid_cut"
                                        break
                                    if v["excluded_reactants_used"]:
                                        ok_s, detail = False, "used_excluded_stock"
                                        break
                                    prod_to_step[v["product"]] = v
                                if ok_s and target not in prod_to_step:
                                    ok_s, detail = False, "target_not_produced"
                                if ok_s:
                                    visited: set[str] = set()

                                    def _dfs(ms: str) -> str | None:
                                        if ms in visited:
                                            return "cycle_detected"
                                        if ms in prod_to_step:
                                            visited.add(ms)
                                            for r in prod_to_step[ms]["reactants"]:
                                                e = _dfs(r)
                                                if e:
                                                    return e
                                            visited.remove(ms)
                                            return None
                                        if ms in retro_excluded:
                                            return "excluded_leaf"
                                        if ms not in rt["stock"]:
                                            return "non_stock_leaf"
                                        return None

                                    err = _dfs(target)
                                    if err:
                                        detail = err
                                    else:
                                        passed, detail = True, "all_checks_passed"
                        except Exception as exc:
                            detail = f"parse_err:{exc}"
                        submitted = True
                        terminal = True
                        out = "Route recorded."
                    elif fn == "stock_retrieve" and domain == "retro_curated":
                        rt_c = hbe.load_retro_curated_runtime()
                        cs = hbe._canon(str(args.get("query") or ""))
                        hit = bool(cs and cs in rt_c["stock"] and cs not in curated_excluded)
                        out = json.dumps({"query": args.get("query"), "mode": args.get("mode", "exact"), "canonical_smiles": cs, "in_stock": hit})
                    elif fn == "reaction_precedent_search" and domain == "retro_curated":
                        rt_c = hbe.load_retro_curated_runtime()
                        cs = hbe._canon(str(args.get("product_smiles") or ""))
                        lim = max(1, min(10, int(args.get("limit") or 5)))
                        if not cs:
                            out = json.dumps({"error": "invalid_smiles"})
                        else:
                            precs = [{"reactants": r, "source": "corpus"} for r in rt_c["vis_rxns"].get(cs, [])[:lim]]
                            if len(precs) < lim:
                                for c in cut_svc.get_cuts("retro_curated", cs)[: lim - len(precs)]:
                                    precs.append({"reactants": c["reactants"], "template_freq": c["template_freq"], "source": "template"})
                            out = json.dumps({"product": cs, "precedents": precs})[:3500]
                    elif fn == "emit_routes" and domain == "retro_curated":
                        rt_c = hbe.load_retro_curated_runtime()
                        sub_obj = args.get("submission")
                        target = hbe._canon(curated_task["target_smiles"])
                        max_depth = int(curated_task.get("max_depth", 6))

                        def _vtree(node: Any, depth: int = 0) -> tuple[bool, str]:
                            if not isinstance(node, dict):
                                return False, "schema_not_dict"
                            smi = hbe._canon(str(node.get("smiles", "")))
                            if not smi:
                                return False, "invalid_smiles"
                            ch = node.get("children") or []
                            if not ch:
                                if smi in rt_c["stock"] and smi not in curated_excluded:
                                    return True, "ok"
                                return False, "non_stock_leaf"
                            if depth >= max_depth:
                                return False, "depth_exceeded"
                            rxn_node = ch[0]
                            if not isinstance(rxn_node, dict):
                                return False, "schema_bad_rxn"
                            precs = rxn_node.get("children") or []
                            if not precs:
                                return False, "schema_empty_precursors"
                            psmis = []
                            for p in precs:
                                if not isinstance(p, dict):
                                    return False, "schema_bad_prec"
                                cs = hbe._canon(str(p.get("smiles", "")))
                                if not cs:
                                    return False, "invalid_prec_smiles"
                                psmis.append(cs)
                            if not _curated_valid_step(smi, psmis):
                                return False, "invalid_reaction"
                            for p in precs:
                                okc, errc = _vtree(p, depth + 1)
                                if not okc:
                                    return False, errc
                            return True, "ok"

                        passed, detail = False, "schema_error"
                        try:
                            sub = json.loads(sub_obj) if isinstance(sub_obj, str) else sub_obj
                            routes = sub.get("routes") if isinstance(sub, dict) else None
                            if not isinstance(routes, list) or not routes:
                                detail = "schema_empty_routes"
                            else:
                                last_err = "schema_error"
                                for rt_tree in routes:
                                    if not isinstance(rt_tree, dict) or hbe._canon(str(rt_tree.get("smiles", ""))) != target:
                                        last_err = "root_mismatch"
                                        continue
                                    okt, errt = _vtree(rt_tree, 0)
                                    if okt:
                                        passed, detail = True, "all_checks_passed"
                                        break
                                    last_err = errt
                                if not passed:
                                    detail = last_err
                        except Exception as exc:
                            detail = f"parse_error:{type(exc).__name__}"
                        submitted = True
                        terminal = True
                        out = f"Routes recorded. verified={passed} ({detail})"
                    else:
                        out = f"Refused: tool '{fn}' is not allowed for domain '{domain}'."
                except Exception as exc:
                    out = f"Tool execution error ({fn}): {type(exc).__name__}: {exc}"

                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": str(out)[:4500]})

            if terminal:
                break

        return {
            "rollout_idx": rollout_idx,
            "passed": bool(passed),
            "submitted": bool(submitted),
            "concise_ok": bool(concise_ok),
            "raw_chars": raw_chars,
            "turns": turns_used,
            "comp_tokens": total_comp_tokens,
            "finish_reason": finish_reason,
            "detail": detail,
            "elapsed_sec": round(time.time() - t0, 2),
        }
    except Exception as exc:
        return {
            "rollout_idx": rollout_idx,
            "passed": False,
            "submitted": False,
            "concise_ok": False,
            "raw_chars": 0,
            "turns": 0,
            "comp_tokens": 0,
            "finish_reason": "exception",
            "detail": f"exc:{type(exc).__name__}:{str(exc)[:140]}",
            "elapsed_sec": round(time.time() - t0, 2),
        }
    finally:
        if wdir is not None:
            shutil.rmtree(wdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Main adaptive 2-phase sharded driver
# ---------------------------------------------------------------------------
def upload_shard(out_dir: Path, hf_repo: str, hf_subdir: str, tag: str) -> None:
    token = os.environ.get("HF_TOKEN")
    if not token or not hf_repo:
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.upload_folder(
            folder_path=str(out_dir),
            path_in_repo=hf_subdir,
            repo_id=hf_repo,
            repo_type="dataset",
            commit_message=f"Stage 7 calibration progress ({tag})",
        )
        print(f"  [HF UPLOAD OK] {hf_repo}/{hf_subdir} ({tag})", flush=True)
    except Exception as exc:
        print(f"  [HF UPLOAD WARN] {exc}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--k-scout", type=int, default=4)
    ap.add_argument("--k-full", type=int, default=8)
    ap.add_argument("--min-promote", type=int, default=1)
    ap.add_argument("--max-promote", type=int, default=3)
    ap.add_argument("--max-turns", type=int, default=16)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--rdkit-workers", type=int, default=12)
    ap.add_argument("--retrogen-cache-dir", type=str, default="/data/hf_jobs_cache/retrogen_v1")
    ap.add_argument("--hf-repo", type=str, default="hackhalogemmabio/halo-ft-gemma-bio-datasets")
    ap.add_argument("--hf-subdir", type=str, default="stage7_calibration")
    ap.add_argument("--upload-every", type=int, default=30)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    shard_tag = f"shard{args.shard_idx}of{args.num_shards}"
    out_jsonl = args.output_dir / f"cal_{shard_tag}.jsonl"
    summary_json = args.output_dir / f"cal_{shard_tag}_summary.json"

    all_rows = [json.loads(l) for l in args.candidates.read_text(encoding="utf-8").splitlines() if l.strip()]
    shard_rows = [r for i, r in enumerate(all_rows) if (i % args.num_shards) == args.shard_idx]

    # Resume support
    done_ids: set[str] = set()
    results: list[dict[str, Any]] = []
    if out_jsonl.exists():
        for l in out_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                rec = json.loads(l)
                done_ids.add(rec["task_id"])
                results.append(rec)

    todo_rows = []
    for r in shard_rows:
        spec = json.loads(r["answer"]) if isinstance(r["answer"], str) else r["answer"]
        if spec["task_id"] not in done_ids:
            todo_rows.append((spec["task_id"], spec, r))

    print(
        f"=== Stage 7 Calibrator [{shard_tag}] | total={len(shard_rows)} done={len(done_ids)} todo={len(todo_rows)} "
        f"| k_scout={args.k_scout} -> k_full={args.k_full} (promote {args.min_promote}..{args.max_promote}) "
        f"| conc={args.concurrency} max_turns={args.max_turns} ===",
        flush=True,
    )

    # Preload shared runtimes once before launching threads
    hbe.load_biolab_registry()
    hbe.load_lab_reasoning_module()
    hbe.load_molbio_modules()
    if any(sp["domain"] == "retrogen" for _, sp, _ in todo_rows):
        hbe.load_retrogen_runtime(args.retrogen_cache_dir)
    curated_tpl = ""
    if any(sp["domain"] == "retro_curated" for _, sp, _ in todo_rows):
        rt_c = hbe.load_retro_curated_runtime()
        curated_tpl = str(Path(rt_c.get("cache_dir", "/tmp/retro_curated_cache")) / "library" / "templates-visible.json")
        if not Path(curated_tpl).exists():
            # Fallback: find downloaded HF cache path
            from huggingface_hub import hf_hub_download

            curated_tpl = hf_hub_download("LiteFold/RetroEnv-Curated", "library/templates-visible.json", repo_type="dataset")

    print("  [BOOT] Starting spawn RDKit worker pool...", flush=True)
    cut_svc = _FastCutService(args.retrogen_cache_dir, curated_tpl, max_workers=args.rdkit_workers)
    probe_rg = cut_svc.get_cuts("retrogen", "CC(=O)Oc1ccccc1C(=O)O")
    probe_rc = cut_svc.get_cuts("retro_curated", "CC(=O)Oc1ccccc1C(=O)O") if curated_tpl else []
    print(f"  [BOOT] RDKit worker pool READY! (probe cuts: retrogen={len(probe_rg)}, retro_curated={len(probe_rc)})", flush=True)
    t_start = time.time()

    try:
        completed_since_upload = 0
        task_queue = list(todo_rows)
        q_idx = 0
        # Track active per-task state in a continuous non-blocking streaming pool (ZERO batch barriers!)
        task_runs: dict[str, list[dict[str, Any]]] = {}
        task_meta: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        task_target_k: dict[str, int] = {}
        task_promoted: set[str] = set()
        inflight: dict[Any, str] = {}
        max_inflight = max(8, args.concurrency)
        last_heartbeat = time.time()

        def _fill_pool(pool: ThreadPoolExecutor) -> None:
            nonlocal q_idx
            while len(inflight) < max_inflight and q_idx < len(task_queue):
                tid, spec, row = task_queue[q_idx]
                q_idx += 1
                task_runs[tid] = []
                task_meta[tid] = (spec, row)
                task_target_k[tid] = args.k_scout
                for k in range(args.k_scout):
                    fut = pool.submit(
                        run_single_episode,
                        row,
                        k,
                        args.base_url,
                        args.model,
                        args.retrogen_cache_dir,
                        cut_svc,
                        args.max_turns,
                    )
                    inflight[fut] = tid

        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            _fill_pool(pool)
            print(f"  [{shard_tag}] Streaming started: {len(inflight)} episodes in-flight across {len(task_runs)} active tasks", flush=True)

            while inflight:
                done_futs, _ = wait(inflight.keys(), timeout=30.0, return_when=FIRST_COMPLETED)
                now = time.time()
                if not done_futs:
                    if now - last_heartbeat >= 29.0:
                        print(
                            f"  [{shard_tag} HEARTBEAT] {len(results)}/{len(shard_rows)} tasks done | "
                            f"active_tasks={len(task_runs)} | inflight_eps={len(inflight)} | elapsed={now - t_start:.0f}s",
                            flush=True,
                        )
                        last_heartbeat = now
                    continue

                for fut in done_futs:
                    tid = inflight.pop(fut)
                    res_ep = fut.result()
                    task_runs[tid].append(res_ep)

                    # Check if this task completed its current phase (scout or full)
                    n_have = len(task_runs[tid])
                    n_want = task_target_k[tid]
                    if n_have < n_want:
                        continue

                    # Scout phase complete -> decide immediately whether to promote to k_full!
                    if n_want == args.k_scout and args.k_full > args.k_scout:
                        s_passes = sum(1 for r in task_runs[tid] if r["passed"])
                        if args.min_promote <= s_passes <= args.max_promote:
                            task_promoted.add(tid)
                            task_target_k[tid] = args.k_full
                            _, row = task_meta[tid]
                            for k in range(args.k_scout, args.k_full):
                                nf = pool.submit(
                                    run_single_episode,
                                    row,
                                    k,
                                    args.base_url,
                                    args.model,
                                    args.retrogen_cache_dir,
                                    cut_svc,
                                    args.max_turns,
                                )
                                inflight[nf] = tid
                            continue

                    # Task completely finished -> record immediately!
                    spec, row = task_meta.pop(tid)
                    runs = sorted(task_runs.pop(tid), key=lambda x: x["rollout_idx"])
                    task_target_k.pop(tid, None)
                    n_k = len(runs)
                    n_pass = sum(1 for r in runs if r["passed"])
                    n_sub = sum(1 for r in runs if r["submitted"])
                    n_concise = sum(1 for r in runs if r["concise_ok"])
                    rec = {
                        "task_id": tid,
                        "domain": spec["domain"],
                        "family": spec["family"],
                        "difficulty": spec.get("difficulty", 2),
                        "reasoning_effort": row.get("reasoning_effort", "low"),
                        "promoted": tid in task_promoted,
                        "k": n_k,
                        "passes": n_pass,
                        "pass_rate": round(n_pass / max(1, n_k), 4),
                        "submits": n_sub,
                        "concise_passes": sum(1 for r in runs if r["passed"] and r["concise_ok"]),
                        "concise_rate": round(n_concise / max(1, n_k), 4),
                        "avg_turns": round(sum(r["turns"] for r in runs) / max(1, n_k), 2),
                        "avg_comp_tokens": round(sum(r["comp_tokens"] for r in runs) / max(1, n_k), 1),
                        "details": Counter(r["detail"] for r in runs),
                        "prompt": row["prompt"],
                        "answer": row["answer"],
                    }
                    with out_jsonl.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    results.append(rec)
                    completed_since_upload += 1

                    if len(results) % 10 == 0 or len(results) == len(shard_rows):
                        in_2_5 = sum(1 for r in results if r["k"] == args.k_full and 2 <= r["passes"] <= 5)
                        in_3_5 = sum(1 for r in results if r["k"] == args.k_full and 3 <= r["passes"] <= 5)
                        el = time.time() - t_start
                        rate = len(results) / max(0.01, el / 60.0)
                        eta_m = (len(shard_rows) - len(results)) / max(0.01, rate)
                        print(
                            f"  [{shard_tag}] {len(results)}/{len(shard_rows)} done ({el:.0f}s, {rate:.1f} tasks/m, ETA {eta_m:.0f}m) | "
                            f"2-5/8={in_2_5} | 3-5/8={in_3_5} | inflight={len(inflight)}",
                            flush=True,
                        )
                        last_heartbeat = time.time()

                    if completed_since_upload >= args.upload_every:
                        _write_summary(results, summary_json, shard_tag, args.k_full, time.time() - t_start)
                        upload_shard(args.output_dir, args.hf_repo, args.hf_subdir, f"{shard_tag}_{len(results)}")
                        completed_since_upload = 0

                _fill_pool(pool)

        _write_summary(results, summary_json, shard_tag, args.k_full, time.time() - t_start)
        upload_shard(args.output_dir, args.hf_repo, args.hf_subdir, f"{shard_tag}_FINAL")
        print(f"=== Stage 7 Calibrator [{shard_tag}] COMPLETE in {time.time() - t_start:.1f}s ===", flush=True)
    finally:
        cut_svc.close()


def _write_summary(results: list[dict[str, Any]], path: Path, shard_tag: str, k_full: int, elapsed: float) -> None:
    by_dom: dict[str, Counter[str]] = {}
    by_eff: dict[str, Counter[str]] = {}
    for r in results:
        bucket = (
            "band_3_5" if (r["k"] == k_full and 3 <= r["passes"] <= 5)
            else "band_2" if (r["k"] == k_full and r["passes"] == 2)
            else "band_6" if (r["k"] == k_full and r["passes"] == 6)
            else "too_hard" if (r["passes"] <= 1)
            else "too_easy"
        )
        by_dom.setdefault(r["domain"], Counter())[bucket] += 1
        by_eff.setdefault(r["reasoning_effort"], Counter())[bucket] += 1
    summary = {
        "shard": shard_tag,
        "total": len(results),
        "elapsed_sec": round(elapsed, 1),
        "band_2_5": sum(1 for r in results if r["k"] == k_full and 2 <= r["passes"] <= 5),
        "band_3_5": sum(1 for r in results if r["k"] == k_full and 3 <= r["passes"] <= 5),
        "by_domain": {k: dict(v) for k, v in sorted(by_dom.items())},
        "by_effort": {k: dict(v) for k, v in sorted(by_eff.items())},
    }
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
