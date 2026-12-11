#!/usr/bin/env python3
"""Official RetroBench (150-target `LiteFold/RetroEnv-Curated/tasks-private/test.jsonl`) Modal evaluator.

Uses the cached `bio-rl-retrogen-data` Modal volume (PaRoutes stock leaves + top patent retro templates)
and runs parallel RDKit tool-use episodes against any OpenAI-compatible vLLM endpoint.
Strictly evaluation-only (NEVER used in SFT or GRPO training).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

import modal

app = modal.App("retrobench-test-eval")
vol = modal.Volume.from_name("bio-rl-retrogen-data", create_if_missing=True)
train_vol = modal.Volume.from_name("halo-bio-train", create_if_missing=True)

retro_image = modal.Image.debian_slim(python_version="3.11").pip_install("rdkit", "requests", "numpy")

SYSTEM_PROMPT = (
    "You are an expert organic chemist and retrosynthesis planning agent. "
    "Use your RDKit & retrosynthesis workbench tools to inspect molecules, propose and validate disconnections, "
    "confirm EVERY starting material leaf is in purchasable stock (`check_stock`), "
    "and finish by calling `emit_route` with the complete validated synthesis route.\n"
    "IMPORTANT: Every step in `emit_route` must be `{\"product\": \"<SMILES>\", \"reactants\": [\"<SMILES1>\", ...], \"reaction_class\": \"<name>\"}`. "
    "All reactants that are not produced by another step in your route MUST be purchasable stock leaves."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "inspect_molecule",
            "description": "Inspect a molecule with RDKit: returns canonical SMILES, formula, MW, rings, and stock status.",
            "parameters": {
                "type": "object",
                "properties": {"smiles": {"type": "string"}},
                "required": ["smiles"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_stock",
            "description": "Batch lookup whether a list of SMILES strings exist in purchasable building-block stock.",
            "parameters": {
                "type": "object",
                "properties": {"smiles_list": {"type": "array", "items": {"type": "string"}}},
                "required": ["smiles_list"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_disconnections",
            "description": "Search literature reaction templates applicable to a product SMILES and return candidate retrosynthetic cuts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_smiles": {"type": "string"},
                    "max_results": {"type": "integer"},
                },
                "required": ["product_smiles"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_disconnection",
            "description": "Validate whether a proposed retrosynthetic disconnection (product << reactants) is chemically supported.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {"type": "string"},
                    "reactants": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["product", "reactants"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "emit_route",
            "description": "Submit the final complete retrosynthesis route (list of steps from target down to purchasable stock leaves).",
            "parameters": {
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "product": {"type": "string"},
                                "reactants": {"type": "array", "items": {"type": "string"}},
                                "reaction_class": {"type": "string"},
                            },
                            "required": ["product", "reactants"],
                        },
                    }
                },
                "required": ["steps"],
            },
        },
    },
]


def _canon(smi: str) -> str | None:
    from rdkit import Chem
    if not smi or not isinstance(smi, str):
        return None
    m = Chem.MolFromSmiles(smi.strip())
    return Chem.MolToSmiles(m, canonical=True) if m is not None else None


def _chat(base_url: str, api_key: str, model: str, messages: list, tools: list, temperature: float, max_tokens: int, reasoning_effort: str, seed: int) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
        payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": reasoning_effort}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    last_err = ""
    for attempt in range(5):
        req = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions", data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                body = json.loads(r.read().decode("utf-8"))
            if body.get("choices"):
                return body
            last_err = f"empty choices: {str(body)[:200]}"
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


@app.cls(
    image=retro_image,
    cpu=2.0,
    memory=4096,
    volumes={"/vol": vol, "/data": train_vol},
    timeout=600,
    max_containers=24,
    scaledown_window=30,
)
class RetroBenchEvalWorker:
    @modal.enter()
    def load_lib(self):
        import requests
        from rdkit import RDLogger
        from rdkit.Chem import AllChem

        RDLogger.DisableLog("rdApp.*")
        d = Path("/vol/retrogen_v1")
        if not (d / "stock_canonical.txt").is_file():
            d = Path("/data/hf_jobs_cache/retrogen_v1")
        self.stock = set(x.strip() for x in (d / "stock_canonical.txt").read_text().splitlines() if x.strip())
        raw_tpls = json.loads((d / "top_templates.json").read_text())
        self.templates = [(t["smarts"], t["freq"], AllChem.ReactionFromSmarts(t["smarts"])) for t in raw_tpls[:600]]
        self._cut_cache = {}
        self.lock = threading.Lock()

        test_cache = d / "retrobench_official_test_150.jsonl"
        if not test_cache.is_file():
            r = requests.get("https://huggingface.co/datasets/LiteFold/RetroEnv-Curated/resolve/main/tasks-private/test.jsonl", timeout=90)
            r.raise_for_status()
            tmp_p = Path(f"/tmp/retrobench_test_{os.getpid()}.jsonl")
            tmp_p.write_text(r.text, encoding="utf-8")
            self.test_tasks = [json.loads(l) for l in r.text.splitlines() if l.strip()]
        else:
            self.test_tasks = [json.loads(l) for l in test_cache.read_text(encoding="utf-8").splitlines() if l.strip()]

    def _search_cuts(self, prod_smi: str, max_results: int = 6) -> dict:
        from rdkit import Chem
        cs = _canon(prod_smi)
        if cs is None:
            return {"error": f"Invalid SMILES: {prod_smi}"}
        with self.lock:
            cached = self._cut_cache.get(cs)
            if cached is None:
                mp = Chem.MolFromSmiles(cs)
                cuts = []
                seen = set()
                for _, freq, rxn in self.templates:
                    try:
                        ps = rxn.RunReactants((mp,))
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
                                cuts.append({"reactants": list(key), "patent_freq": freq})
                        except Exception:
                            continue
                    if len(cuts) >= 16:
                        break
                self._cut_cache[cs] = cuts
                cached = cuts
        out = []
        for c in cached[: max(1, min(10, int(max_results)))]:
            out.append({**c, "all_in_stock": all(r in self.stock for r in c["reactants"])})
        return {"product": cs, "n_candidates": len(out), "candidates": out}

    def _validate_step(self, prod_smi: str, react_smis: list[str], ref_steps: list[dict]) -> dict:
        pc = _canon(prod_smi)
        if pc is None:
            return {"valid": False, "error": f"Invalid product SMILES: {prod_smi}"}
        rcs = []
        for rs in react_smis:
            rc = _canon(rs)
            if rc is None:
                return {"valid": False, "error": f"Invalid reactant SMILES: {rs}"}
            rcs.append(rc)
        if not rcs or pc in rcs:
            return {"valid": False, "error": "Empty or self-loop reactants"}
        key = sorted(rcs)
        valid = any(st["product"] == pc and sorted(st["reactants"]) == key for st in ref_steps)
        if not valid:
            self._search_cuts(pc, max_results=16)
            valid = any(sorted(c["reactants"]) == key for c in self._cut_cache.get(pc, []))
        st_map = {r: (r in self.stock) for r in rcs}
        return {"valid": valid, "product": pc, "reactants": rcs, "stock_status": st_map, "all_in_stock": all(st_map.values())}

    def _verify_route(self, steps: list, target_canon: str, ref_steps: list[dict]) -> dict:
        if not steps or not isinstance(steps, list):
            return {"pass": False, "reason": "empty_steps"}
        prod_to_step = {}
        for st in steps:
            if not isinstance(st, dict):
                return {"pass": False, "reason": "malformed_step"}
            v = self._validate_step(st.get("product", ""), st.get("reactants") or [], ref_steps)
            if not v["valid"]:
                return {"pass": False, "reason": f"invalid_cut({st.get('product','')[:30]})"}
            prod_to_step[v["product"]] = v
        if target_canon not in prod_to_step:
            return {"pass": False, "reason": "target_not_produced"}
        visited = set()

        def dfs(smi: str) -> str | None:
            if smi in visited:
                return "cycle_detected"
            if smi in prod_to_step:
                visited.add(smi)
                for r in prod_to_step[smi]["reactants"]:
                    err = dfs(r)
                    if err:
                        return err
                visited.remove(smi)
                return None
            if smi not in self.stock:
                return f"non_stock_leaf({smi})"
            return None

        err = dfs(target_canon)
        return {"pass": err is None, "reason": err or "all_checks_passed", "n_steps": len(prod_to_step)}

    @modal.method()
    def eval_task(self, idx: int, base_url: str, api_key: str, model: str, max_turns: int, temperature: float, reasoning_effort: str, seed: int) -> dict:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, rdMolDescriptors

        t0 = time.monotonic()
        row = self.test_tasks[idx]
        tid = row.get("task_id", f"test_{idx}")
        target_canon = _canon(row.get("target_smiles", ""))
        ref_steps = []
        for route in (row.get("reference_routes") or []):
            for st in (route.get("steps") or []):
                pc = _canon(st.get("product", ""))
                rcs = [_canon(x) for x in (st.get("reactants") or [])]
                if pc and rcs and all(x is not None for x in rcs):
                    ref_steps.append({"product": pc, "reactants": rcs})

        user_prompt = (
            f"RetroBench Synthesis Planning Task ({tid})\n"
            f"Target SMILES: `{target_canon}`\n\n"
            f"Plan a complete multi-step synthesis route from purchasable stock building blocks to `{target_canon}`. "
            f"Use `inspect_molecule`, `search_disconnections`, `validate_disconnection`, and `check_stock` to verify "
            f"every disconnection and confirm every leaf starting material is in stock, then call `emit_route`."
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        emitted = None
        error = None
        turns = 0
        for turn in range(max_turns):
            turns = turn + 1
            try:
                resp = _chat(base_url, api_key, model, messages, TOOLS, temperature, 2048, reasoning_effort, seed * 1000 + turn)
            except Exception as exc:
                error = str(exc)
                break
            msg = resp["choices"][0]["message"]
            tcs = msg.get("tool_calls") or []
            asst = {"role": "assistant", "content": msg.get("content") or ""}
            if msg.get("reasoning_content"):
                asst["reasoning_content"] = msg["reasoning_content"]
            if tcs:
                asst["tool_calls"] = tcs
            messages.append(asst)
            if not tcs:
                messages.append({"role": "user", "content": "Use your retrosynthesis tools or call `emit_route` to submit your validated route."})
                continue
            done = False
            for tc in tcs:
                fn = (tc.get("function") or {}).get("name", "")
                raw = (tc.get("function") or {}).get("arguments", "{}")
                try:
                    args = json.loads(raw) if isinstance(raw, str) else dict(raw)
                except Exception:
                    args = {}
                if fn == "inspect_molecule":
                    cs = _canon(args.get("smiles", ""))
                    if cs is None:
                        out = {"valid": False, "error": "Invalid SMILES"}
                    else:
                        m = Chem.MolFromSmiles(cs)
                        out = {"valid": True, "canonical_smiles": cs, "formula": rdMolDescriptors.CalcMolFormula(m), "mw": round(float(Descriptors.MolWt(m)), 2), "in_stock": cs in self.stock}
                elif fn == "check_stock":
                    smis = args.get("smiles_list") or []
                    out = {s: (_canon(s) in self.stock if _canon(s) else False) for s in smis[:50]}
                elif fn == "search_disconnections":
                    out = self._search_cuts(args.get("product_smiles", ""), int(args.get("max_results", 6)))
                elif fn == "validate_disconnection":
                    out = self._validate_step(args.get("product", ""), args.get("reactants") or [], ref_steps)
                elif fn == "emit_route":
                    emitted = args.get("steps") or []
                    out = {"status": "route_received", "n_steps": len(emitted)}
                    done = True
                else:
                    out = {"error": f"Unknown tool: {fn}"}
                messages.append({"role": "tool", "tool_call_id": tc.get("id", f"c_{turn}"), "name": fn, "content": json.dumps(out)})
            if done:
                break

        ver = self._verify_route(emitted or [], target_canon, ref_steps) if emitted else {"pass": False, "reason": "no_route_emitted"}
        return {
            "task_id": tid,
            "target_smiles": target_canon,
            "grade": int(ver["pass"]),
            "reason": ver["reason"],
            "turns": turns,
            "elapsed_sec": round(time.monotonic() - t0, 1),
            "error": error,
        }


@app.local_entrypoint()
def main(
    base_url: str,
    model: str = "google/gemma-4-26b-a4b-it",
    n_tasks: int = 150,
    max_turns: int = 12,
    temperature: float = 0.2,
    reasoning_effort: str = "low",
    seed: int = 42,
    output_dir: str = "/tmp/halo-bio-eval/retrobench",
) -> None:
    api_key = os.environ.get("MODAL_VLLM_API_KEY", "")
    w = RetroBenchEvalWorker()
    t0 = time.monotonic()
    idxs = list(range(n_tasks))
    rows = []
    for idx, res in zip(
        idxs,
        w.eval_task.map(
            idxs,
            [base_url] * n_tasks,
            [api_key] * n_tasks,
            [model] * n_tasks,
            [max_turns] * n_tasks,
            [temperature] * n_tasks,
            [reasoning_effort] * n_tasks,
            [seed] * n_tasks,
            return_exceptions=True,
        ),
    ):
        if isinstance(res, Exception):
            rows.append({"task_id": f"test_{idx}", "target_smiles": "", "grade": 0, "reason": "exception", "turns": 0, "elapsed_sec": 0.0, "error": str(res)})
        else:
            rows.append(res)
    n_pass = sum(r["grade"] for r in rows)
    n_err = sum(1 for r in rows if r["error"])
    summary = {
        "benchmark": "RetroBench (LiteFold/RetroEnv-Curated tasks-private/test.jsonl)",
        "model": model,
        "n_tasks": len(rows),
        "n_pass": n_pass,
        "pass_rate_pct": round(100.0 * n_pass / max(1, len(rows)), 2),
        "n_errors": n_err,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "retrobench_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out / "retrobench_rows.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(json.dumps(summary, indent=2))
