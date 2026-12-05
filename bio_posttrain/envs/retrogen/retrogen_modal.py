"""
RetroGen-RL: RetroBench Curriculum + 3 Original RetroBench Generalizations on Modal!
Built strictly on `LiteFold/RetroEnv-Curated` TRAIN split + real PaRoutes stock +
visible patent templates, with programmatic ZERO-CONTAMINATION verification against
all `LiteFold/RetroEnv` & `LiteFold/RetroEnv-Curated` test/heldout splits.

5 Environments (each with 200-300+ tasks = 1,200+ deterministic RetroGen-RL tasks):
  1. retro_curriculum_1step   : 1-step stock-grounded retrosynthesis (bridges Gemma 4 from 0% -> ~4/8)
  2. retro_curriculum_2step   : 2-step stock-grounded retrosynthesis (RetroBench core progression)
  3. retro_route_repair       : Broken 2-3 step route diagnosis & repair (RetroBench generalization #1)
  4. retro_green_constrained  : Excluded-stock / atom-economy / green-chem constrained retro (generalization #2)
  5. retro_reagent_partner    : Missing coupling-partner & selectivity completion (generalization #3)

Also audits & converts 1,500 verified recovery trajectories from `AdithyaSK/RetroEnv-SFT`
(`chemist/train.jsonl`) into Halo 1.3.0 SFT format with guaranteed zero test/heldout leakage!
"""

import json
import math
import os
import random
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

app = modal.App("retrogen-rl-factory")
vol = modal.Volume.from_name("bio-rl-retrogen-data", create_if_missing=True)

retro_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("rdkit", "requests", "numpy")
)

BASE = str(Path(__file__).resolve().parents[1])
CPU_COST_PER_SEC = 2.0 * 0.0000131 + 4.0 * 0.00000222

SYSTEM_PROMPT = (
    "You are an expert organic chemist and retrosynthesis planning agent. "
    "Use your RDKit & retrosynthesis workbench tools to inspect molecules, propose and validate disconnections, "
    "confirm EVERY starting material leaf is in purchasable stock (`check_stock`), check any process/green constraints, "
    "and finish by calling `emit_route` with the complete validated synthesis route.\n"
    "IMPORTANT: Every step in `emit_route` must be `{\"product\": \"<SMILES>\", \"reactants\": [\"<SMILES1>\", ...], \"reaction_class\": \"<name>\"}`. "
    "All reactants that are not produced by another step in your route MUST be purchasable stock leaves (and not excluded)."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "inspect_molecule",
            "description": "Inspect a molecule with RDKit: returns canonical SMILES, formula, MW, rings, functional groups, and stock status.",
            "parameters": {
                "type": "object",
                "properties": {"smiles": {"type": "string", "description": "SMILES string."}},
                "required": ["smiles"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_stock",
            "description": "Batch lookup whether a list of SMILES strings exist in the purchasable building-block stock (and check if excluded).",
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
            "description": "Search literature reaction templates applicable to a product SMILES and return candidate retrosynthetic cuts with patent frequency and atom economy.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_smiles": {"type": "string", "description": "Target/intermediate product SMILES to disconnect."},
                    "max_results": {"type": "integer", "description": "Max candidate cuts to return (1-8)."},
                },
                "required": ["product_smiles"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_disconnection",
            "description": "Validate whether a proposed retrosynthetic disconnection (product << reactants) is chemically supported by known patent reaction templates, and report atom economy & stock status.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product": {"type": "string", "description": "Product SMILES."},
                    "reactants": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of reactant SMILES.",
                    },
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
                        "description": "List of synthesis steps connecting target_smiles to purchasable stock leaves.",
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
    if m is None:
        return None
    return Chem.MolToSmiles(m, canonical=True)


def _atom_economy(prod_smi: str, react_smis: list[str]) -> float:
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    mp = Chem.MolFromSmiles(prod_smi)
    if mp is None:
        return 0.0
    mw_p = Descriptors.MolWt(mp)
    mw_r = 0.0
    for rs in react_smis:
        mr = Chem.MolFromSmiles(rs)
        if mr is None:
            return 0.0
        mw_r += Descriptors.MolWt(mr)
    return round(100.0 * mw_p / max(1e-6, mw_r), 2)


@app.function(image=retro_image, cpu=4.0, memory=8192, timeout=900, volumes={"/vol": vol})
def prepare_retrogen_data() -> dict:
    import requests
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    t0 = time.time()
    out_dir = Path("/vol/retrogen_v1")
    out_dir.mkdir(parents=True, exist_ok=True)

    base_cur = "https://huggingface.co/datasets/LiteFold/RetroEnv-Curated/resolve/main"
    base_orig = "https://huggingface.co/datasets/LiteFold/RetroEnv/resolve/main"

    # 1. Build STRICT forbidden test/heldout set (ZERO CONTAMINATION!)
    forbidden_ids = set()
    forbidden_smiles = set()
    for base_u in [base_cur, base_orig]:
        for sub in ["tasks-private/test.jsonl", "tasks-private/heldout.jsonl", "tasks-public/test.jsonl", "tasks-public/heldout.jsonl"]:
            try:
                r = requests.get(f"{base_u}/{sub}", timeout=60)
                if r.status_code != 200:
                    continue
                for line in r.text.splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("task_id"):
                        forbidden_ids.add(row["task_id"])
                    if row.get("parent_id"):
                        forbidden_ids.add(row["parent_id"])
                    cs = _canon(row.get("target_smiles", ""))
                    if cs:
                        forbidden_smiles.add(cs)
            except Exception as e:
                print(f"[WARN] fetch {base_u}/{sub}: {e}", flush=True)
    print(f"[GUARD] Forbidden test/heldout guard: {len(forbidden_ids)} IDs, {len(forbidden_smiles)} canonical SMILES", flush=True)

    # 2. Download stock & visible templates
    print("[STOCK] Downloading paroutes-archive-leaves.smi...", flush=True)
    r_st = requests.get(f"{base_cur}/stocks/paroutes-archive-leaves.smi", timeout=90)
    r_st.raise_for_status()
    stock_set = set()
    for line in r_st.text.splitlines():
        s = line.strip().split()[0] if line.strip() else ""
        cs = _canon(s)
        if cs:
            stock_set.add(cs)
    (out_dir / "stock_canonical.txt").write_text("\n".join(sorted(stock_set)) + "\n")
    print(f"[STOCK] Loaded {len(stock_set)} canonical purchasable stock molecules.", flush=True)

    print("[TPL] Downloading templates-visible.json...", flush=True)
    r_tpl = requests.get(f"{base_cur}/library/templates-visible.json", timeout=90)
    r_tpl.raise_for_status()
    tpl_dict = r_tpl.json()
    # Keep top 1,500 most frequent valid retro templates (fast & high coverage!)
    sorted_tpls = sorted(tpl_dict.items(), key=lambda kv: kv[1], reverse=True)
    valid_tpls = []
    for sm, freq in sorted_tpls:
        if len(valid_tpls) >= 1500:
            break
        try:
            rxn = AllChem.ReactionFromSmarts(sm)
            if rxn is not None and rxn.GetNumReactantTemplates() == 1 and rxn.GetNumProductTemplates() >= 1:
                valid_tpls.append({"smarts": sm, "freq": int(freq)})
        except Exception:
            continue
    (out_dir / "top_templates.json").write_text(json.dumps(valid_tpls))
    print(f"[TPL] Saved {len(valid_tpls)} valid top visible retro templates.", flush=True)

    # 3. Download tasks-private/train.jsonl and filter out ALL forbidden test/heldout overlaps
    print("[TRAIN] Downloading LiteFold/RetroEnv-Curated tasks-private/train.jsonl...", flush=True)
    r_tr = requests.get(f"{base_cur}/tasks-private/train.jsonl", timeout=180)
    r_tr.raise_for_status()
    train_rows = []
    skipped_contam = 0
    for line in r_tr.text.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tid = row.get("task_id", "")
        pid = row.get("parent_id", "")
        tsmi = _canon(row.get("target_smiles", ""))
        if not tsmi or tid in forbidden_ids or pid in forbidden_ids or tsmi in forbidden_smiles:
            skipped_contam += 1
            continue
        row["target_canon"] = tsmi
        train_rows.append(row)
    print(f"[TRAIN] Loaded {len(train_rows)} clean train tasks (skipped {skipped_contam} guard/invalid).", flush=True)

    # Compile top 500 templates to test which tasks have template-validated steps (so search_disconnections & validate_disconnection work cleanly!)
    compiled_fast = []
    for t in valid_tpls[:500]:
        compiled_fast.append((t["smarts"], t["freq"], AllChem.ReactionFromSmarts(t["smarts"])))

    def _template_validates(prod_c: str, reacts_c: list[str]) -> bool:
        mp = Chem.MolFromSmiles(prod_c)
        if mp is None:
            return False
        target_set = sorted(reacts_c)
        for _, _, rxn in compiled_fast:
            try:
                ps = rxn.RunReactants((mp,))
            except Exception:
                continue
            for tup in ps:
                try:
                    out_cs = []
                    ok = True
                    for m in tup:
                        Chem.SanitizeMol(m)
                        c = Chem.MolToSmiles(m, canonical=True)
                        if "." in c:
                            ok = False
                            break
                        out_cs.append(c)
                    if ok and sorted(out_cs) == target_set:
                        return True
                except Exception:
                    continue
        return False

    # Build 5 rich task pools!
    rng = random.Random(42)
    rng.shuffle(train_rows)

    pools = {
        "retro_curriculum_1step": [],
        "retro_curriculum_2step": [],
        "retro_route_repair": [],
        "retro_green_constrained": [],
        "retro_reagent_partner": [],
    }
    seen_targets = {k: set() for k in pools}
    # Stock decoy pool for route repair corruption
    stock_sample = sorted(stock_set)[:3000]

    for row in train_rows:
        if all(len(v) >= 240 for v in pools.values()):
            break
        routes = row.get("reference_routes") or []
        if not routes:
            continue
        steps = routes[0].get("steps") or []
        if not steps:
            continue

        # Normalize steps
        norm_steps = []
        valid_s = True
        for st in steps:
            pc = _canon(st.get("product", ""))
            rcs = [_canon(x) for x in (st.get("reactants") or [])]
            if not pc or any(x is None for x in rcs):
                valid_s = False
                break
            norm_steps.append({
                "product": pc,
                "reactants": rcs,
                "reaction_class": st.get("reaction_class", "unknown"),
            })
        if not valid_s:
            continue

        t_canon = row["target_canon"]

        # Pool 1: 1-step stock-grounded retrosynthesis (extract any step whose reactants are ALL in stock!)
        if len(pools["retro_curriculum_1step"]) < 240:
            for st in norm_steps:
                if st["product"] not in stock_set and st["product"] not in forbidden_smiles and st["product"] not in seen_targets["retro_curriculum_1step"]:
                    if len(st["reactants"]) >= 2 and all(r in stock_set for r in st["reactants"]):
                        if _template_validates(st["product"], st["reactants"]):
                            seen_targets["retro_curriculum_1step"].add(st["product"])
                            pools["retro_curriculum_1step"].append({
                                "task_id": f"retro1_{len(pools['retro_curriculum_1step']):04d}",
                                "source_task_id": row["task_id"],
                                "target_smiles": st["product"],
                                "reference_steps": [st],
                                "n_steps": 1,
                                "atom_economy": _atom_economy(st["product"], st["reactants"]),
                            })
                            break

        # Pool 2: 2-step stock-grounded retrosynthesis
        if len(pools["retro_curriculum_2step"]) < 240 and len(norm_steps) == 2 and t_canon not in seen_targets["retro_curriculum_2step"]:
            prods_set = {s["product"] for s in norm_steps}
            leaves = [r for s in norm_steps for r in s["reactants"] if r not in prods_set]
            if t_canon in prods_set and leaves and all(l in stock_set for l in leaves):
                if all(_template_validates(s["product"], s["reactants"]) for s in norm_steps):
                    seen_targets["retro_curriculum_2step"].add(t_canon)
                    pools["retro_curriculum_2step"].append({
                        "task_id": f"retro2_{len(pools['retro_curriculum_2step']):04d}",
                        "source_task_id": row["task_id"],
                        "target_smiles": t_canon,
                        "reference_steps": norm_steps,
                        "n_steps": 2,
                    })

        # Pool 3: Route Repair (Generalization #1!) — take a valid 2- or 3-step route, corrupt 1 step's reactant!
        if len(pools["retro_route_repair"]) < 240 and len(norm_steps) in (2, 3) and t_canon not in seen_targets["retro_route_repair"]:
            prods_set = {s["product"] for s in norm_steps}
            leaves = [r for s in norm_steps for r in s["reactants"] if r not in prods_set]
            if t_canon in prods_set and leaves and all(l in stock_set for l in leaves):
                if all(_template_validates(s["product"], s["reactants"]) for s in norm_steps):
                    # Corrupt one step that has >=2 reactants (replace a leaf reactant with a chemically plausible wrong decoy!)
                    cand_idxs = [idx for idx, s in enumerate(norm_steps) if len(s["reactants"]) >= 2]
                    if cand_idxs:
                        cidx = rng.choice(cand_idxs)
                        broken_steps = json.loads(json.dumps(norm_steps))
                        orig_r = broken_steps[cidx]["reactants"][0]
                        # Corrupt via small functional-group swap (e.g. Cl->Br or add methyl or pick wrong stock)
                        corrupted = orig_r + "C" if _canon(orig_r + "C") else rng.choice(stock_sample)
                        corrupted = _canon(corrupted) or rng.choice(stock_sample)
                        if corrupted == orig_r:
                            corrupted = rng.choice(stock_sample)
                        broken_steps[cidx]["reactants"][0] = corrupted
                        seen_targets["retro_route_repair"].add(t_canon)
                        pools["retro_route_repair"].append({
                            "task_id": f"repair_{len(pools['retro_route_repair']):04d}",
                            "source_task_id": row["task_id"],
                            "target_smiles": t_canon,
                            "broken_steps": broken_steps,
                            "corrupted_step_idx": cidx,
                            "reference_steps": norm_steps,
                            "n_steps": len(norm_steps),
                        })

        # Pool 4: Green & Constrained Retrosynthesis (Generalization #2!) — target with >=2 valid template cuts -> exclude one or enforce Atom Economy!
        if len(pools["retro_green_constrained"]) < 240 and t_canon not in seen_targets["retro_green_constrained"]:
            # Find targets where the final step has >=2 distinct template-valid stock-grounded cuts!
            mp = Chem.MolFromSmiles(t_canon)
            if mp is not None:
                found_cuts = []
                seen_rsets = set()
                for sm, freq, rxn in compiled_fast[:250]:
                    try:
                        ps = rxn.RunReactants((mp,))
                    except Exception:
                        continue
                    for tup in ps:
                        try:
                            out_cs = []
                            ok = True
                            for m in tup:
                                Chem.SanitizeMol(m)
                                c = Chem.MolToSmiles(m, canonical=True)
                                if "." in c or c == t_canon:
                                    ok = False
                                    break
                                out_cs.append(c)
                            key = tuple(sorted(out_cs))
                            if ok and len(out_cs) >= 1 and key not in seen_rsets and all(x in stock_set for x in out_cs):
                                seen_rsets.add(key)
                                found_cuts.append({"reactants": list(key), "ae": _atom_economy(t_canon, list(key)), "freq": freq})
                        except Exception:
                            continue
                    if len(found_cuts) >= 3:
                        break
                if len(found_cuts) >= 2:
                    # Sort cuts by atom economy descending; exclude a reactant from the highest-freq cut OR enforce min AE!
                    found_cuts.sort(key=lambda x: x["ae"], reverse=True)
                    best_cut = found_cuts[0]
                    alt_cut = found_cuts[-1]
                    # Check if we have a clean excluded_stock constraint (exclude a reactant unique to alt_cut so best_cut still works!)
                    diff_r = [r for r in alt_cut["reactants"] if r not in best_cut["reactants"]]
                    if diff_r and best_cut["ae"] - alt_cut["ae"] >= 3.0:
                        seen_targets["retro_green_constrained"].add(t_canon)
                        ae_thresh = round(0.5 * (best_cut["ae"] + alt_cut["ae"]), 1)
                        pools["retro_green_constrained"].append({
                            "task_id": f"green_{len(pools['retro_green_constrained']):04d}",
                            "source_task_id": row["task_id"],
                            "target_smiles": t_canon,
                            "excluded_stock": [diff_r[0]],
                            "min_atom_economy": ae_thresh,
                            "valid_example_cut": best_cut["reactants"],
                            "valid_example_ae": best_cut["ae"],
                            "n_alt_cuts": len(found_cuts),
                        })

        # Pool 5: Reagent / Missing Coupling Partner Completion (Generalization #3!)
        if len(pools["retro_reagent_partner"]) < 240:
            for st in norm_steps:
                if (
                    len(st["reactants"]) == 2
                    and st["product"] not in stock_set
                    and st["product"] not in forbidden_smiles
                    and st["product"] not in seen_targets["retro_reagent_partner"]
                    and all(r in stock_set for r in st["reactants"])
                    and _template_validates(st["product"], st["reactants"])
                ):
                    seen_targets["retro_reagent_partner"].add(st["product"])
                    # Give the larger reactant, ask agent to identify the exact missing stock coupling partner!
                    r_sorted = sorted(st["reactants"], key=len, reverse=True)
                    pools["retro_reagent_partner"].append({
                        "task_id": f"partner_{len(pools['retro_reagent_partner']):04d}",
                        "source_task_id": row["task_id"],
                        "target_smiles": st["product"],
                        "given_reactant": r_sorted[0],
                        "missing_partner": r_sorted[1],
                        "reaction_class": st["reaction_class"],
                        "reference_steps": [st],
                    })
                    break

    # Final contamination assertion!
    for k, items in pools.items():
        for it in items:
            assert it["target_smiles"] not in forbidden_smiles, f"CONTAMINATION in {k}!"
            assert it.get("source_task_id") not in forbidden_ids, f"ID CONTAMINATION in {k}!"

    (out_dir / "task_pools.json").write_text(json.dumps(pools))
    (out_dir / "forbidden_guard.json").write_text(json.dumps({"n_ids": len(forbidden_ids), "n_smiles": len(forbidden_smiles)}))

    # 4. Also stream & audit 1,500 verified chemist episodes from AdithyaSK/RetroEnv-SFT -> Halo SFT JSONL!
    print("[SFT] Streaming & auditing 1,500 clean episodes from AdithyaSK/RetroEnv-SFT chemist/train.jsonl...", flush=True)
    sft_url = "https://huggingface.co/datasets/AdithyaSK/RetroEnv-SFT/resolve/main/chemist/train.jsonl"
    sft_out = out_dir / "retroenv_chemist_audited_1500.jsonl"
    kept_sft = 0
    skipped_sft_contam = 0
    depth_buckets = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    target_per_depth = {1: 200, 2: 350, 3: 400, 4: 350, 5: 200}

    with requests.get(sft_url, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        with open(sft_out, "w") as fw:
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                row = json.loads(raw_line)
                tid = row.get("task_id", "")
                tsmi = _canon(row.get("target_smiles", ""))
                if tid in forbidden_ids or (tsmi and tsmi in forbidden_smiles):
                    skipped_sft_contam += 1
                    continue
                if row.get("reward", 0.0) < 0.99:
                    continue
                d_step = min(5, max(1, int(row.get("max_steps", 2))))
                if depth_buckets[d_step] >= target_per_depth[d_step]:
                    continue
                # Convert tool_calls arguments strings -> parsed dicts for Halo 1.3.0!
                halo_msgs = []
                for m in row.get("messages", []):
                    nm = dict(m)
                    if nm.get("tool_calls"):
                        new_tcs = []
                        for tc in nm["tool_calls"]:
                            fo = tc.get("function") or {}
                            ra = fo.get("arguments", "{}")
                            try:
                                ad = json.loads(ra) if isinstance(ra, str) else (ra or {})
                            except Exception:
                                ad = {"_raw": str(ra)}
                            new_tcs.append({
                                "id": tc.get("id", "call_0"),
                                "type": "function",
                                "function": {"name": fo.get("name", ""), "arguments": ad},
                            })
                        nm["tool_calls"] = new_tcs
                    halo_msgs.append(nm)
                tools_obj = row.get("tools")
                if isinstance(tools_obj, str):
                    try:
                        tools_obj = json.loads(tools_obj)
                    except Exception:
                        pass
                fw.write(json.dumps({
                    "task_id": tid,
                    "env_suite": "retroenv_chemist_sft",
                    "max_steps": d_step,
                    "source": row.get("source", "reference-expert"),
                    "reward": row.get("reward", 1.0),
                    "turns": row.get("turns", 0),
                    "tool_calls": row.get("tool_calls", 0),
                    "prompt": halo_msgs,
                    "tools": tools_obj,
                }) + "\n")
                depth_buckets[d_step] += 1
                kept_sft += 1
                if kept_sft >= 1500:
                    break

    vol.commit()
    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "stock_size": len(stock_set),
        "n_templates": len(valid_tpls),
        "forbidden_guard": {"ids": len(forbidden_ids), "smiles": len(forbidden_smiles)},
        "pool_sizes": {k: len(v) for k, v in pools.items()},
        "audited_chemist_sft": {"kept": kept_sft, "skipped_contam": skipped_sft_contam, "depth_buckets": depth_buckets},
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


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


@app.cls(
    image=retro_image,
    cpu=2.0,
    memory=4096,
    volumes={"/vol": vol},
    timeout=900,
    scaledown_window=30,
)
class RetroGenWorker:
    @modal.enter()
    def load_lib(self):
        from rdkit import RDLogger
        from rdkit.Chem import AllChem

        RDLogger.DisableLog("rdApp.*")
        d = Path("/vol/retrogen_v1")
        self.stock = set(x.strip() for x in (d / "stock_canonical.txt").read_text().splitlines() if x.strip())
        raw_tpls = json.loads((d / "top_templates.json").read_text())
        self.templates = [(t["smarts"], t["freq"], AllChem.ReactionFromSmarts(t["smarts"])) for t in raw_tpls[:600]]
        self.pools = json.loads((d / "task_pools.json").read_text())
        self._cut_cache = {}
        self.lock = threading.Lock()
        print(f"[RetroGenWorker] Loaded {len(self.stock)} stock mols, {len(self.templates)} compiled templates, 5 task pools.", flush=True)

    def _inspect_mol(self, smi: str, excluded: set[str]) -> dict:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, rdMolDescriptors
        cs = _canon(smi)
        if cs is None:
            return {"valid": False, "error": f"Invalid SMILES: {smi}"}
        m = Chem.MolFromSmiles(cs)
        return {
            "valid": True,
            "canonical_smiles": cs,
            "formula": rdMolDescriptors.CalcMolFormula(m),
            "mw": round(float(Descriptors.MolWt(m)), 2),
            "heavy_atoms": int(m.GetNumHeavyAtoms()),
            "rings": int(Descriptors.RingCount(m)),
            "in_stock": (cs in self.stock) and (cs not in excluded),
            "is_excluded": cs in excluded,
        }

    def _search_cuts(self, prod_smi: str, excluded: set[str], max_results: int = 6, hide_stock: bool = False) -> dict:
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
                                cuts.append({
                                    "reactants": list(key),
                                    "patent_freq": freq,
                                    "atom_economy_pct": _atom_economy(cs, list(key)),
                                })
                        except Exception:
                            continue
                    if len(cuts) >= 16:
                        break
                if len(self._cut_cache) < 5000:
                    self._cut_cache[cs] = cuts
                cached = cuts

        out_cuts = []
        for c in cached[: max(1, min(12, int(max_results)))]:
            item = dict(c)
            if not hide_stock:
                item["all_in_stock"] = all((r in self.stock and r not in excluded) for r in c["reactants"])
                item["any_excluded"] = any(r in excluded for r in c["reactants"])
            out_cuts.append(item)
        return {"product": cs, "n_candidates": len(out_cuts), "candidates": out_cuts}

    def _validate_step(self, prod_smi: str, react_smis: list[str], excluded: set[str], ref_steps: list[dict] | None = None) -> dict:
        pc = _canon(prod_smi)
        if pc is None:
            return {"valid": False, "error": f"Invalid product SMILES: {prod_smi}"}
        rcs = []
        for rs in react_smis:
            rc = _canon(rs)
            if rc is None:
                return {"valid": False, "error": f"Invalid reactant SMILES: {rs}"}
            rcs.append(rc)
        if not rcs:
            return {"valid": False, "error": "Empty reactants"}
        if pc in rcs:
            return {"valid": False, "error": "Self-loop: product cannot be one of its own reactants"}

        key = sorted(rcs)
        # Check reference steps first (guaranteed chemically valid patent reaction)
        ref_match = False
        if ref_steps:
            for st in ref_steps:
                if st["product"] == pc and sorted(st["reactants"]) == key:
                    ref_match = True
                    break

        # Check compiled patent templates
        tpl_match = ref_match
        if not tpl_match:
            res_c = self._search_cuts(pc, excluded, max_results=16, hide_stock=True)
            for c in self._cut_cache.get(pc, []):
                if sorted(c["reactants"]) == key:
                    tpl_match = True
                    break

        ae = _atom_economy(pc, rcs)
        stock_status = {r: (r in self.stock and r not in excluded) for r in rcs}
        excl_hit = [r for r in rcs if r in excluded]
        return {
            "valid": tpl_match,
            "product": pc,
            "reactants": rcs,
            "atom_economy_pct": ae,
            "stock_status": stock_status,
            "all_in_stock": all(stock_status.values()),
            "excluded_reactants_used": excl_hit,
        }

    def _verify_route(self, steps: list[dict], task: dict, env_name: str) -> dict:
        target = task["target_smiles"]
        excluded = set(task.get("excluded_stock") or [])
        ref_steps = task.get("reference_steps") or []

        if not steps or not isinstance(steps, list):
            return {"pass": False, "reason": "empty_steps", "n_valid_steps": 0}

        # Canonicalize & validate every step
        norm = []
        prod_to_step = {}
        n_valid = 0
        for st in steps:
            if not isinstance(st, dict):
                return {"pass": False, "reason": "malformed_step", "n_valid_steps": n_valid}
            v = self._validate_step(st.get("product", ""), st.get("reactants") or [], excluded, ref_steps)
            if not v["valid"]:
                return {"pass": False, "reason": f"invalid_cut({st.get('product','')[:30]})", "n_valid_steps": n_valid}
            if v["excluded_reactants_used"]:
                return {"pass": False, "reason": "used_excluded_stock", "n_valid_steps": n_valid}
            n_valid += 1
            norm.append(v)
            prod_to_step[v["product"]] = v

        if target not in prod_to_step:
            return {"pass": False, "reason": "target_not_produced", "n_valid_steps": n_valid}

        # Traverse tree from target (detect cycles & verify all leaves in stock!)
        visited = set()
        leaves = []
        aes = []

        def dfs(mol_smi: str) -> str | None:
            if mol_smi in visited:
                return "cycle_detected"
            if mol_smi in prod_to_step:
                visited.add(mol_smi)
                st = prod_to_step[mol_smi]
                aes.append(st["atom_economy_pct"])
                for r in st["reactants"]:
                    err = dfs(r)
                    if err:
                        return err
                visited.remove(mol_smi)
                return None
            else:
                leaves.append(mol_smi)
                if mol_smi in excluded:
                    return f"excluded_leaf({mol_smi})"
                if mol_smi not in self.stock:
                    return f"non_stock_leaf({mol_smi})"
                return None

        err = dfs(target)
        if err:
            return {"pass": False, "reason": err, "n_valid_steps": n_valid}

        # Env-specific checks
        if env_name == "retro_green_constrained":
            min_ae = float(task.get("min_atom_economy", 0.0))
            mean_ae = sum(aes) / max(1, len(aes))
            if mean_ae < min_ae:
                return {"pass": False, "reason": f"atom_economy_too_low({mean_ae:.1f}<{min_ae:.1f})", "n_valid_steps": n_valid}

        if env_name == "retro_reagent_partner":
            given = task["given_reactant"]
            if given not in prod_to_step[target]["reactants"]:
                return {"pass": False, "reason": "missing_required_given_reactant", "n_valid_steps": n_valid}

        return {"pass": True, "reason": "all_checks_passed", "n_valid_steps": n_valid, "n_leaves": len(leaves), "mean_ae": round(sum(aes) / max(1, len(aes)), 2)}

    def _build_prompt(self, env_name: str, task: dict, difficulty: int) -> str:
        t = task["target_smiles"]
        if env_name == "retro_curriculum_1step":
            return (
                f"Task: 1-Step Stock-Grounded Retrosynthesis (Difficulty {difficulty}/3)\n"
                f"Target SMILES: `{t}`\n\n"
                f"Find a valid 1-step retrosynthetic disconnection of the target into purchasable stock building blocks. "
                f"Validate your disconnection with `validate_disconnection`, confirm every reactant is in stock with `check_stock`, "
                f"and call `emit_route` with the 1-step route."
            )
        elif env_name == "retro_curriculum_2step":
            return (
                f"Task: 2-Step Stock-Grounded Retrosynthesis (Difficulty {difficulty}/3)\n"
                f"Target SMILES: `{t}`\n\n"
                f"Plan a complete 2-step synthesis route from purchasable stock leaves to `{t}` (max 3 steps). "
                f"Use `search_disconnections`, `validate_disconnection`, and `check_stock` to verify each disconnection and confirm all leaf starting materials are in stock. "
                f"Submit the complete route via `emit_route`."
            )
        elif env_name == "retro_route_repair":
            broken_json = json.dumps(task["broken_steps"], indent=2)
            return (
                f"Task: Broken Synthesis Route Diagnosis & Repair (Difficulty {difficulty}/3)\n"
                f"Target SMILES: `{t}`\n\n"
                f"A junior chemist proposed the following {task['n_steps']}-step synthesis route, but ONE step is broken "
                f"(an invalid disconnection or non-stock/wrong reactant):\n```json\n{broken_json}\n```\n\n"
                f"Use `validate_disconnection`, `check_stock`, and `search_disconnections` to diagnose which step fails, "
                f"repair it into a 100% valid stock-grounded synthesis route for `{t}`, and submit the repaired full route with `emit_route`."
            )
        elif env_name == "retro_green_constrained":
            excl = task["excluded_stock"]
            min_ae = task["min_atom_economy"]
            return (
                f"Task: Green & Constrained Process Chemistry Retrosynthesis (Difficulty {difficulty}/3)\n"
                f"Target SMILES: `{t}`\n\n"
                f"Design a stock-grounded retrosynthesis route for `{t}` that obeys BOTH process chemistry constraints:\n"
                f"1. **Supply-Chain Exclusion**: Do NOT use excluded building block(s): `{excl}`.\n"
                f"2. **Green Atom Economy**: Mean step Atom Economy (`100 * MW_product / sum(MW_reactants)`) MUST be `>= {min_ae:.1f}%`.\n\n"
                f"Inspect candidate disconnections with `search_disconnections`, verify constraints with `validate_disconnection` and `check_stock`, "
                f"and submit the compliant route using `emit_route`."
            )
        elif env_name == "retro_reagent_partner":
            return (
                f"Task: Synthesis Coupling-Partner Completion (Difficulty {difficulty}/3)\n"
                f"Target Product SMILES: `{t}`\n"
                f"Available Starting Material (must be used): `{task['given_reactant']}`\n"
                f"Intended Reaction Class: `{task['reaction_class']}`\n\n"
                f"Identify the exact missing purchasable coupling partner in stock that reacts with `{task['given_reactant']}` "
                f"to produce `{t}`. Verify the disconnection with `validate_disconnection` and `check_stock`, "
                f"then submit the validated 1-step route via `emit_route`."
            )
        raise ValueError(env_name)

    @modal.method()
    def export_task_pool(self, env_names: list[str], tasks_per_env: int = 200) -> list[dict]:
        out = []
        for e in env_names:
            for idx, task in enumerate(self.pools[e][:tasks_per_env]):
                out.append({
                    "task_id": task["task_id"],
                    "env_suite": "retrogen",
                    "family": e,
                    "task_idx": idx,
                    "target_smiles": task["target_smiles"],
                    "prompt": self._build_prompt(e, task, difficulty=2),
                    "metadata": {k: v for k, v in task.items() if k != "reference_steps"},
                })
        return out

    @modal.method()
    def download_audited_sft(self) -> str:
        return Path("/vol/retrogen_v1/retroenv_chemist_audited_1500.jsonl").read_text()

    @modal.method()
    def run_task_rollouts(
        self,
        env_name: str,
        difficulty: int,
        task_idx: int,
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

        t0 = time.time()
        pool = self.pools[env_name]
        task = pool[task_idx % len(pool)]
        excluded = set(task.get("excluded_stock") or [])
        ref_steps = task.get("reference_steps") or []
        prompt_txt = self._build_prompt(env_name, task, difficulty)
        task_id = f"{task['task_id']}_d{difficulty}"
        # Difficulty controls tool hint richness calibrated to Gemma 4 ~4/8 band
        if env_name == "retro_green_constrained":
            search_cap = {1: 10, 2: 8, 3: 6}[difficulty]
            hide_stock = (difficulty >= 2)
        elif env_name == "retro_reagent_partner" and difficulty >= 3:
            search_cap = 0  # Force chemical reasoning + validate_disconnection without template lookup!
            hide_stock = True
        else:
            search_cap = {1: 6, 2: 4, 3: 3}[difficulty]
            hide_stock = (difficulty >= 2)

        def one_rollout(r_idx: int) -> dict:
            r_start = time.time()
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt_txt},
            ]
            halo_messages = list(messages)
            emitted_steps = []
            finish_reason = "max_turns"
            turns = 0
            tc_cnt = 0
            prompt_tokens = completion_tokens = reasoning_tokens = 0
            api_cost = 0.0
            err_msg = None

            try:
                for turn in range(1, max_turns + 1):
                    turns = turn
                    if turn == max_turns:
                        nudge = {"role": "user", "content": "FINAL TURN: Call `emit_route` right now with your validated synthesis steps."}
                        messages.append(nudge)
                        halo_messages.append(nudge)
                    body = _chat_completion(base_url, api_key, model, messages, TOOLS, temperature, 2400, reasoning_effort)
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
                            finish_reason = "no_emit"
                            break
                        nudge = {"role": "user", "content": "Use your retrosynthesis tools or call `emit_route` to finish."}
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
                        tc_cnt += 1
                        if fn == "inspect_molecule":
                            out_obj = self._inspect_mol(str(args.get("smiles", "")), excluded)
                        elif fn == "check_stock":
                            sl = args.get("smiles_list") or []
                            out_obj = {}
                            for s in sl[:20]:
                                c = _canon(str(s))
                                out_obj[str(s)] = {
                                    "valid": c is not None,
                                    "canonical": c,
                                    "in_stock": bool(c and c in self.stock and c not in excluded),
                                    "is_excluded": bool(c and c in excluded),
                                }
                        elif fn == "search_disconnections":
                            if search_cap == 0:
                                out_obj = {"note": "Template search disabled at this difficulty tier. Propose the missing coupling partner SMILES from chemical reasoning and test with validate_disconnection and check_stock."}
                            else:
                                mr = min(search_cap, int(args.get("max_results", search_cap) or search_cap))
                                out_obj = self._search_cuts(str(args.get("product_smiles", "")), excluded, max_results=mr, hide_stock=hide_stock)
                        elif fn == "validate_disconnection":
                            out_obj = self._validate_step(str(args.get("product", "")), args.get("reactants") or [], excluded, ref_steps)
                        elif fn == "emit_route":
                            emitted_steps = args.get("steps") or []
                            finish_reason = "emit_route"
                            tmsg = {"role": "tool", "tool_call_id": tc_id, "content": json.dumps({"status": "route_recorded", "n_steps": len(emitted_steps)})}
                            messages.append(tmsg)
                            halo_messages.append(tmsg)
                            submitted = True
                            break
                        else:
                            out_obj = {"error": f"Unknown tool: {fn}"}
                        tmsg = {"role": "tool", "tool_call_id": tc_id, "content": json.dumps(out_obj)}
                        messages.append(tmsg)
                        halo_messages.append(tmsg)
                    if submitted:
                        break
            except Exception as e:
                err_msg = f"{type(e).__name__}: {e}"
                finish_reason = "error"

            ver = self._verify_route(emitted_steps, task, env_name) if finish_reason == "emit_route" else {"pass": False, "reason": finish_reason, "n_valid_steps": 0}
            grade = 1 if ver["pass"] else 0
            if grade == 1:
                eff = max(0.0, 1.0 - (turns - 1) / max(1, max_turns))
                reward = round(0.70 + 0.30 * eff, 4)
            else:
                reward = round((0.10 if ver.get("n_valid_steps", 0) > 0 else 0.0) + (0.10 if finish_reason == "emit_route" else 0.0), 4)

            return {
                "task_id": task_id,
                "env_suite": "retrogen",
                "rollout_idx": r_idx,
                "family": env_name,
                "difficulty": difficulty,
                "task_idx": task_idx,
                "target_smiles": task["target_smiles"],
                "provider": provider,
                "model": model,
                "grade": grade,
                "reward": reward,
                "verify_reason": ver["reason"],
                "emitted_steps": emitted_steps,
                "finish_reason": finish_reason,
                "turns": turns,
                "tool_calls": tc_cnt,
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

        c_sec = round(time.time() - t0, 2)
        n_pass = sum(r["grade"] for r in rollouts)
        pr = n_pass / max(1, len(rollouts))
        return {
            "task_id": task_id,
            "env_suite": "retrogen",
            "family": env_name,
            "difficulty": difficulty,
            "task_idx": task_idx,
            "target_smiles": task["target_smiles"],
            "n_rollouts": len(rollouts),
            "n_pass": n_pass,
            "pass_rate": round(pr, 4),
            "in_grpo_band": (2 <= n_pass <= 6) if n_rollouts == 8 else (0.15 <= pr <= 0.85),
            "container_sec": c_sec,
            "est_modal_usd": round(c_sec * CPU_COST_PER_SEC, 5),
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
    mode: str = "prepare",
    provider: str = "openrouter",
    model: str = "google/gemma-4-26b-a4b-it",
    envs: str = "retro_curriculum_1step,retro_curriculum_2step,retro_route_repair,retro_green_constrained,retro_reagent_partner",
    difficulties: str = "2,3",
    tasks_per_cell: int = 1,
    task_offset: int = 0,
    n_rollouts: int = 8,
    temperature: float = 0.7,
    max_turns: int = 10,
    reasoning_effort: str = "low",
    concurrency: int = 6,
    tag: str = "retro_calib_v1",
):
    out_dir = Path(f"{BASE}/retrogen/runs")
    out_dir.mkdir(parents=True, exist_ok=True)

    if mode == "prepare":
        res = prepare_retrogen_data.remote()
        (out_dir.parent / "retrogen_prepare_summary.json").write_text(json.dumps(res, indent=2))
        print("Saved retrogen_prepare_summary.json", flush=True)
        # Also pull the audited 1,500 chemist SFT dataset locally!
        w = RetroGenWorker()
        sft_txt = w.download_audited_sft.remote()
        sft_local = out_dir.parent / "retroenv_chemist_audited_1500.jsonl"
        sft_local.write_text(sft_txt)
        print(f"Downloaded audited RetroEnv chemist SFT ({len(sft_txt.splitlines())} rows) -> {sft_local}", flush=True)
        return

    worker = RetroGenWorker()
    env_list = [e.strip() for e in envs.split(",") if e.strip()]
    diff_list = [int(x.strip()) for x in difficulties.split(",") if x.strip()]

    if mode == "build_pool":
        tasks = worker.export_task_pool.remote(env_list, tasks_per_env=tasks_per_cell)
        p = out_dir / f"retrogen_task_pool_{tag}.jsonl"
        with open(p, "w") as fp:
            for t in tasks:
                fp.write(json.dumps(t) + "\n")
        print(f"Exported {len(tasks)} RetroGen-RL tasks -> {p}", flush=True)
        return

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

    specs = []
    for e in env_list:
        for d in diff_list:
            for k in range(tasks_per_cell):
                specs.append((e, d, task_offset + k))

    summary_path = out_dir / f"retrogen_{tag}_summary.jsonl"
    traces_path = out_dir / f"retrogen_{tag}_trajectories.jsonl"
    sft_path = out_dir / f"retrogen_{tag}_winning_sft.jsonl"

    print(
        f"Running RetroGen-RL [{tag}]: {len(specs)} tasks x {n_rollouts} = {len(specs)*n_rollouts} rollouts | {provider} {model}",
        flush=True,
    )
    tot_modal = tot_api = 0.0
    tot_pass = tot_roll = in_band = win_sft = 0

    for i in range(0, len(specs), concurrency):
        wave = specs[i : i + concurrency]
        handles = [
            (
                sp,
                worker.run_task_rollouts.spawn(
                    env_name=sp[0], difficulty=sp[1], task_idx=sp[2],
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
                    if r["grade"] == 1 and r["finish_reason"] == "emit_route":
                        fw.write(json.dumps({
                            "task_id": r["task_id"],
                            "env_suite": "retrogen",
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
                f"  [{res['task_id']:24s}] pass={res['n_pass']}/{res['n_rollouts']} ({100*res['pass_rate']:5.1f}%) "
                f"[{bt:10s}] t={res['container_sec']:5.1f}s modal=${res['est_modal_usd']:.4f} api=${res['total_api_cost']:.4f}",
                flush=True,
            )

    print(
        f"\n=== DONE RetroGen [{tag}]: tasks={len(specs)} | in_4of8_band={in_band}/{len(specs)} | "
        f"rollouts={tot_pass}/{tot_roll} ({100*tot_pass/max(1,tot_roll):.1f}%) | "
        f"winning_sft={win_sft} | Modal=${tot_modal:.4f} | API=${tot_api:.4f} ===",
        flush=True,
    )
