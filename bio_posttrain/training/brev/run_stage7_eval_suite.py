#!/usr/bin/env python3
"""Stage 7 Champion Reconstruction, Publishing & Full Official LiteFold/RetroEnv-Curated 150 Evaluator."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "bio_posttrain" / "eval"))

from bio_posttrain.training.brev.delta_checkpoint import unpack_checkpoint  # noqa: E402
from bio_posttrain.training.halo_bio_env import _canon  # noqa: E402
from bio_posttrain.training.hf_jobs.run_all_evals_local import _trim_msgs  # noqa: E402
from bio_posttrain.training.hf_jobs.run_stage6_diagnostic_sweep import (  # noqa: E402
    _CuratedCutService,
    _chat,
)

MINIMAL_README = """---
base_model: google/gemma-4-26B-A4B-it
---

# Bio Model Checkpoint

Gated research checkpoint.
"""


def reconstruct_checkpoints(data_dir: Path, targets: list[str]) -> dict[str, Path]:
    tok = os.environ["HF_TOKEN"]
    model_repo = "hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3"
    data_repo = "hackhalogemmabio/halo-ft-gemma-bio-datasets"

    base_dir = data_dir / "checkpoints" / "stage6-step40"
    if not (base_dir / "config.json").exists():
        print(f"Downloading {model_repo}@stage6-step40 -> {base_dir}...", flush=True)
        snapshot_download(repo_id=model_repo, revision="stage6-step40", local_dir=str(base_dir), token=tok, max_workers=12)

    # Full chain from stage6-step40 -> step15 -> step20 -> step25 -> step35 -> step40 -> step55
    chains = {
        "stage7-step40": ["stage7-step15", "stage7-step20", "stage7-step25", "stage7-step35", "stage7-step40"],
        "stage7-step55": ["stage7-step15", "stage7-step20", "stage7-step25", "stage7-step35", "stage7-step40", "stage7-step55"],
    }
    needed_deltas: list[str] = []
    for t in targets:
        for dn in chains[t]:
            if dn not in needed_deltas:
                needed_deltas.append(dn)

    for dn in needed_deltas:
        d_local = data_dir / "stage7_deltas" / dn
        if (d_local / "delta_manifest.json").exists():
            continue
        try:
            snapshot_download(
                repo_id=model_repo,
                repo_type="model",
                revision="stage7-deltas",
                allow_patterns=[f"stage7_deltas/{dn}/*"],
                local_dir=str(data_dir),
                token=tok,
                max_workers=12,
            )
        except Exception:
            pass
        if not (d_local / "delta_manifest.json").exists():
            snapshot_download(
                repo_id=data_repo,
                repo_type="dataset",
                allow_patterns=[f"stage7_deltas/{dn}/*"],
                local_dir=str(data_dir),
                token=tok,
                max_workers=12,
            )

    built: dict[str, Path] = {"stage6-step40": base_dir}
    cur = base_dir
    for dn in needed_deltas:
        out_p = data_dir / "checkpoints" / dn
        if not (out_p / "config.json").exists():
            print(f"Reconstructing bit-exact {dn} from {cur.name}...", flush=True)
            unpack_checkpoint(cur, data_dir / "stage7_deltas" / dn, out_p, workers=16)
        else:
            print(f"Already reconstructed: {out_p}", flush=True)
        built[dn] = out_p
        cur = out_p

    return {t: built[t] for t in targets}


def publish_full_checkpoint(ckpt_dir: Path, branch: str, repo_id: str = "hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3") -> None:
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_branch(repo_id=repo_id, branch=branch, repo_type="model", exist_ok=True)
    (ckpt_dir / "README.md").write_text(MINIMAL_README, encoding="utf-8")

    # Skip optimizer/scheduler/prefetch sidecars — publish clean inference checkpoint only
    skip_prefixes = ("optimizer", "scheduler", "rng_state", "scaler", "prefetch_")
    files = sorted(
        p for p in ckpt_dir.iterdir()
        if p.is_file() and not any(p.name.startswith(pref) for pref in skip_prefixes) and not p.name.endswith(".pt")
    )
    pairs = [(fp, CommitOperationAdd(path_in_repo=fp.name, path_or_fileobj=str(fp))) for fp in files]
    t0 = time.time()

    def _preup(pair: tuple[Path, CommitOperationAdd]) -> CommitOperationAdd:
        fp, op = pair
        sz_mb = fp.stat().st_size / 1e6
        ts = time.time()
        if sz_mb > 10.0:
            api.preupload_lfs_files(repo_id=repo_id, additions=[op], repo_type="model")
            print(f"  [LFS OK] {branch}/{fp.name} ({sz_mb:.0f} MB) in {time.time()-ts:.1f}s", flush=True)
        return op

    with ThreadPoolExecutor(max_workers=12) as ex:
        ops = list(ex.map(_preup, pairs))

    api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        revision=branch,
        operations=ops,
        commit_message=f"Publish bit-exact full bf16 checkpoint {branch}",
    )
    print(f"[PUBLISH OK] {repo_id}@{branch} ({len(ops)} files) in {time.time()-t0:.1f}s!", flush=True)


def run_official_retroenv_curated_full(
    base_url: str,
    model: str,
    out_dir: Path,
    efforts: list[str],
    max_tasks: int = 150,
    concurrency: int = 48,
) -> dict[str, Any]:
    stock_p = hf_hub_download("LiteFold/RetroEnv-Curated", "stocks/paroutes-archive-leaves.smi", repo_type="dataset")
    tpl_vis_p = hf_hub_download("LiteFold/RetroEnv-Curated", "library/templates-visible.json", repo_type="dataset")
    rxn_p = hf_hub_download("LiteFold/RetroEnv-Curated", "library/reactions.jsonl.gz", repo_type="dataset")
    pub_p = hf_hub_download("LiteFold/RetroEnv-Curated", "tasks-public/test.jsonl", repo_type="dataset")
    priv_p = hf_hub_download("LiteFold/RetroEnv-Curated", "tasks-private/test.jsonl", repo_type="dataset")

    stock = {line.strip().split()[0] for line in open(stock_p) if line.strip()}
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
    selected = [(pub_by_id[pr["task_id"]], pr, pr["difficulty"]["tier"]) for pr in priv_rows[:max_tasks]]

    cut_svc = _CuratedCutService(tpl_vis_p, n_workers=32)
    out_dir.mkdir(parents=True, exist_ok=True)

    curated_tools = [
        {
            "type": "function",
            "function": {
                "name": "stock_retrieve",
                "description": "Check whether each SMILES is in the PaRoutes stock library.",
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
                "name": "reaction_precedent_search",
                "description": "Search visible single-step retrosynthetic disconnections for a product SMILES.",
                "parameters": {
                    "type": "object",
                    "properties": {"smiles": {"type": "string"}, "top_k": {"type": "integer"}},
                    "required": ["smiles"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "validate_disconnection",
                "description": "Validate whether a proposed single-step disconnection (product -> reactants) is chemically valid under the reaction library.",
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
                "name": "emit_routes",
                "description": "Submit your final synthesis route tree(s) as JSON with top-level key 'routes'.",
                "parameters": {
                    "type": "object",
                    "properties": {"submission": {"type": "object"}},
                    "required": ["submission"],
                },
            },
        },
    ]
    curated_sys = (
        "You are an expert synthetic organic chemist solving a multi-step retrosynthesis task on LiteFold/RetroEnv-Curated.\n"
        "Use `stock_retrieve`, `reaction_precedent_search`, and `validate_disconnection` to find a valid synthesis tree where every leaf is an allowed stock molecule and depth <= max_depth.\n"
        "When ready, call `emit_routes` with `submission`: `{\"routes\": [{\"smiles\": \"<target>\", \"type\": \"mol\", \"children\": [{\"type\": \"reaction\", \"children\": [{\"smiles\": \"<r1>\", \"type\": \"mol\", \"children\": [...]}]}]}]}`."
    )

    effort_cfg = {
        "low": (6144, 8192),
        "medium": (8192, 10240),
        "high": (12288, 14336),
    }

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
                return False, "invalid_step"
            for ch in precs:
                ok_c, err_c = _verify_tree(ch, depth + 1)
                if not ok_c:
                    return False, err_c
            return True, "ok"

        excl_txt = f"\nExcluded stock SMILES (do NOT use as leaves): {sorted(excluded)}" if excluded else ""
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": curated_sys},
            {
                "role": "user",
                "content": (
                    f"Target SMILES: `{target}`\n"
                    f"Maximum synthesis depth: {max_depth} steps.{excl_txt}\n"
                    "Find a verified retrosynthetic route where every leaf is an allowed PaRoutes stock molecule, then call `emit_routes`."
                ),
            },
        ]
        passed, submitted, fail_reason, turns_used = False, False, "no_emit", 0
        for turn in range(1, 31):
            turns_used = turn
            if turn == 28:
                msgs.append({"role": "user", "content": "3 turns left — finalize and call `emit_routes` with your best verified route tree."})
            try:
                body = _chat(base_url, model, _trim_msgs(msgs, 90000), curated_tools, 0.2, max_tokens, effort, tb, 42)
            except Exception as exc:
                fail_reason = f"api_error:{type(exc).__name__}"
                break
            m = body["choices"][0]["message"]
            am: dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("reasoning_content"):
                am["reasoning_content"] = m["reasoning_content"]
            tcs = m.get("tool_calls") or []
            if tcs:
                am["tool_calls"] = tcs
            msgs.append(am)
            if not tcs:
                msgs.append({"role": "user", "content": "Please call one of the provided tools (`stock_retrieve`, `reaction_precedent_search`, `validate_disconnection`, or `emit_routes`)."})
                continue
            for tc in tcs:
                fn = (tc.get("function") or {}).get("name", "")
                ra = (tc.get("function") or {}).get("arguments", "{}")
                try:
                    args = json.loads(ra) if isinstance(ra, str) else (ra or {})
                except Exception:
                    args = {}
                if fn == "stock_retrieve":
                    sl = args.get("smiles_list") or []
                    res = {}
                    for s in sl[:30]:
                        cs = _canon(str(s))
                        res[str(s)] = bool(cs and cs in stock and cs not in excluded)
                    out = json.dumps(res)
                elif fn == "reaction_precedent_search":
                    ps = str(args.get("smiles", ""))
                    tk = min(20, int(args.get("top_k", 10) or 10))
                    pc = _canon(ps)
                    cuts = cut_svc.get_cuts(pc) if pc else []
                    formatted = []
                    if pc and pc in vis_rxns:
                        for rcs in vis_rxns[pc][:5]:
                            formatted.append({
                                "reactants": rcs,
                                "in_stock": [r in stock and r not in excluded for r in rcs],
                                "source": "visible_corpus",
                            })
                    for c in cuts[:tk]:
                        formatted.append({
                            "reactants": c["reactants"],
                            "in_stock": [r in stock and r not in excluded for r in c["reactants"]],
                            "template_id": c.get("template_id"),
                        })
                    out = json.dumps({"product": pc, "n_candidates": len(formatted), "candidates": formatted[:tk]})
                elif fn == "validate_disconnection":
                    ps = str(args.get("product", ""))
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

    out_all: dict[str, Any] = {}
    try:
        for effort in efforts:
            tb, max_tok = effort_cfg[effort]
            t0 = time.monotonic()
            print(f"=== Official LiteFold/RetroEnv-Curated ({len(selected)} tasks) | effort={effort} tb={tb} max_tok={max_tok} max_turns=30 ===", flush=True)
            rows = []
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futs = [pool.submit(_eval_one, pub, pr, tier, effort, tb, max_tok) for pub, pr, tier in selected]
                for i, f in enumerate(as_completed(futs), 1):
                    rows.append(f.result())
                    if i % 25 == 0 or i == len(selected):
                        ok = sum(x["passed"] for x in rows)
                        sub = sum(x["submitted"] for x in rows)
                        print(f"  [RetroEnv-Curated {effort}] {i}/{len(selected)}: pass={ok}/{i} ({100*ok/i:.2f}%) sub={sub}/{i} [{time.monotonic()-t0:.0f}s]", flush=True)
            n_ok = sum(r["passed"] for r in rows)
            by_t = {}
            for tier in ("easy", "medium", "hard"):
                tr = [r for r in rows if r["tier"] == tier]
                if tr:
                    by_t[tier] = {"pass": sum(x["passed"] for x in tr), "total": len(tr), "pct": round(100.0 * sum(x["passed"] for x in tr) / len(tr), 2)}
            summary = {
                "benchmark": f"LiteFold/RetroEnv-Curated (official test split, {len(rows)} tasks)",
                "model": model,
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
            (out_dir / f"retroenv_curated_{len(rows)}_{effort}_summary.json").write_text(json.dumps(summary, indent=2))
            (out_dir / f"retroenv_curated_{len(rows)}_{effort}_rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            print(f"RETROENV_OFFICIAL_{len(rows)}_{effort.upper()}:", json.dumps(summary), flush=True)
            out_all[effort] = summary
    finally:
        cut_svc.shutdown()
    return out_all


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pub = sub.add_parser("reconstruct-and-publish")
    p_pub.add_argument("--data-dir", type=Path, required=True)
    p_pub.add_argument("--targets", default="stage7-step40,stage7-step55")
    p_pub.add_argument("--skip-publish", action="store_true")

    p_rc = sub.add_parser("retroenv-official")
    p_rc.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p_rc.add_argument("--model", required=True)
    p_rc.add_argument("--output-dir", type=Path, required=True)
    p_rc.add_argument("--efforts", default="low")
    p_rc.add_argument("--max-tasks", type=int, default=150)
    p_rc.add_argument("--concurrency", type=int, default=48)

    args = ap.parse_args()
    if args.cmd == "reconstruct-and-publish":
        targets = [t.strip() for t in args.targets.split(",") if t.strip()]
        built = reconstruct_checkpoints(args.data_dir, targets)
        if not args.skip_publish:
            for name, path in built.items():
                publish_full_checkpoint(path, name)
    elif args.cmd == "retroenv-official":
        effs = [e.strip() for e in args.efforts.split(",") if e.strip()]
        run_official_retroenv_curated_full(args.base_url, args.model, args.output_dir, effs, args.max_tasks, args.concurrency)


if __name__ == "__main__":
    main()
