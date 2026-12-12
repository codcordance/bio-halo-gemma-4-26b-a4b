#!/usr/bin/env python3
"""Native Halo 1.3.0 Multi-Domain Bio-Chem Online Environmental GRPO Environment.

Supports 5 fully deterministic, CPU-verifiable scientific domains inside Halo's Ray rollout pool:
  1. BioLab        (`run_shell`, `submit_answer`)
  2. BixNotebook   (`list_workdir`, `edit_cell`, `submit_answer` — exact official BixBench notebook workflow)
  3. LabReasoning  (zero-tool pure-text verifiable RLVR targeting LAB-Bench SeqQA/Cloning/Protocol/BioStats)
  4. MolBio        (`run_python`, `evaluate_design`, `submit_design`)
  5. RetroGen      (`inspect_molecule`, `check_stock`, `search_disconnections`,
                    `validate_disconnection`, `emit_route`)

Designed for Halo 1.3.0 `scripts/training/grpo/environmental.py` with:
  - Anti-`no_submit` reward shaping (`submission_reward` + `turn_overflow_penalty`)
  - Live White Circle scientific-integrity reward compatibility (`_final_answer`, `_scoring_reference`)
  - Per-domain W&B slices (`domain/biolab/*`, `domain/molbio/*`, `domain/retrogen/*`)
  - Zero Modal runtime dependency & zero held-out contamination
"""

from __future__ import annotations

import ast
from functools import partial
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import types
from typing import Any
import uuid

try:
    from halo.environments.episodes.episode_keys import (
        ANSWER_KEY,
        COMPLETED_KEY,
        EPISODE_SLICES_KEY,
    )
    from halo.environments.episodes.episode_scoring import EpisodeGrade
    from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
    from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
    from halo.environments.registry import register_environment
    from halo.environments.tools.definitions import (
        NativeTool,
        NativeToolRegistry,
        ToolCallRefused,
        ToolParameter,
    )
except ModuleNotFoundError:
    # Standalone evaluation containers (without Halo training package installed) only
    # import pure environment helpers (_canon, _atom_economy, load_*_runtime).
    ANSWER_KEY = "answer"
    COMPLETED_KEY = "completed"
    EPISODE_SLICES_KEY = "episode_slices"
    EpisodeGrade = Any  # type: ignore[misc,assignment]
    Message = Any  # type: ignore[misc,assignment]
    StepOutcome = Any  # type: ignore[misc,assignment]
    Trajectory = Any  # type: ignore[misc,assignment]
    NativeToolUseEnvironment = object  # type: ignore[misc,assignment]

    def register_environment(*_args: Any, **_kwargs: Any):  # type: ignore[misc]
        return lambda cls: cls

    NativeTool = Any  # type: ignore[misc,assignment]
    NativeToolRegistry = Any  # type: ignore[misc,assignment]
    ToolCallRefused = RuntimeError  # type: ignore[misc,assignment]
    ToolParameter = Any  # type: ignore[misc,assignment]

REPO_ROOT = Path(__file__).resolve().parents[2]
BIOLAB_DIR = REPO_ROOT / "bio_posttrain" / "envs" / "biolab"
MOLBIO_DIR = REPO_ROOT / "bio_posttrain" / "envs" / "molbio"
RETROGEN_DIR = REPO_ROOT / "bio_posttrain" / "envs" / "retrogen"

SYSTEM_PROMPT = (
    "You are an expert computational biologist, molecular bioengineer, and synthetic organic chemist. "
    "Follow the exact tool workflow for each task:\n"
    "- Bioinformatics shell workspaces (`biolab`): inspect files and run Python/R/bash via `run_shell`, "
    "then call `submit_answer` with ONLY a non-empty concise final answer.\n"
    "- Bioinformatics Jupyter notebook workspaces (`bix_notebook`): inspect files with `list_workdir`, "
    "write and run analysis code cells with `edit_cell` (only Python or `%%bash` code cells), then call "
    "`submit_answer` with a non-empty concise final answer (never leave `answer` blank).\n"
    "- Zero-tool scientific reasoning (`lab_reasoning`): do NOT call any tools; keep your final output after "
    "thinking concise (<200 words) and wrap your final answer in `<answer>...</answer>` (or `[ANSWER]...[/ANSWER]`).\n"
    "- Molecular / synthetic biology design (`molbio`): read `task_data.json` via `run_python`, test candidates "
    "with `evaluate_design` (budget 4), then call `submit_design` with your best `design_json`.\n"
    "- Retrosynthesis planning (`retrogen`): use `inspect_molecule`, `check_stock`, `search_disconnections`, "
    "and `validate_disconnection`, then call `emit_route` with your complete `route_json`.\n"
    "- Official RetroEnv synthesis tree planning (`retro_curated`): use `stock_retrieve`, "
    "`reaction_precedent_search`, and `validate_disconnection`, then call `emit_routes` once with recursive "
    "`molecule -> reaction -> molecule` synthesis trees (`submission.routes`).\n"
    "Always finish cleanly before running out of turns. Never guess or fabricate tool outputs."
)

# ---------------------------------------------------------------------------
# Lightweight modal stub so pure-Python helpers in *_modal.py import cleanly
# inside Halo Docker / HF Jobs without requiring Modal auth or package.
# ---------------------------------------------------------------------------


def _ensure_modal_stub() -> None:
    if "modal" in sys.modules:
        return
    try:
        import modal  # noqa: F401
        return
    except Exception:
        pass

    mod = types.ModuleType("modal")

    class _DummyImage:
        @classmethod
        def debian_slim(cls, *a, **kw):
            return cls()

        def __getattr__(self, _name):
            return lambda *a, **kw: self

    class _DummyVol:
        @classmethod
        def from_name(cls, *a, **kw):
            return cls()

        def commit(self):
            pass

    class _DummySecret:
        @classmethod
        def from_name(cls, *a, **kw):
            return cls()

        @classmethod
        def from_local_environ(cls, *a, **kw):
            return cls()

    class _DummyApp:
        def __init__(self, *a, **kw):
            pass

        def function(self, *a, **kw):
            return lambda fn: fn

        def cls(self, *a, **kw):
            return lambda c: c

        def local_entrypoint(self, *a, **kw):
            return lambda fn: fn

    mod.App = _DummyApp
    mod.Image = _DummyImage
    mod.Volume = _DummyVol
    mod.Secret = _DummySecret
    mod.enter = lambda *a, **kw: (lambda fn: fn)
    mod.method = lambda *a, **kw: (lambda fn: fn)
    mod.concurrent = lambda *a, **kw: (lambda fn: fn)
    mod.web_server = lambda *a, **kw: (lambda fn: fn)
    sys.modules["modal"] = mod


# ---------------------------------------------------------------------------
# Lazy per-process caches (Ray actors each load once and reuse across episodes)
# ---------------------------------------------------------------------------

_BIOLAB_REGISTRY: dict[str, Any] | None = None
_MOLBIO_MODS: dict[str, Any] | None = None
_LAB_REASONING_MOD: Any | None = None
_RETRO_CACHE: dict[str, Any] = {}
_RETRO_CURATED_CACHE: dict[str, Any] = {}
_RETRO_LOCK = threading.Lock()


def load_biolab_registry() -> dict[str, Any]:
    global _BIOLAB_REGISTRY
    if _BIOLAB_REGISTRY is not None:
        return _BIOLAB_REGISTRY
    if str(BIOLAB_DIR) not in sys.path:
        sys.path.insert(0, str(BIOLAB_DIR))
    reg: dict[str, Any] = {}
    modules = [
        ("bix_skill_gen", "GENERATORS"),
        ("biolab_broad_part1", "PART1_GENERATORS"),
        ("biolab_broad_part2", "PART2_GENERATORS"),
        ("biolab_hard_capsules", "HARD_CAPSULE_GENERATORS"),
        ("biolab_hard_v2", "HARD_V2_GENERATORS"),
        ("biolab_hard_v3", "HARD_V3_GENERATORS"),
        ("biolab_open_v4", "OPEN_V4_GENERATORS"),
        ("biolab_remy_v5", "REMY_V5_GENERATORS"),
        ("biolab_remy_v6", "REMY_V6_GENERATORS"),
        ("biolab_remy_v7", "REMY_V7_GENERATORS"),
        ("biolab_bix_messy_v8", "BIX_MESSY_V8_GENERATORS"),
        ("biolab_bix_messy_v9", "BIX_MESSY_V9_GENERATORS"),
        ("biolab_bix_hard_v10", "BIX_HARD_V10_GENERATORS"),
        ("biolab_bix_r_v11", "BIX_R_V11_GENERATORS"),
        ("biolab_bix_v12_stage6", "BIX_V12_STAGE6_GENERATORS"),
        ("biolab_bix_v13_stage7", "BIX_V13_STAGE7_GENERATORS"),
        ("biolab_bix_v14_hard_bixbench", "BIX_V14_HARD_BIXBENCH_GENERATORS"),
    ]
    for mod_name, attr_name in modules:
        try:
            mod = importlib.import_module(mod_name)
            reg.update(getattr(mod, attr_name))
        except Exception:
            continue
    _BIOLAB_REGISTRY = reg
    return reg


def load_lab_reasoning_module() -> Any:
    global _LAB_REASONING_MOD
    if _LAB_REASONING_MOD is not None:
        return _LAB_REASONING_MOD
    if str(MOLBIO_DIR) not in sys.path:
        sys.path.insert(0, str(MOLBIO_DIR))
    _LAB_REASONING_MOD = importlib.import_module("lab_reasoning_env")
    return _LAB_REASONING_MOD


def load_molbio_modules() -> dict[str, Any]:
    global _MOLBIO_MODS
    if _MOLBIO_MODS is not None:
        return _MOLBIO_MODS
    _ensure_modal_stub()
    if str(MOLBIO_DIR) not in sys.path:
        sys.path.insert(0, str(MOLBIO_DIR))
    _MOLBIO_MODS = {
        "core": importlib.import_module("molbio_design_modal"),
        "v3": importlib.import_module("molbio_remy_v3"),
        "v4": importlib.import_module("molbio_remy_v4"),
        "v5": importlib.import_module("molbio_remy_v5"),
        "v6": importlib.import_module("molbio_remy_v6"),
        "v7": importlib.import_module("molbio_v7_stage5"),
    }
    return _MOLBIO_MODS


def _canon(smi: str) -> str | None:
    from rdkit import Chem
    if not smi or not isinstance(smi, str):
        return None
    m = Chem.MolFromSmiles(smi.strip())
    return Chem.MolToSmiles(m, canonical=True) if m is not None else None


def _atom_economy(prod_smi: str, react_smis: list[str]) -> float:
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    mp = Chem.MolFromSmiles(prod_smi)
    if mp is None:
        return 0.0
    pmw = Descriptors.MolWt(mp)
    rmw = 0.0
    for r in react_smis:
        mr = Chem.MolFromSmiles(r)
        if mr is None:
            return 0.0
        rmw += Descriptors.MolWt(mr)
    return round(min(100.0, 100.0 * pmw / rmw), 2) if rmw > 0 else 0.0


def ensure_retrogen_cache(cache_dir: str = "/data/hf_jobs_cache/retrogen_v1") -> Path:
    """Return pre-mounted RetroGen cache if present, else build locally into cache_dir."""
    for cand in (Path(cache_dir), Path("/data/hf_jobs_cache/retrogen_v1"), Path("/tmp/retrogen_v1")):
        needed = [
            cand / "stock_canonical.txt",
            cand / "top_templates.json",
            cand / "task_pools.json",
            cand / "hardened_ludo_pools.json",
        ]
        if all(p.exists() and p.stat().st_size > 0 for p in needed):
            return cand
    d = Path(cache_dir)

    import urllib.request
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    d.mkdir(parents=True, exist_ok=True)
    _ensure_modal_stub()
    if str(RETROGEN_DIR) not in sys.path:
        sys.path.insert(0, str(RETROGEN_DIR))

    base_cur = "https://huggingface.co/datasets/LiteFold/RetroEnv-Curated/resolve/main"
    base_orig = "https://huggingface.co/datasets/LiteFold/RetroEnv/resolve/main"

    def _fetch_text(url: str) -> str:
        req = urllib.request.Request(url, headers={"User-Agent": "halo-bio-env/1.0"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            return resp.read().decode("utf-8")

    # 1. Zero-contamination guard: collect ALL test & heldout IDs and canonical SMILES
    forbidden_ids: set[str] = set()
    forbidden_smiles: set[str] = set()
    for base_u in (base_cur, base_orig):
        for sub in (
            "tasks-private/test.jsonl",
            "tasks-private/heldout.jsonl",
            "tasks-public/test.jsonl",
            "tasks-public/heldout.jsonl",
        ):
            try:
                txt = _fetch_text(f"{base_u}/{sub}")
            except Exception:
                continue
            for line in txt.splitlines():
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

    # 2. Stock & templates
    stock_path = d / "stock_canonical.txt"
    if not stock_path.exists():
        stock_set = set()
        for line in _fetch_text(f"{base_cur}/stocks/paroutes-archive-leaves.smi").splitlines():
            s = line.strip().split()[0] if line.strip() else ""
            cs = _canon(s)
            if cs:
                stock_set.add(cs)
        stock_path.write_text("\n".join(sorted(stock_set)) + "\n", encoding="utf-8")

    tpl_path = d / "top_templates.json"
    if not tpl_path.exists():
        tpl_dict = json.loads(_fetch_text(f"{base_cur}/library/templates-visible.json"))
        valid_tpls = []
        for sm, freq in sorted(tpl_dict.items(), key=lambda kv: kv[1], reverse=True):
            if len(valid_tpls) >= 1500:
                break
            try:
                rxn = AllChem.ReactionFromSmarts(sm)
                if rxn is not None and rxn.GetNumReactantTemplates() == 1 and rxn.GetNumProductTemplates() >= 1:
                    valid_tpls.append({"smarts": sm, "freq": int(freq)})
            except Exception:
                continue
        tpl_path.write_text(json.dumps(valid_tpls), encoding="utf-8")

    # 3. Build pools using the exact logic from retrogen_modal & retrogen_ludo_hardened
    stock_set = set(x.strip() for x in stock_path.read_text().splitlines() if x.strip())
    raw_tpls = json.loads(tpl_path.read_text())
    compiled_tpls = [(t["smarts"], t["freq"], AllChem.ReactionFromSmarts(t["smarts"])) for t in raw_tpls[:600]]

    train_rows = []
    for line in _fetch_text(f"{base_cur}/tasks-private/train.jsonl").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        tid = row.get("task_id", "")
        pid = row.get("parent_id", "")
        tsmi = _canon(row.get("target_smiles", ""))
        if not tsmi or tid in forbidden_ids or pid in forbidden_ids or tsmi in forbidden_smiles:
            continue
        routes = row.get("reference_routes") or []
        ref = (routes[0].get("steps") or []) if routes else (row.get("reference_route") or [])
        steps = []
        valid_route = bool(ref)
        for st in ref:
            pc = _canon(st.get("product", ""))
            rcs = [_canon(x) for x in (st.get("reactants") or [])]
            if not pc or not rcs or any(x is None for x in rcs):
                valid_route = False
                break
            steps.append({"product": pc, "reactants": sorted(rcs)})
        if not valid_route:
            continue
        # Only keep steps whose final leaves are in stock
        prods = {s["product"] for s in steps}
        leaves = sorted({r for s in steps for r in s["reactants"] if r not in prods})
        if not leaves or not all(lv in stock_set for lv in leaves):
            continue
        train_rows.append({
            "task_id": tid,
            "target_smiles": tsmi,
            "n_steps": len(steps),
            "reference_steps": steps,
            "leaves": leaves,
        })

    # Standard pools (matching retrogen_modal.py)
    if not (d / "task_pools.json").exists():
        import random
        rng = random.Random(42)
        pools: dict[str, list[dict]] = {
            "retro_curriculum_1step": [],
            "retro_curriculum_2step": [],
            "retro_route_repair": [],
            "retro_green_constrained": [],
            "retro_reagent_partner": [],
        }
        for r in train_rows:
            tsmi = r["target_smiles"]
            steps = r["reference_steps"]
            if r["n_steps"] == 1:
                pools["retro_curriculum_1step"].append(r)
                st0 = steps[0]
                if len(st0["reactants"]) >= 2:
                    t_rp = dict(r)
                    t_rp["given_reactant"] = st0["reactants"][0]
                    pools["retro_reagent_partner"].append(t_rp)
            elif r["n_steps"] == 2:
                pools["retro_curriculum_2step"].append(r)
                # Route repair: corrupt one leaf into a non-stock bogus SMILES
                broken = [dict(s) for s in steps]
                broken[-1] = {"product": broken[-1]["product"], "reactants": [broken[-1]["reactants"][0] + "Br" if len(broken[-1]["reactants"]) == 1 else broken[-1]["reactants"][0], "C1CCCCC1N(=O)=O"]}
                t_rr = dict(r)
                t_rr["broken_steps"] = broken
                pools["retro_route_repair"].append(t_rr)

            # Green constrained: find an alternative template cut with different reactants
            if len(pools["retro_green_constrained"]) < 260 and r["n_steps"] == 1:
                mp = Chem.MolFromSmiles(tsmi)
                alt_cuts = []
                ref_key = tuple(sorted(steps[0]["reactants"]))
                for _, _, rxn in compiled_tpls[:200]:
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
                                if "." in rc or rc == tsmi or rc not in stock_set:
                                    ok = False
                                    break
                                rcs.append(rc)
                            key = tuple(sorted(rcs))
                            if ok and key != ref_key and key not in alt_cuts:
                                alt_cuts.append(key)
                        except Exception:
                            continue
                    if alt_cuts:
                        break
                if alt_cuts:
                    alt_set = set(alt_cuts[0])
                    excl = [x for x in steps[0]["reactants"] if x not in alt_set]
                    if excl:
                        t_gc = dict(r)
                        t_gc["excluded_stock"] = [excl[0]]
                        t_gc["min_atom_economy"] = max(45.0, min(65.0, _atom_economy(tsmi, list(alt_cuts[0])) - 5.0))
                        pools["retro_green_constrained"].append(t_gc)
        for k in pools:
            rng.shuffle(pools[k])
        (d / "task_pools.json").write_text(json.dumps(pools), encoding="utf-8")

    # Hardened Ludo pools
    if not (d / "hardened_ludo_pools.json").exists():
        std = json.loads((d / "task_pools.json").read_text())
        h_pools = {
            "retro_partner_blind_hard": list(std.get("retro_reagent_partner", [])),
            "retro_green_multi_excl_hard": list(std.get("retro_green_constrained", [])),
            "retro_curriculum_3step_hard": [r for r in train_rows if r["n_steps"] == 3][:220],
        }
        (d / "hardened_ludo_pools.json").write_text(json.dumps(h_pools), encoding="utf-8")

    return d


def load_retrogen_runtime(cache_dir: str = "/data/hf_jobs_cache/retrogen_v1") -> dict[str, Any]:
    with _RETRO_LOCK:
        if cache_dir in _RETRO_CACHE:
            return _RETRO_CACHE[cache_dir]
        from rdkit import RDLogger
        from rdkit.Chem import AllChem

        RDLogger.DisableLog("rdApp.*")
        d = ensure_retrogen_cache(cache_dir)
        stock = set(x.strip() for x in (d / "stock_canonical.txt").read_text().splitlines() if x.strip())
        raw_tpls = json.loads((d / "top_templates.json").read_text())
        templates = [(t["smarts"], t["freq"], AllChem.ReactionFromSmarts(t["smarts"])) for t in raw_tpls[:600]]
        pools = json.loads((d / "task_pools.json").read_text())
        h_pools = json.loads((d / "hardened_ludo_pools.json").read_text())
        pools.update(h_pools)
        v6_path = d / "v6_retro_pools.json"
        if v6_path.exists() and v6_path.stat().st_size > 0:
            pools.update(json.loads(v6_path.read_text()))
        # Deterministically build `retro_forward_bugfix_hard` from 3-step verified routes if not already present
        if "retro_forward_bugfix_hard" not in pools and pools.get("retro_curriculum_3step_hard"):
            bugfix_pool = []
            for idx_b, r in enumerate(pools["retro_curriculum_3step_hard"]):
                steps = r.get("reference_steps") or []
                if len(steps) < 3:
                    continue
                broken = [dict(s) for s in steps]
                corrupt_idx = 1 + (idx_b % (len(broken) - 1))
                rcs = list(broken[corrupt_idx]["reactants"])
                # Corrupt one leaf/intermediate into a realistic non-stock / wrong-halide decoy
                rcs[-1] = "C1CCCCC1N(=O)=O" if (idx_b % 2 == 0) else (rcs[-1] + "I")
                broken[corrupt_idx] = {"product": broken[corrupt_idx]["product"], "reactants": rcs}
                t_bf = dict(r)
                t_bf["broken_steps"] = broken
                bugfix_pool.append(t_bf)
            pools["retro_forward_bugfix_hard"] = bugfix_pool
        rt = {
            "stock": stock,
            "templates": templates,
            "pools": pools,
            "cut_cache": {},
            "lock": threading.Lock(),
        }
        _RETRO_CACHE[cache_dir] = rt
        return rt


def load_retro_curated_runtime(cache_dir: str | None = None) -> dict[str, Any]:
    """Load official LiteFold/RetroEnv-Curated TRAIN-only runtime (102,915 PaRoutes leaves,
    top-1,200 visible retro-templates, visible corpus reactions, and tasks-public/train.jsonl).
    NEVER loads test or heldout splits (100% OOD isolation guaranteed).
    """
    cache_dir = cache_dir or os.environ.get("RETRO_CURATED_CACHE_DIR") or "/data/hf_jobs_cache/retro_curated_v1"
    with _RETRO_LOCK:
        if cache_dir in _RETRO_CURATED_CACHE:
            return _RETRO_CURATED_CACHE[cache_dir]
        import gzip
        from rdkit import RDLogger
        from rdkit.Chem import AllChem

        RDLogger.DisableLog("rdApp.*")
        cdir = Path(cache_dir)

        def _get_file(rel: str) -> Path:
            local_p = cdir / rel
            if local_p.is_file() and local_p.stat().st_size > 0:
                return local_p
            from huggingface_hub import hf_hub_download
            return Path(hf_hub_download("LiteFold/RetroEnv-Curated", rel, repo_type="dataset"))

        stock_p = _get_file("stocks/paroutes-archive-leaves.smi")
        tpl_p = _get_file("library/templates-visible.json")
        rxn_p = _get_file("library/reactions.jsonl.gz")
        train_pub_p = _get_file("tasks-public/train.jsonl")

        stock = {line.strip().split()[0] for line in stock_p.read_text(encoding="utf-8").splitlines() if line.strip()}
        raw_tpls = json.loads(tpl_p.read_text(encoding="utf-8"))
        templates = []
        for sm, freq in sorted(raw_tpls.items(), key=lambda kv: -kv[1])[:1200]:
            try:
                rxn = AllChem.ReactionFromSmarts(sm)
                if rxn is not None:
                    templates.append((sm, int(freq), rxn))
            except Exception:
                continue

        vis_rxns: dict[str, list[list[str]]] = {}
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
                    vis_rxns.setdefault(ps, []).append(sorted(rcs))

        train_by_id: dict[str, dict[str, Any]] = {}
        train_list: list[dict[str, Any]] = []
        for line in train_pub_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            train_by_id[row["task_id"]] = row
            train_list.append(row)

        rt = {
            "stock": stock,
            "templates": templates,
            "vis_rxns": vis_rxns,
            "train_by_id": train_by_id,
            "train_list": train_list,
            "cut_cache": {},
            "lock": threading.Lock(),
        }
        _RETRO_CURATED_CACHE[cache_dir] = rt
        return rt


def grade_biolab_deterministic(predicted: str, ideal: str, eval_mode: str) -> tuple[int, str]:
    if not predicted or not predicted.strip():
        return 0, "empty"
    pred = predicted.strip()
    if eval_mode == "range_verifier":
        try:
            lo, hi = ast.literal_eval(ideal)
            cleaned = pred.replace(",", "").replace("%", "").strip()
            nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", cleaned)
            if nums:
                val = float(nums[-1])
                if float(lo) <= val <= float(hi):
                    return 1, "range_exact"
                return 0, f"range_miss({val})"
        except Exception as exc:
            return 0, f"range_parse_err({exc})"
        return 0, "range_no_num"

    ct = re.sub(r"[^a-zA-Z0-9_:]", "", str(ideal)).lower()
    cp = re.sub(r"[^a-zA-Z0-9_:]", "", pred).lower()
    if cp == ct:
        return 1, "str_exact"
    if ct.isdigit():
        nums = re.findall(r"\b\d+\b", pred)
        if len(nums) == 1 and nums[0] == ct:
            return 1, "int_exact"
    return 0, "str_miss"


def _make_episode_workdir(prefix: str) -> Path:
    root = Path("/var/tmp/halo_bio_workdirs")
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=str(root)))


def _run_subprocess_cmd(cmd: list[str], cwd: Path, timeout_sec: int = 25) -> str:
    env = os.environ.copy()
    env["TMPDIR"] = str(cwd / ".tmp")
    (cwd / ".tmp").mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        out = f"exit_code={proc.returncode}\n"
        if stdout:
            out += f"stdout:\n{stdout[:2500]}\n"
        if stderr:
            out += f"stderr:\n{stderr[:800]}\n"
        return out
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()
        return f"exit_code=124\nstderr:\nCommand timed out after {timeout_sec}s.\n"


# ---------------------------------------------------------------------------
# Main Halo 1.3.0 Environment Class
# ---------------------------------------------------------------------------


class BioChemEnvironment(NativeToolUseEnvironment):
    """Multi-turn verifiable BioLab + MolBio + RetroGen environment for Halo Online Env-GRPO."""

    DEFAULT_MAX_TURNS = 10
    requires_answer = True
    SHAPING_COMPONENTS = ("tool_shaping", "submission_shaping", "concise_shaping")

    LENGTH_CUTOFF_NUDGE = (
        "Your previous turn was cut off before making a tool call, so nothing was recorded. "
        "Make your tool call now (or call the submission tool with your best verified answer)."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE = (
        "Your previous turn reached its length limit while writing a tool call, so the call was not run. "
        "Make the call again concisely, keeping reasoning outside tool arguments."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING = (
        "Your previous turn reached its length limit while writing a tool call, so the call was not run. "
        "Make the call again concisely."
    )
    EMPTY_TURN_NUDGE = (
        "Your previous turn ended without a tool call, so nothing was recorded. "
        "Make your next tool call or call the submission tool now."
    )
    EMPTY_TURN_NUDGE_NO_REASONING = EMPTY_TURN_NUDGE
    TEXT_TURN_NUDGE = (
        "Your turn made no tool call, so nothing was executed or submitted. "
        "Use the task's tools to verify your analysis, and finish by calling the submission tool "
        "(`submit_answer`, `submit_design`, or `emit_route`)."
    )

    def __init__(
        self,
        cmd_timeout: int = 25,
        molbio_eval_budget: int = 4,
        retrogen_cache_dir: str = "/data/hf_jobs_cache/retrogen_v1",
        submission_reward: float = 0.15,
        system_prompt: str | None = None,
        **kwargs,
    ):
        self.cmd_timeout = int(cmd_timeout)
        self.molbio_eval_budget = int(molbio_eval_budget)
        self.retrogen_cache_dir = str(retrogen_cache_dir)
        self.submission_reward = float(submission_reward)
        self._ep_state: dict[int, dict[str, Any]] = {}

        registry = self._build_tool_registry()
        super().__init__(
            tool_registry=registry,
            system_prompt=system_prompt or SYSTEM_PROMPT,
            **kwargs,
        )

    def _build_tool_registry(self) -> NativeToolRegistry:
        reg = NativeToolRegistry()
        # --- BioLab & BixNotebook tools ---
        reg.register(NativeTool(
            name="run_shell",
            description="Execute a bash command inside the BioLab task working directory. Returns exit_code, stdout, stderr.",
            parameters=[ToolParameter(name="command", type="string", description="Bash command to execute.")],
            handler=self._tool_run_shell,
        ))
        reg.register(NativeTool(
            name="list_workdir",
            description="Recursively lists the contents of the working directory as a nested JSON dictionary (BixNotebook workflow).",
            parameters=[],
            handler=self._tool_list_workdir,
        ))
        reg.register(NativeTool(
            name="edit_cell",
            description=(
                "Edit the Jupyter notebook by appending or modifying a Python (or %%bash) code cell at `idx`. "
                "The notebook is automatically re-executed from Cell 0 and its updated markdown state is returned."
            ),
            parameters=[
                ToolParameter(name="contents", type="string", description="Code block to insert into the cell."),
                ToolParameter(name="idx", type="integer", description="0-based cell index to edit; omit to append a new cell.", required=False),
            ],
            handler=self._tool_edit_cell,
        ))
        reg.register(NativeTool(
            name="submit_answer",
            description="Submit the final non-empty concise answer for a BioLab or BixNotebook task and finish the episode.",
            parameters=[ToolParameter(name="answer", type="string", description="Non-empty concise final answer only.")],
            handler=self._tool_submit_answer,
        ))
        # --- MolBio tools ---
        reg.register(NativeTool(
            name="run_python",
            description="Execute a Python snippet inside the MolBio working directory (which contains task_data.json).",
            parameters=[ToolParameter(name="code", type="string", description="Python code to execute.")],
            handler=self._tool_run_python,
        ))
        reg.register(NativeTool(
            name="evaluate_design",
            description="Evaluate a candidate MolBio design JSON against the biophysical verifier (budget: 4 calls).",
            parameters=[ToolParameter(name="design_json", type="string", description="JSON string of the candidate design.")],
            handler=self._tool_evaluate_design,
        ))
        reg.register(NativeTool(
            name="submit_design",
            description="Submit your final MolBio design JSON and finish the episode.",
            parameters=[ToolParameter(name="design_json", type="string", description="JSON string of the final design.")],
            handler=self._tool_submit_design,
        ))
        # --- RetroGen tools ---
        reg.register(NativeTool(
            name="inspect_molecule",
            description="Canonicalize a SMILES string and inspect formula, MW, heavy atoms, rings, and stock status.",
            parameters=[ToolParameter(name="smiles", type="string", description="Molecule SMILES string.")],
            handler=self._tool_inspect_molecule,
        ))
        reg.register(NativeTool(
            name="check_stock",
            description="Check purchasable stock and exclusion status for a list of SMILES strings.",
            parameters=[ToolParameter(name="smiles_list", type="array", description="List of SMILES strings to check.")],
            input_schema={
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
            handler=self._tool_check_stock,
        ))
        reg.register(NativeTool(
            name="search_disconnections",
            description="Search patent retrosynthetic disconnections for a product SMILES.",
            parameters=[
                ToolParameter(name="smiles", type="string", description="Product SMILES to disconnect."),
                ToolParameter(name="max_results", type="integer", description="Max candidate disconnections (1-12).", required=False),
            ],
            handler=self._tool_search_disconnections,
        ))
        reg.register(NativeTool(
            name="validate_disconnection",
            description="Validate a single retrosynthetic disconnection (product -> reactants) against the frozen reaction library.",
            parameters=[
                ToolParameter(name="target_smiles", type="string", description="Product SMILES (retrogen).", required=False),
                ToolParameter(name="reactant_smiles", type="array", description="List of reactant SMILES (retrogen).", required=False),
                ToolParameter(name="product_smiles", type="string", description="Product SMILES (retro_curated).", required=False),
                ToolParameter(name="reactants", type="array", description="List of reactant SMILES (retro_curated).", required=False),
            ],
            input_schema={
                "type": "object",
                "properties": {
                    "target_smiles": {"type": "string", "description": "Product SMILES (retrogen)."},
                    "reactant_smiles": {"type": "array", "items": {"type": "string"}, "description": "Reactant SMILES (retrogen)."},
                    "product_smiles": {"type": "string", "description": "Product SMILES (retro_curated)."},
                    "reactants": {"type": "array", "items": {"type": "string"}, "description": "Reactant SMILES (retro_curated)."},
                },
            },
            handler=self._tool_validate_disconnection,
        ))
        reg.register(NativeTool(
            name="emit_route",
            description="Submit the final complete retrosynthetic route JSON (list of {product, reactants} steps) and finish.",
            parameters=[ToolParameter(name="route_json", type="string", description="JSON string of the route steps list.")],
            handler=self._tool_emit_route,
        ))
        # --- Official LiteFold/RetroEnv-Curated tools ---
        reg.register(NativeTool(
            name="stock_retrieve",
            description="Check exact stock membership in the frozen PaRoutes building-block inventory (102,915 leaves).",
            parameters=[
                ToolParameter(name="query", type="string", description="Molecule SMILES to check in stock."),
                ToolParameter(name="mode", type="string", description="Lookup mode ('exact').", required=False),
            ],
            handler=self._tool_stock_retrieve,
        ))
        reg.register(NativeTool(
            name="reaction_precedent_search",
            description="Search the frozen visible reaction/template library for precedents producing `product_smiles`.",
            parameters=[
                ToolParameter(name="product_smiles", type="string", description="Product SMILES."),
                ToolParameter(name="limit", type="integer", description="Max precedents (1-10).", required=False),
            ],
            handler=self._tool_reaction_precedent_search,
        ))
        reg.register(NativeTool(
            name="emit_routes",
            description="Submit 1 to 5 recursive synthesis trees (`molecule -> reaction -> molecule`) via `submission.routes`.",
            parameters=[ToolParameter(name="submission", type="object", description="Object with key `routes` holding root molecule trees.")],
            input_schema={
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
            handler=self._tool_emit_routes,
        ))
        return reg

    # -----------------------------------------------------------------------
    # Episode lifecycle: reset, step, release, grade, shaping, metrics
    # -----------------------------------------------------------------------

    def _parse_spec(self, context: dict[str, Any] | None) -> dict[str, Any]:
        raw = (context or {}).get(ANSWER_KEY)
        if isinstance(raw, str):
            raw = json.loads(raw)
        if not isinstance(raw, dict) or "domain" not in raw:
            raise ValueError(f"BioChemEnvironment requires dict answer spec with 'domain', got {type(raw).__name__}")
        return raw

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        spec = self._parse_spec(context)
        domain = str(spec["domain"]).lower()
        family = str(spec["family"])
        difficulty = int(spec.get("difficulty", 2))

        traj = super()._reset_single(prompt, context)
        ep_uid = uuid.uuid4().hex
        traj.info["_ep_uid"] = ep_uid
        traj.info["domain"] = domain
        traj.info["family"] = family
        traj.info["difficulty"] = difficulty
        traj.info["submitted_via_tool"] = False
        traj.info["verified_pass"] = False
        traj.info["grade_detail"] = "not_submitted"
        traj.info["terminal_called"] = False
        traj.info[EPISODE_SLICES_KEY] = {"domain": domain}

        if domain in ("biolab", "bix_notebook"):
            seed = int(spec["seed"])
            reg = load_biolab_registry()
            if family not in reg:
                raise ValueError(f"Unknown BioLab/BixNotebook family: {family}")
            wdir = _make_episode_workdir(f"halo_{domain}_{family}_")
            meta = reg[family](seed=seed, difficulty=difficulty, out_dir=wdir)
            traj.info["_seed"] = seed
            traj.info["_workdir"] = str(wdir)
            traj.info["_ideal"] = str(meta["ideal"])
            traj.info["_eval_mode"] = str(meta.get("eval_mode", "str_verifier"))
            if domain == "bix_notebook":
                self._ep_state[ep_uid] = {"nb_cells": []}
        elif domain == "lab_reasoning":
            seed = int(spec["seed"])
            lr = load_lab_reasoning_module()
            if family not in lr.LAB_REASONING_GENERATORS:
                raise ValueError(f"Unknown lab_reasoning family: {family}")
            meta = lr.LAB_REASONING_GENERATORS[family](seed=seed, difficulty=difficulty)
            traj.info["_ideal"] = str(meta["ideal"])
            traj.info["_eval_mode"] = str(meta.get("eval_mode", "mcq_letter"))
        elif domain == "molbio":
            seed = int(spec["seed"])
            mods = load_molbio_modules()
            mc = mods["core"]
            if family in (mods["v4"].ENV_NAME, mods["v5"].ENV_NAME):
                ver = mods["v4"] if family == mods["v4"].ENV_NAME else mods["v5"]
                task = ver.build_task(mc._build_task("pcr_primer_design", difficulty, seed), seed)
                eval_fn = partial(ver.evaluate_design, base_verifier=mc._evaluate_molbio_design)
            elif family == mods["v3"].ENV_NAME:
                task = mods["v3"].build_task(family, difficulty, seed)
                eval_fn = mods["v3"].evaluate_design
            elif family in mods["v6"].REMY_V6_ENVS:
                task = mods["v6"].build_task(family, difficulty, seed)
                eval_fn = mods["v6"].evaluate_design
            elif family in mods["v7"].MOLBIO_V7_ENVS:
                task = mods["v7"].build_task(family, difficulty, seed)
                eval_fn = mods["v7"].evaluate_design
            else:
                task = mc._build_task(family, difficulty, seed)
                eval_fn = mc._evaluate_molbio_design

            wdir = _make_episode_workdir(f"halo_molbio_{family}_")
            inspect_payload = {k: v for k, v in task.items() if k != "prompt"}
            if family == "codon_optimization_cloning":
                inspect_payload["ecoli_codon_weights"] = mc.ECOLI_CODON_WEIGHTS
                inspect_payload["restriction_sites"] = {k: mc.RESTRICTION_SITES[k] for k in task["forbidden_enzymes"]}
            (wdir / "task_data.json").write_text(json.dumps(inspect_payload, indent=2), encoding="utf-8")
            traj.info["_seed"] = seed
            traj.info["_workdir"] = str(wdir)
            traj.info["_molbio_evals_used"] = 0
            self._ep_state[traj.info["_ep_uid"]] = {
                "molbio_task": task,
                "molbio_eval_fn": eval_fn,
                "molbio_inspect_payload": inspect_payload,
            }
        elif domain == "retrogen":
            rt = load_retrogen_runtime(self.retrogen_cache_dir)
            task_idx = int(spec.get("task_idx") or 0)
            pool = rt["pools"].get(family) or []
            if not pool:
                raise ValueError(f"Empty RetroGen pool for family: {family}")
            wanted_smi = _canon(spec.get("target_smiles") or "") if spec.get("target_smiles") else None
            task = None
            if wanted_smi:
                for cand in pool:
                    if cand.get("target_smiles") == wanted_smi:
                        task = cand
                        break
            if task is None:
                task = pool[task_idx % len(pool)]
            self._ep_state[traj.info["_ep_uid"]] = {
                "retro_task": task,
                "retro_excluded": set(task.get("excluded_stock") or []),
            }
            if family == "retro_partner_blind_hard" and difficulty >= 3:
                traj.info["_retro_search_cap"] = 0
            elif family == "retro_forward_bugfix_hard":
                traj.info["_retro_search_cap"] = 4
            elif family in ("retro_curriculum_3step_hard", "retro_curriculum_4step_hard"):
                traj.info["_retro_search_cap"] = 8
            else:
                traj.info["_retro_search_cap"] = 6
            traj.info["_retro_searches_used"] = 0
            traj.info["_retro_hide_stock"] = family in (
                "retro_partner_blind_hard",
                "retro_green_multi_excl_hard",
                "retro_curriculum_2step",
                "retro_curriculum_3step_hard",
                "retro_curriculum_4step_hard",
                "retro_convergent_depth",
                "retro_forward_bugfix_hard",
            )
        elif domain == "retro_curated":
            rt_c = load_retro_curated_runtime()
            tid = str(spec.get("curated_id") or spec.get("task_id") or "")
            task = rt_c["train_by_id"].get(tid)
            if task is None:
                task_idx = int(spec.get("task_idx") or 0)
                task = rt_c["train_list"][task_idx % len(rt_c["train_list"])]
            self._ep_state[traj.info["_ep_uid"]] = {
                "curated_task": task,
                "curated_excluded": set((task.get("constraints") or {}).get("excluded_stock") or []),
            }
        else:
            raise ValueError(f"Unsupported domain: {domain}")

        return traj

    def _release_episode(self, episode_id: int) -> None:
        trajectory = self._trajectories.get(episode_id)
        if trajectory is None:
            return
        wdir = trajectory.info.pop("_workdir", None)
        if wdir:
            shutil.rmtree(wdir, ignore_errors=True)
        ep_uid = trajectory.info.get("_ep_uid")
        if ep_uid:
            self._ep_state.pop(ep_uid, None)

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        outcome = super()._step_single(trajectory, action, context)
        if trajectory.info.get("terminal_called"):
            trajectory.info[COMPLETED_KEY] = True
            return StepOutcome(
                trajectory=trajectory,
                reward=outcome.reward,
                done=True,
                truncated=False,
                info=outcome.info,
            )
        return outcome

    def _finalize_text_response(self, trajectory: Trajectory, action: str, *, last_turn: bool) -> StepOutcome:
        """For zero-tool `lab_reasoning`, grade direct text response immediately; otherwise nudge tool use."""
        if trajectory.info.get("domain") == "lab_reasoning":
            lr = load_lab_reasoning_module()
            passed, detail = lr.grade_lab_reasoning(
                action,
                str(trajectory.info.get("_ideal", "")),
                str(trajectory.info.get("_eval_mode", "mcq_letter")),
            )
            has_tag = bool(
                re.search(r"<answer>\s*.*?\s*</answer>", str(action or ""), re.DOTALL | re.I)
                or re.search(r"\[ANSWER\]\s*.*?\s*\[/ANSWER\]", str(action or ""), re.DOTALL | re.I)
            )
            trajectory.info["final_response"] = str(action or "")[-1000:]
            trajectory.info["_raw_response_chars"] = len(str(action or ""))
            trajectory.info["submitted_via_tool"] = has_tag
            trajectory.info["terminal_called"] = True
            trajectory.info["verified_pass"] = bool(passed)
            trajectory.info["grade_detail"] = detail
            trajectory.info[COMPLETED_KEY] = True
            return StepOutcome(trajectory=trajectory, reward=0.0, done=True, truncated=False, info={})
        ended = last_turn or trajectory.num_turns >= self.max_turns
        if not ended:
            trajectory.add_message(Message.user(self.TEXT_TURN_NUDGE))
        return StepOutcome(trajectory=trajectory, reward=0.0, done=ended, truncated=ended, info={})

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        return trajectory.info.get("final_response")

    def _scoring_reference(self, trajectory: Trajectory) -> str | None:
        return trajectory.info.get("_ideal")

    def _episode_shaping(self, trajectory: Trajectory) -> dict[str, float]:
        base = super()._episode_shaping(trajectory)
        if trajectory.info.get("domain") == "lab_reasoning" and base.get("tool_shaping", 0.0) < 0.0:
            # Zero-tool reasoning tasks should NOT incur no_tool_use_penalty
            base["tool_shaping"] = min(0.0, base["tool_shaping"] + float(getattr(self, "no_tool_use_penalty", 0.0)))
        if trajectory.info.get("domain") == "lab_reasoning":
            # Penalize verbose post-<channel|> rambling (>1600 chars) that causes answer-room truncation
            raw_chars = int(trajectory.info.get("_raw_response_chars", 0))
            if raw_chars > 1600:
                base["concise_shaping"] = -0.15
        sub_bonus = self.submission_reward if trajectory.info.get("submitted_via_tool") else 0.0
        base["submission_shaping"] = sub_bonus
        return base

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        passed = bool(trajectory.info.get("verified_pass"))
        return EpisodeGrade(1.0 if passed else 0.0)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        m = super().rollout_metrics(trajectory)
        m["outcome/submitted_via_tool"] = 1.0 if trajectory.info.get("submitted_via_tool") else 0.0
        m["outcome/verified_pass"] = 1.0 if trajectory.info.get("verified_pass") else 0.0
        return m

    # -----------------------------------------------------------------------
    # Domain guard + tool handlers
    # -----------------------------------------------------------------------

    def _require_domain(self, expected: str | tuple[str, ...]) -> Trajectory:
        traj = self.active_trajectory()
        if traj is None:
            raise RuntimeError("Tool called outside active episode")
        dom = traj.info.get("domain")
        allowed = (expected,) if isinstance(expected, str) else expected
        if dom not in allowed:
            if dom == "lab_reasoning":
                raise ToolCallRefused(
                    "No external tools are allowed on 'lab_reasoning' tasks. "
                    "Solve directly in text and output <answer>X</answer>."
                )
            raise ToolCallRefused(
                f"Tool belongs to domain '{expected}', but this task is '{dom}'. "
                f"Use only the tools specified in the prompt."
            )
        return traj

    # --- BioLab & BixNotebook ---
    @staticmethod
    def _list_dir_recursive(path: Path) -> dict[str, Any]:
        index: dict[str, Any] = {}
        for item in sorted(path.iterdir(), key=lambda p: p.name):
            if item.name.startswith("."):
                continue
            if item.is_dir():
                index.setdefault("directories", {})
                index[item.name] = BioChemEnvironment._list_dir_recursive(item)
            else:
                index.setdefault("files", []).append(item.name)
        return index

    def _run_notebook_cells(self, cells: list[str], cwd: Path, active_idx: int | None = None) -> str:
        """Execute notebook cells 0..k sequentially in a fresh Python process (supports %%bash cells).

        Returns a compact markdown view (active cell full code+output + 1-line summaries for prior cells)
        so multi-turn episodes stay well inside token/VRAM budgets without O(T^2) context bloat.
        """
        runner = (
            "import json, subprocess, sys, traceback\n"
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
            "    import io, contextlib\n"
            "    buf = io.StringIO()\n"
            "    err = ''\n"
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
        res_txt = _run_subprocess_cmd([sys.executable, "_nb_runner.py"], cwd=cwd, timeout_sec=self.cmd_timeout)
        out_path = cwd / "_nb_outputs.json"
        outputs = []
        if out_path.exists():
            try:
                outputs = json.loads(out_path.read_text(encoding="utf-8"))
            except Exception:
                outputs = []
        focus = active_idx if (active_idx is not None and 0 <= active_idx < len(cells)) else (len(cells) - 1)
        md = []
        if len(cells) > 1:
            prior_lines = []
            for idx, src in enumerate(cells):
                if idx == focus:
                    continue
                n_lines = max(1, len(str(src).splitlines()))
                if idx < len(outputs):
                    o = outputs[idx]
                    err = (o.get("err") or "").strip()
                    out_s = (o.get("out") or "").strip().replace("\n", " | ")
                    if err:
                        status = f"ERR: {err.splitlines()[-1][:100]}"
                    elif out_s:
                        status = f"ok -> {out_s[:120]}"
                    else:
                        status = "ok (no stdout)"
                else:
                    status = "not run"
                prior_lines.append(f"- Cell {idx} ({n_lines}L): {status}")
            md.append("### Prior Cells Summary:\n" + "\n".join(prior_lines[-8:]))
        if 0 <= focus < len(cells):
            src_txt = str(cells[focus])
            if len(src_txt) > 1500:
                src_txt = src_txt[:1500] + "\n# <...code truncated...>"
            md.append(f"### Cell {focus}:\n```python\n{src_txt}\n```")
            if focus < len(outputs):
                o = outputs[focus]
                combined = (o.get("out") or "") + (("\n" + o["err"]) if o.get("err") else "")
                if combined.strip():
                    if len(combined) > 2200:
                        combined = combined[:1100] + "\n<...output limited...>\n" + combined[-1100:]
                    md.append(f"### Output {focus}:\n```\n{combined}\n```")
                else:
                    md.append(f"### Output {focus}:\n```\n(no stdout/stderr)\n```")
        if not outputs and "exit_code=0" not in res_txt:
            md.append(f"### Notebook Execution Error:\n```\n{res_txt[:1200]}\n```")
        return "\n".join(md)[:4200]

    def _ensure_workdir(self, traj: Trajectory) -> Path:
        """Return episode workdir, deterministically self-healing if an external cleanup ever removed it."""
        wdir = Path(traj.info["_workdir"])
        if wdir.is_dir():
            return wdir
        wdir.mkdir(parents=True, exist_ok=True)
        dom = traj.info.get("domain")
        if dom in ("biolab", "bix_notebook"):
            reg = load_biolab_registry()
            reg[traj.info["family"]](
                seed=int(traj.info["_seed"]),
                difficulty=int(traj.info["difficulty"]),
                out_dir=wdir,
            )
        elif dom == "molbio":
            st = self._ep_state.get(traj.info.get("_ep_uid"), {})
            payload = st.get("molbio_inspect_payload")
            if payload is not None:
                (wdir / "task_data.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return wdir

    def _tool_list_workdir(self) -> str:
        traj = self._require_domain("bix_notebook")
        wdir = self._ensure_workdir(traj)
        return json.dumps(self._list_dir_recursive(wdir), indent=2)

    def _tool_edit_cell(self, contents: str, idx: int | None = None) -> str:
        traj = self._require_domain("bix_notebook")
        wdir = self._ensure_workdir(traj)
        st = self._ep_state[traj.info["_ep_uid"]]
        cells: list[str] = st["nb_cells"]
        c_idx = None
        if idx is not None:
            try:
                c_idx = int(idx)
            except (ValueError, TypeError):
                c_idx = None
        if c_idx is None or c_idx < 0 or c_idx >= len(cells):
            cells.append(str(contents))
            active_idx = len(cells) - 1
            header = f"Appended new cell (#{active_idx})."
        else:
            cells[c_idx] = str(contents)
            active_idx = c_idx
            header = f"Edited cell #{c_idx}."
        md = self._run_notebook_cells(cells, wdir, active_idx=active_idx)
        return f"{header}\n\nMarkdown representation of notebook contents (/workspace/notebook.ipynb):\n\n{md}"

    def _tool_run_shell(self, command: str) -> str:
        traj = self._require_domain("biolab")
        wdir = self._ensure_workdir(traj)
        return _run_subprocess_cmd(["bash", "-lc", str(command)], cwd=wdir, timeout_sec=self.cmd_timeout)

    def _tool_submit_answer(self, answer: str) -> str:
        traj = self._require_domain(("biolab", "bix_notebook"))
        raw_pred = str(answer or "").strip()
        m_xml = re.search(r"<answer>\s*(.*?)\s*</answer>", raw_pred, re.DOTALL | re.I)
        pred = m_xml.group(1).strip() if m_xml else raw_pred
        if not pred:
            raise ToolCallRefused(
                "submit_answer requires a non-empty 'answer' string (e.g. submit_answer(answer='0.075')). "
                "Please call submit_answer again with your concise computed answer."
            )
        passed, detail = grade_biolab_deterministic(pred, traj.info["_ideal"], traj.info["_eval_mode"])
        traj.info["final_response"] = pred
        traj.info["submitted_via_tool"] = True
        traj.info["terminal_called"] = True
        traj.info["verified_pass"] = bool(passed)
        traj.info["grade_detail"] = detail
        return f"Submitted answer: {pred}"

    # --- MolBio ---
    def _tool_run_python(self, code: str) -> str:
        traj = self._require_domain("molbio")
        wdir = self._ensure_workdir(traj)
        script = wdir / "_run.py"
        script.write_text(str(code), encoding="utf-8")
        return _run_subprocess_cmd([sys.executable, str(script)], cwd=wdir, timeout_sec=self.cmd_timeout)

    @staticmethod
    def _parse_json_obj(raw: Any) -> dict[str, Any]:
        if isinstance(raw, dict):
            return raw
        if isinstance(raw, str):
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return obj
        raise ValueError("Expected a JSON object string")

    def _tool_evaluate_design(self, design_json: str) -> str:
        traj = self._require_domain("molbio")
        used = int(traj.info.get("_molbio_evals_used", 0))
        if used >= self.molbio_eval_budget:
            raise ToolCallRefused(
                f"evaluate_design budget ({self.molbio_eval_budget}) exhausted. Call submit_design now."
            )
        traj.info["_molbio_evals_used"] = used + 1
        design = self._parse_json_obj(design_json)
        st = self._ep_state[traj.info["_ep_uid"]]
        res = st["molbio_eval_fn"](st["molbio_task"], design)
        return json.dumps(res, ensure_ascii=False)[:3000]

    def _tool_submit_design(self, design_json: str) -> str:
        traj = self._require_domain("molbio")
        try:
            design = self._parse_json_obj(design_json)
            st = self._ep_state[traj.info["_ep_uid"]]
            res = st["molbio_eval_fn"](st["molbio_task"], design)
            passed = bool(res.get("all_pass") if "all_pass" in res else res.get("passed"))
            fails = res.get("failed_checks", res.get("failures", []))
            detail = "molbio_pass" if passed else f"molbio_fail:{str(fails)[:120]}"
        except Exception as exc:
            passed = False
            detail = f"molbio_parse_err:{exc}"
        traj.info["final_response"] = str(design_json)[:2000]
        traj.info["submitted_via_tool"] = True
        traj.info["terminal_called"] = True
        traj.info["verified_pass"] = passed
        traj.info["grade_detail"] = detail
        return "Design recorded."

    # --- RetroGen ---
    def _retro_search_cuts(self, prod_smi: str, excluded: set[str], max_results: int, hide_stock: bool) -> dict[str, Any]:
        from rdkit import Chem
        rt = load_retrogen_runtime(self.retrogen_cache_dir)
        cs = _canon(prod_smi)
        if cs is None:
            return {"error": f"Invalid SMILES: {prod_smi}"}
        with rt["lock"]:
            cached = rt["cut_cache"].get(cs)
            if cached is None:
                mp = Chem.MolFromSmiles(cs)
                cuts = []
                seen = set()
                for _, freq, rxn in rt["templates"]:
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
                if len(rt["cut_cache"]) < 5000:
                    rt["cut_cache"][cs] = cuts
                cached = cuts
        out_cuts = []
        for c in cached[: max(1, min(12, int(max_results)))]:
            item = dict(c)
            if not hide_stock:
                item["all_in_stock"] = all((r in rt["stock"] and r not in excluded) for r in c["reactants"])
                item["any_excluded"] = any(r in excluded for r in c["reactants"])
            out_cuts.append(item)
        return {"product": cs, "n_candidates": len(out_cuts), "candidates": out_cuts}

    def _retro_validate_step(self, prod_smi: str, react_smis: list[str], excluded: set[str], ref_steps: list[dict]) -> dict[str, Any]:
        rt = load_retrogen_runtime(self.retrogen_cache_dir)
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
            return {"valid": False, "error": "Empty reactants or self-loop"}
        key = sorted(rcs)
        tpl_match = any(st["product"] == pc and sorted(st["reactants"]) == key for st in (ref_steps or []))
        if not tpl_match:
            self._retro_search_cuts(pc, excluded, max_results=16, hide_stock=True)
            for c in rt["cut_cache"].get(pc, []):
                if sorted(c["reactants"]) == key:
                    tpl_match = True
                    break
        stock_status = {r: (r in rt["stock"] and r not in excluded) for r in rcs}
        return {
            "valid": tpl_match,
            "product": pc,
            "reactants": rcs,
            "atom_economy_pct": _atom_economy(pc, rcs),
            "stock_status": stock_status,
            "all_in_stock": all(stock_status.values()),
            "excluded_reactants_used": [r for r in rcs if r in excluded],
        }

    def _tool_inspect_molecule(self, smiles: str) -> str:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, rdMolDescriptors
        traj = self._require_domain("retrogen")
        rt = load_retrogen_runtime(self.retrogen_cache_dir)
        excluded = self._ep_state[traj.info["_ep_uid"]]["retro_excluded"]
        cs = _canon(smiles)
        if cs is None:
            return json.dumps({"valid": False, "error": f"Invalid SMILES: {smiles}"})
        m = Chem.MolFromSmiles(cs)
        return json.dumps({
            "valid": True,
            "canonical_smiles": cs,
            "formula": rdMolDescriptors.CalcMolFormula(m),
            "mw": round(float(Descriptors.MolWt(m)), 2),
            "heavy_atoms": int(m.GetNumHeavyAtoms()),
            "rings": int(Descriptors.RingCount(m)),
            "in_stock": (cs in rt["stock"]) and (cs not in excluded),
            "is_excluded": cs in excluded,
        })

    def _tool_check_stock(self, smiles_list: list[str]) -> str:
        traj = self._require_domain("retrogen")
        rt = load_retrogen_runtime(self.retrogen_cache_dir)
        excluded = self._ep_state[traj.info["_ep_uid"]]["retro_excluded"]
        out = {}
        for s in (smiles_list or [])[:30]:
            cs = _canon(str(s))
            if cs is None:
                out[str(s)] = {"valid": False}
            else:
                out[str(s)] = {
                    "valid": True,
                    "canonical_smiles": cs,
                    "in_stock": (cs in rt["stock"]) and (cs not in excluded),
                    "is_excluded": cs in excluded,
                }
        return json.dumps(out)

    def _tool_search_disconnections(self, smiles: str, max_results: int = 6) -> str:
        traj = self._require_domain("retrogen")
        cap = int(traj.info.get("_retro_search_cap", 6))
        used = int(traj.info.get("_retro_searches_used", 0))
        if used >= cap:
            raise ToolCallRefused(
                f"search_disconnections disabled/exhausted (cap={cap}). Use validate_disconnection and check_stock."
            )
        traj.info["_retro_searches_used"] = used + 1
        res = self._retro_search_cuts(
            smiles,
            self._ep_state[traj.info["_ep_uid"]]["retro_excluded"],
            max_results=min(int(max_results or 6), 3 if traj.info["_retro_hide_stock"] else 6),
            hide_stock=bool(traj.info["_retro_hide_stock"]),
        )
        return json.dumps(res)[:3500]

    def _tool_validate_disconnection(
        self,
        target_smiles: str = "",
        reactant_smiles: list[str] | None = None,
        product_smiles: str = "",
        reactants: list[str] | None = None,
    ) -> str:
        traj = self._require_domain(("retrogen", "retro_curated"))
        psmi = product_smiles or target_smiles
        rsmis = [str(x) for x in (reactants if reactants is not None else (reactant_smiles or []))]
        if traj.info.get("domain") == "retro_curated":
            ok_v = self._curated_is_valid_step(psmi, rsmis)
            return json.dumps({"valid": ok_v, "product": _canon(psmi), "reactants": [_canon(x) for x in rsmis]})
        st = self._ep_state[traj.info["_ep_uid"]]
        res = self._retro_validate_step(
            psmi,
            rsmis,
            st["retro_excluded"],
            st["retro_task"].get("reference_steps") or [],
        )
        return json.dumps(res)

    def _curated_get_cuts(self, cs: str) -> list[dict[str, Any]]:
        from rdkit import Chem
        rt_c = load_retro_curated_runtime()
        with rt_c["lock"]:
            cached = rt_c["cut_cache"].get(cs)
            if cached is not None:
                return cached
        mp = Chem.MolFromSmiles(cs)
        if mp is None:
            return []
        cuts, seen = [], set()
        for _, freq, rxn in rt_c["templates"]:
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
        with rt_c["lock"]:
            rt_c["cut_cache"][cs] = cuts
        return cuts

    def _curated_is_valid_step(self, psmi: str, rsmis: list[str]) -> bool:
        rt_c = load_retro_curated_runtime()
        pc = _canon(psmi)
        rcs = [_canon(x) for x in rsmis]
        if not pc or not rcs or any(x is None for x in rcs) or pc in rcs:
            return False
        key = sorted(rcs)
        if key in rt_c["vis_rxns"].get(pc, []):
            return True
        return any(sorted(c["reactants"]) == key for c in self._curated_get_cuts(pc))

    def _tool_stock_retrieve(self, query: str, mode: str = "exact") -> str:
        traj = self._require_domain("retro_curated")
        rt_c = load_retro_curated_runtime()
        excluded = self._ep_state[traj.info["_ep_uid"]]["curated_excluded"]
        cs = _canon(str(query or ""))
        hit = bool(cs and cs in rt_c["stock"] and cs not in excluded)
        return json.dumps({"query": query, "mode": mode, "canonical_smiles": cs, "in_stock": hit})

    def _tool_reaction_precedent_search(self, product_smiles: str, limit: int = 5) -> str:
        self._require_domain("retro_curated")
        rt_c = load_retro_curated_runtime()
        cs = _canon(str(product_smiles or ""))
        lim = max(1, min(10, int(limit or 5)))
        if not cs:
            return json.dumps({"error": "invalid_smiles"})
        precs = [{"reactants": r, "source": "corpus"} for r in rt_c["vis_rxns"].get(cs, [])[:lim]]
        if len(precs) < lim:
            for c in self._curated_get_cuts(cs)[: lim - len(precs)]:
                precs.append({"reactants": c["reactants"], "template_freq": c["template_freq"], "source": "template"})
        return json.dumps({"product": cs, "precedents": precs})[:3500]

    def _tool_emit_routes(self, submission: dict[str, Any]) -> str:
        traj = self._require_domain("retro_curated")
        rt_c = load_retro_curated_runtime()
        st = self._ep_state[traj.info["_ep_uid"]]
        task = st["curated_task"]
        excluded = st["curated_excluded"]
        target = _canon(task["target_smiles"])
        max_depth = int(task.get("max_depth", 6))

        def _verify_tree(node: Any, depth: int = 0) -> tuple[bool, str]:
            if not isinstance(node, dict):
                return False, "schema_not_dict"
            smi = _canon(str(node.get("smiles", "")))
            if not smi:
                return False, "invalid_smiles"
            children = node.get("children") or []
            if not children:
                if smi in rt_c["stock"] and smi not in excluded:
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
            if not self._curated_is_valid_step(smi, prec_smis):
                return False, "invalid_reaction"
            for ch in precs:
                ok_c, reason_c = _verify_tree(ch, depth + 1)
                if not ok_c:
                    return False, reason_c
            return True, "ok"

        passed, reason = False, "schema_error"
        try:
            sub = json.loads(submission) if isinstance(submission, str) else submission
            routes = sub.get("routes") if isinstance(sub, dict) else None
            if not isinstance(routes, list) or not routes:
                reason = "schema_empty_routes"
            else:
                last_err = "schema_error"
                for rt_tree in routes:
                    if not isinstance(rt_tree, dict) or _canon(str(rt_tree.get("smiles", ""))) != target:
                        last_err = "root_mismatch"
                        continue
                    ok_t, err_t = _verify_tree(rt_tree, 0)
                    if ok_t:
                        passed, reason = True, "all_checks_passed"
                        break
                    last_err = err_t
                if not passed:
                    reason = last_err
        except Exception as exc:
            reason = f"parse_error:{type(exc).__name__}"

        traj.info["final_response"] = json.dumps(submission)[:1000] if not isinstance(submission, str) else submission[:1000]
        traj.info["submitted_via_tool"] = True
        traj.info["terminal_called"] = True
        traj.info["verified_pass"] = bool(passed)
        traj.info["grade_detail"] = reason
        return f"Routes recorded. verified={passed} ({reason})"

    def _tool_emit_route(self, route_json: str) -> str:
        traj = self._require_domain("retrogen")
        rt = load_retrogen_runtime(self.retrogen_cache_dir)
        st = self._ep_state[traj.info["_ep_uid"]]
        task = st["retro_task"]
        excluded = st["retro_excluded"]
        family = traj.info["family"]
        target = task["target_smiles"]
        ref_steps = task.get("reference_steps") or []

        passed = False
        reason = "invalid_json"
        try:
            parsed = json.loads(route_json) if isinstance(route_json, str) else route_json
            steps = parsed.get("steps") if isinstance(parsed, dict) else parsed
            if isinstance(steps, list) and steps:
                prod_to_step = {}
                ok_steps = True
                for st in steps:
                    if not isinstance(st, dict):
                        ok_steps, reason = False, "malformed_step"
                        break
                    v = self._retro_validate_step(st.get("product", ""), st.get("reactants") or [], excluded, ref_steps)
                    if not v["valid"]:
                        ok_steps, reason = False, "invalid_cut"
                        break
                    if v["excluded_reactants_used"]:
                        ok_steps, reason = False, "used_excluded_stock"
                        break
                    prod_to_step[v["product"]] = v
                if ok_steps and target not in prod_to_step:
                    ok_steps, reason = False, "target_not_produced"
                if ok_steps:
                    visited: set[str] = set()
                    aes: list[float] = []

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
                        if mol_smi in excluded:
                            return "excluded_leaf"
                        if mol_smi not in rt["stock"]:
                            return "non_stock_leaf"
                        return None

                    err = dfs(target)
                    if err:
                        reason = err
                    elif family in ("retro_green_constrained", "retro_green_multi_excl_hard"):
                        min_ae = float(task.get("min_atom_economy", 0.0))
                        mean_ae = sum(aes) / max(1, len(aes))
                        if mean_ae < min_ae:
                            reason = f"ae_low({mean_ae:.1f}<{min_ae:.1f})"
                        else:
                            passed, reason = True, "all_checks_passed"
                    elif family in ("retro_reagent_partner", "retro_partner_blind_hard"):
                        given = task.get("given_reactant")
                        if given and given not in prod_to_step[target]["reactants"]:
                            reason = "missing_given_reactant"
                        else:
                            passed, reason = True, "all_checks_passed"
                    elif family == "retro_convergent_depth":
                        def _dag_depth(mol_smi: str) -> int:
                            if mol_smi not in prod_to_step:
                                return 0
                            return 1 + max((_dag_depth(r) for r in prod_to_step[mol_smi]["reactants"]), default=0)

                        lls = _dag_depth(target)
                        n_st = len(prod_to_step)
                        if n_st < 3:
                            reason = f"too_few_steps({n_st}<3)"
                        elif lls > 2:
                            reason = f"not_convergent(lls={lls}>2)"
                        else:
                            passed, reason = True, "all_checks_passed"
                    else:
                        passed, reason = True, "all_checks_passed"
        except Exception as exc:
            reason = f"parse_err:{exc}"

        traj.info["final_response"] = str(route_json)[:2000]
        traj.info["submitted_via_tool"] = True
        traj.info["terminal_called"] = True
        traj.info["verified_pass"] = passed
        traj.info["grade_detail"] = reason
        return "Route recorded."


def register_bio_chem_environment() -> None:
    register_environment("bio_chem", lambda env_config: BioChemEnvironment(**env_config), override=True)


# Register immediately on module import so Halo's Ray actors & training scripts see `bio_chem`.
register_bio_chem_environment()
