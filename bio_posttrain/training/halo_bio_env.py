#!/usr/bin/env python3
"""Native Halo 1.3.0 Multi-Domain Bio-Chem Online Environmental GRPO Environment.

Supports 3 fully deterministic, CPU-verifiable scientific domains inside Halo's Ray rollout pool:
  1. BioLab   (`run_shell`, `submit_answer`)
  2. MolBio   (`run_python`, `evaluate_design`, `submit_design`)
  3. RetroGen (`inspect_molecule`, `check_stock`, `search_disconnections`,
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

REPO_ROOT = Path(__file__).resolve().parents[2]
BIOLAB_DIR = REPO_ROOT / "bio_posttrain" / "envs" / "biolab"
MOLBIO_DIR = REPO_ROOT / "bio_posttrain" / "envs" / "molbio"
RETROGEN_DIR = REPO_ROOT / "bio_posttrain" / "envs" / "retrogen"

SYSTEM_PROMPT = (
    "You are an expert computational biologist, molecular bioengineer, and synthetic organic chemist. "
    "Follow the exact tool workflow for each task:\n"
    "- Bioinformatics / multi-omics workspaces: inspect files and run Python/R/bash via `run_shell`, "
    "then call `submit_answer` with ONLY the concise final answer.\n"
    "- Molecular / synthetic biology design: read `task_data.json` via `run_python`, test candidates "
    "with `evaluate_design` (budget 4), then call `submit_design` with your best `design_json`.\n"
    "- Retrosynthesis planning: use `inspect_molecule`, `check_stock`, `search_disconnections`, "
    "and `validate_disconnection`, then call `emit_route` with your complete `route_json`.\n"
    "Always finish by calling the task's submission tool (`submit_answer`, `submit_design`, or `emit_route`) "
    "before running out of turns. Never guess or fabricate tool outputs."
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
_RETRO_CACHE: dict[str, Any] = {}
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
    ]
    for mod_name, attr_name in modules:
        try:
            mod = importlib.import_module(mod_name)
            reg.update(getattr(mod, attr_name))
        except Exception:
            continue
    _BIOLAB_REGISTRY = reg
    return reg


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
        rt = {
            "stock": stock,
            "templates": templates,
            "pools": pools,
            "cut_cache": {},
            "lock": threading.Lock(),
        }
        _RETRO_CACHE[cache_dir] = rt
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


def _run_subprocess_cmd(cmd: list[str], cwd: Path, timeout_sec: int = 25) -> str:
    env = os.environ.copy()
    env["TMPDIR"] = str(cwd / ".tmp")
    (cwd / ".tmp").mkdir(exist_ok=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        out = f"exit_code={proc.returncode}\n"
        if stdout:
            out += f"stdout:\n{stdout[:4000]}\n"
        if stderr:
            out += f"stderr:\n{stderr[:1500]}\n"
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
    SHAPING_COMPONENTS = ("tool_shaping", "submission_shaping")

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
        # --- BioLab tools ---
        reg.register(NativeTool(
            name="run_shell",
            description="Execute a bash command inside the BioLab task working directory. Returns exit_code, stdout, stderr.",
            parameters=[ToolParameter(name="command", type="string", description="Bash command to execute.")],
            handler=self._tool_run_shell,
        ))
        reg.register(NativeTool(
            name="submit_answer",
            description="Submit the final concise answer for a BioLab task and finish the episode.",
            parameters=[ToolParameter(name="answer", type="string", description="Concise final answer only.")],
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
            description="Validate a single retrosynthetic disconnection (product -> reactants) and check atom economy / stock.",
            parameters=[
                ToolParameter(name="target_smiles", type="string", description="Product SMILES."),
                ToolParameter(name="reactant_smiles", type="array", description="List of reactant SMILES."),
            ],
            input_schema={
                "type": "object",
                "properties": {
                    "target_smiles": {"type": "string", "description": "Product SMILES."},
                    "reactant_smiles": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of reactant SMILES.",
                    },
                },
                "required": ["target_smiles", "reactant_smiles"],
            },
            handler=self._tool_validate_disconnection,
        ))
        reg.register(NativeTool(
            name="emit_route",
            description="Submit the final complete retrosynthetic route JSON (list of {product, reactants} steps) and finish.",
            parameters=[ToolParameter(name="route_json", type="string", description="JSON string of the route steps list.")],
            handler=self._tool_emit_route,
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

        if domain == "biolab":
            seed = int(spec["seed"])
            reg = load_biolab_registry()
            if family not in reg:
                raise ValueError(f"Unknown BioLab family: {family}")
            wdir = Path(tempfile.mkdtemp(prefix=f"halo_biolab_{family}_"))
            meta = reg[family](seed=seed, difficulty=difficulty, out_dir=wdir)
            traj.info["_workdir"] = str(wdir)
            traj.info["_ideal"] = str(meta["ideal"])
            traj.info["_eval_mode"] = str(meta.get("eval_mode", "str_verifier"))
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
            else:
                task = mc._build_task(family, difficulty, seed)
                eval_fn = mc._evaluate_molbio_design

            wdir = Path(tempfile.mkdtemp(prefix=f"halo_molbio_{family}_"))
            inspect_payload = {k: v for k, v in task.items() if k != "prompt"}
            if family == "codon_optimization_cloning":
                inspect_payload["ecoli_codon_weights"] = mc.ECOLI_CODON_WEIGHTS
                inspect_payload["restriction_sites"] = {k: mc.RESTRICTION_SITES[k] for k in task["forbidden_enzymes"]}
            (wdir / "task_data.json").write_text(json.dumps(inspect_payload, indent=2), encoding="utf-8")
            traj.info["_workdir"] = str(wdir)
            traj.info["_molbio_evals_used"] = 0
            self._ep_state[traj.info["_ep_uid"]] = {"molbio_task": task, "molbio_eval_fn": eval_fn}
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
            traj.info["_retro_search_cap"] = 0 if (family == "retro_partner_blind_hard" and difficulty >= 3) else 6
            traj.info["_retro_searches_used"] = 0
            traj.info["_retro_hide_stock"] = family in ("retro_partner_blind_hard", "retro_green_multi_excl_hard", "retro_curriculum_3step_hard")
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
        """Plain prose without a tool call does NOT count as a submission: nudge within max_turns."""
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

    def _require_domain(self, expected: str) -> Trajectory:
        traj = self.active_trajectory()
        if traj is None:
            raise RuntimeError("Tool called outside active episode")
        dom = traj.info.get("domain")
        if dom != expected:
            raise ToolCallRefused(
                f"Tool belongs to domain '{expected}', but this task is '{dom}'. "
                f"Use only the tools specified in the prompt."
            )
        return traj

    # --- BioLab ---
    def _tool_run_shell(self, command: str) -> str:
        traj = self._require_domain("biolab")
        wdir = Path(traj.info["_workdir"])
        return _run_subprocess_cmd(["bash", "-lc", str(command)], cwd=wdir, timeout_sec=self.cmd_timeout)

    def _tool_submit_answer(self, answer: str) -> str:
        traj = self._require_domain("biolab")
        pred = str(answer).strip()
        passed, detail = grade_biolab_deterministic(pred, traj.info["_ideal"], traj.info["_eval_mode"])
        traj.info["final_response"] = pred
        traj.info["submitted_via_tool"] = True
        traj.info["terminal_called"] = True
        traj.info["verified_pass"] = bool(passed)
        traj.info["grade_detail"] = detail
        return "Answer recorded."

    # --- MolBio ---
    def _tool_run_python(self, code: str) -> str:
        traj = self._require_domain("molbio")
        wdir = Path(traj.info["_workdir"])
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

    def _tool_validate_disconnection(self, target_smiles: str, reactant_smiles: list[str]) -> str:
        traj = self._require_domain("retrogen")
        st = self._ep_state[traj.info["_ep_uid"]]
        res = self._retro_validate_step(
            target_smiles,
            [str(x) for x in (reactant_smiles or [])],
            st["retro_excluded"],
            st["retro_task"].get("reference_steps") or [],
        )
        return json.dumps(res)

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
