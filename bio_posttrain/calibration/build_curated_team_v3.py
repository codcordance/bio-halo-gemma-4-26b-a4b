#!/usr/bin/env python3
"""Build and independently audit the unified 3-teammate `curated_v3` post-training release.

Combines verified calibration tasks, clean on-policy Gemma 4 SFT traces, Nebius DeepSeek-V4-Pro
teacher traces, audited RetroEnv chemist SFT traces, and Halo 1.3.0 Offline-GRPO pass@8 groups
across all 4 biological/chemical domains from all 3 teammates:
  - Remy (`curated_v2/` + raw BioLab/MolBio trajectories): BioLab-Broad + MolBio-Design v3-v6
  - Ludo (`runs/ludo/MASTER_RELEASE_LUDO/`): Hardened RetroGen (`task_idx 120..179`)
  - Brad (`runs/brad/`): Recalibrated ChemOpt v3 (`lead_idx 50..99`, 3 Oracle-B-validated families)
  - Baseline (`MASTER_RELEASE/`): Audited 4-domain baseline + RetroEnv-SFT (`1,300` rows)

Enforces strict competition hygiene:
  1. Zero held-out leakage (`seed < 90000`, `lead_idx < 150`, `task_idx < 180`, no `eval_only`).
  2. Strict exclusion of Brad's `harvest` and `marginal` tags (contained 16 held-out lead rows)
     and strict exclusion of Brad's 3 Oracle-B-unreliable ChemOpt families (`cns_bbb_safety`,
     `cns_herg_bbb`, `pareto_tri_admet`) from balanced RL and Brad SFT/GRPO pools.
  3. Zero consecutive double-`user` turns, zero `FINAL TURN` nudges in SFT, zero `EOFError`/
     `SyntaxError` tool outputs in SFT, and zero API/runtime error rollouts.
  4. 100% Arrow-safe OpenAI wire-form schema (`tool_calls[].function.arguments` as JSON object
     strings and `tools` as JSON array strings) so `datasets.load_dataset("json")` never creates
     null-padded cross-domain struct unions.
  5. Live Jinja rendering verification against `jinja-templates/gemma4/gemma4-reasoning-effort.jinja`,
     including Halo's Offline-GRPO prefix invariant `render(prompt + comp).startswith(render(prompt))`.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import glob
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

import importlib.util
from jinja2 import Environment

REPO_ROOT = Path(__file__).resolve().parents[2]
_conv_spec = importlib.util.spec_from_file_location("halo_conversation", REPO_ROOT / "halo" / "data" / "conversation.py")
assert _conv_spec and _conv_spec.loader
_conv_mod = importlib.util.module_from_spec(_conv_spec)
_conv_spec.loader.exec_module(_conv_mod)
parse_tool_call_arguments = _conv_mod.parse_tool_call_arguments
resolve_json_value = _conv_mod.resolve_json_value

# --- Input paths ---
REMY_V2_DIR = Path("/home/remy/bio_calib_runs/remy/curated_v2")
LUDO_DIR = Path("/tmp/ludo_audit/runs/ludo/MASTER_RELEASE_LUDO")
BRAD_DIR = Path("/tmp/brad_audit/runs/brad")
BASELINE_DIR = Path(
    "/home/remy/.gemini/antigravity-cli/brain/a8e22915-f260-477c-a319-f77a5d8a2003/scratch/bio_rl_factory/MASTER_RELEASE"
)
OUT_DIR = Path("/home/remy/bio_calib_runs/remy/curated_v3")
JINJA_TEMPLATE_PATH = REPO_ROOT / "jinja-templates" / "gemma4" / "gemma4-reasoning-effort.jinja"

# --- Strict exclusion rules ---
HELD_OUT_SEED_MIN = 90000
HELD_OUT_LEAD_MIN = 150
HELD_OUT_TASK_MIN = 180

BRAD_SAFE_TAGS = ("d4", "h4", "pilot", "screen", "t1", "t2", "t3", "turns8")
BRAD_VALIDATED_FAMILIES = frozenset(
    {
        "detox_ames_cyp3a4",
        "leadopt_herg_sol",
        "metab_shield_scaffoldhop",
    }
)
BRAD_EXCLUDED_FAMILIES = frozenset(
    {
        "cns_bbb_safety",
        "cns_herg_bbb",
        "pareto_tri_admet",
    }
)

_SEED_RE = re.compile(r"(?:_s|seed[_=])(\d+)")
_LEAD_RE = re.compile(r"(?:lead[_-]?|_l)(\d+)")
_TASK_RE = re.compile(r"_(\d{3,5})_d\d")
_SECRET_RE = re.compile(
    r"(?:sk-or-v1-[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{20,}|ak-[A-Za-z0-9]{16,}|as-[A-Za-z0-9]{16,}|wc-[A-Za-z0-9_-]{16,}|v1\.Cm[A-Za-z0-9_-]{16,})"
)

# --- Domain canonicalization ---
def canonical_domain(suite: str, family: str = "") -> str:
    s = (suite or "").lower()
    f = (family or "").lower()
    if (
        "biolab" in s
        or "bix_skill" in s
        or f.startswith(("capsule_", "open_bix_", "remy_v5_", "remy_v6_", "remy_v7_"))
        or f
        in (
            "rnaseq_de_enrichment",
            "genomic_intervals_gff",
            "fastq_wgs_qc",
            "clinical_survival_reg",
            "phylo_tree_stats",
            "vcf_cohort_variants",
        )
    ):
        return "biolab"
    if "molbio" in s or any(
        k in f for k in ("gibson", "primer", "pcr", "codon", "crispr", "sirna", "amp_peptide", "golden_gate")
    ):
        return "molbio"
    if "retro" in s or f.startswith("retro_"):
        return "retrogen"
    if "chemopt" in s or "metabo" in s or f in BRAD_VALIDATED_FAMILIES or f in BRAD_EXCLUDED_FAMILIES:
        return "chemopt"
    return "other"


def extract_lead_idx(row: dict[str, Any]) -> int | None:
    val = row.get("lead_idx")
    if isinstance(val, int):
        return val
    tid = str(row.get("task_id") or "")
    m = _LEAD_RE.search(tid.lower())
    return int(m.group(1)) if m else None


def extract_task_idx(row: dict[str, Any]) -> int | None:
    val = row.get("task_idx")
    if isinstance(val, int):
        return val
    tid = str(row.get("task_id") or "")
    m = _TASK_RE.search(tid)
    return int(m.group(1)) if m else None


def extract_seed(row: dict[str, Any]) -> int | None:
    val = row.get("seed")
    if isinstance(val, int):
        return val
    tid = str(row.get("task_id") or "")
    m = _SEED_RE.search(tid)
    return int(m.group(1)) if m else None


def is_held_out(row: dict[str, Any]) -> bool:
    tid = str(row.get("task_id") or "")
    if "eval_only" in tid.lower():
        return True
    dom = canonical_domain(str(row.get("env_suite") or ""), str(row.get("family") or ""))
    seed = extract_seed(row)
    if seed is not None and seed >= HELD_OUT_SEED_MIN:
        return True
    if dom == "chemopt":
        li = extract_lead_idx(row)
        if li is not None and li >= HELD_OUT_LEAD_MIN:
            return True
    if dom == "retrogen":
        ti = extract_task_idx(row)
        if ti is not None and ti >= HELD_OUT_TASK_MIN:
            return True
    return False


def has_double_user(messages: list[dict[str, Any]]) -> bool:
    prev_role = None
    for m in messages:
        role = m.get("role")
        if role == "user" and prev_role == "user":
            return True
        prev_role = role
    return False


def has_final_turn_nudge(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        if m.get("role") == "user":
            txt = str(m.get("content") or "")
            if "final turn" in txt.lower():
                return True
    return False


def count_mid_user_nudges(messages: list[dict[str, Any]]) -> int:
    return sum(1 for i, m in enumerate(messages) if i >= 2 and m.get("role") == "user")


def has_tool_syntax_or_eof_error(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        if m.get("role") == "tool":
            txt = str(m.get("content") or "")
            if "SyntaxError:" in txt or "EOFError:" in txt or "unexpected EOF while parsing" in txt:
                return True
    return False


def canonicalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Normalize conversation turns to strict Arrow-safe OpenAI wire form."""
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    out: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            return None
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            return None
        content = m.get("content")
        if content is None:
            content_str = ""
        elif isinstance(content, str):
            content_str = content
        else:
            content_str = json.dumps(content, ensure_ascii=False)

        clean_msg: dict[str, Any] = {
            "role": role,
            "content": content_str,
            "reasoning_content": None,
            "tool_calls": None,
            "tool_call_id": None,
            "name": None,
        }

        if role == "assistant":
            rc = m.get("reasoning_content") or m.get("reasoning")
            if isinstance(rc, str) and rc:
                clean_msg["reasoning_content"] = rc
            tcs = m.get("tool_calls")
            if isinstance(tcs, list) and tcs:
                clean_tcs = []
                for idx, tc in enumerate(tcs):
                    if not isinstance(tc, dict):
                        return None
                    fn = tc.get("function")
                    if not isinstance(fn, dict):
                        return None
                    fname = fn.get("name")
                    if not isinstance(fname, str) or not fname.strip():
                        return None
                    args = fn.get("arguments")
                    if isinstance(args, dict):
                        args_obj = args
                    elif isinstance(args, str):
                        try:
                            args_obj = json.loads(args) if args.strip() else {}
                        except json.JSONDecodeError:
                            return None
                    elif args is None:
                        args_obj = {}
                    else:
                        return None
                    if not isinstance(args_obj, dict):
                        return None
                    clean_tcs.append(
                        {
                            "id": str(tc.get("id") or f"call_{idx}"),
                            "type": "function",
                            "function": {
                                "name": fname,
                                "arguments": json.dumps(args_obj, ensure_ascii=False, sort_keys=True),
                            },
                        }
                    )
                clean_msg["tool_calls"] = clean_tcs
        elif role == "tool":
            if m.get("tool_call_id") is not None:
                clean_msg["tool_call_id"] = str(m["tool_call_id"])
            if m.get("name") is not None:
                clean_msg["name"] = str(m["name"])
        out.append(clean_msg)
    return out


def canonicalize_tools(tools: Any) -> str:
    """Serialize `tools` to a clean JSON string so PyArrow never pads heterogeneous parameter dicts."""
    if isinstance(tools, str):
        parsed = resolve_json_value(tools)
        if isinstance(parsed, list):
            return json.dumps(parsed, ensure_ascii=False)
        return "[]"
    if isinstance(tools, list):
        return json.dumps(tools, ensure_ascii=False)
    return "[]"


def conversation_hash(messages: list[dict[str, Any]]) -> str:
    blob = json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:24]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 1. Calibrated Tasks & Balanced RL Pool (all 4 domains, 3 teammates)
# ---------------------------------------------------------------------------
def build_calibrated_and_rl_pools() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    stats: Counter[str] = Counter()

    def add_task(row: dict[str, Any], contributor: str) -> None:
        if is_held_out(row):
            stats["calib_excluded_heldout"] += 1
            return
        suite = str(row.get("env_suite") or "")
        fam = str(row.get("family") or "")
        dom = canonical_domain(suite, fam)
        tid = str(row.get("task_id") or "")
        if not tid:
            return
        n_roll = int(row.get("n_rollouts") or 8)
        n_pass = int(row.get("n_pass") if row.get("n_pass") is not None else round(float(row.get("pass_rate") or 0) * n_roll))
        pr = float(row.get("pass_rate") if row.get("pass_rate") is not None else (n_pass / max(1, n_roll)))
        in_band = 0.25 <= pr <= 0.75 and 2 <= n_pass <= 6 if n_roll == 8 else (0.25 <= pr <= 0.75)
        in_core = 0.375 <= pr <= 0.625 and 3 <= n_pass <= 5 if n_roll == 8 else (0.375 <= pr <= 0.625)

        rec: dict[str, Any] = {
            "task_id": tid,
            "domain": dom,
            "env_suite": suite,
            "family": fam,
            "difficulty": row.get("difficulty"),
            "contributor": contributor,
            "seed": extract_seed(row),
            "task_idx": extract_task_idx(row),
            "lead_idx": extract_lead_idx(row),
            "n_pass": n_pass,
            "n_rollouts": n_roll,
            "pass_rate": round(pr, 4),
            "in_band_2_6": bool(in_band),
            "in_core_3_5": bool(in_core),
            "oracle_b_agree_rate": row.get("oracle_b_agree_rate"),
            "target_smiles": row.get("target_smiles"),
            "lead_smiles": row.get("lead_smiles"),
            "provider": row.get("provider"),
            "halo_template_verified": bool(row.get("halo_template_verified", contributor in ("remy", "ludo", "brad"))),
            "system_prompt": row.get("system_prompt"),
            "user_prompt": row.get("user_prompt"),
        }
        key = (dom, tid)
        # Prefer newer teammate-recalibrated entries over baseline if duplicate task_id
        priority = {"baseline": 0, "remy": 1, "ludo": 2, "brad": 3}
        if key not in by_key or priority[contributor] >= priority[by_key[key]["contributor"]]:
            by_key[key] = rec

    # A. Remy v2 (includes baseline + Remy BioLab/MolBio expansion)
    for r in read_jsonl(REMY_V2_DIR / "ALL_CALIBRATED_TASKS_MASTER_V2.jsonl"):
        c = "baseline" if str(r.get("cohort") or "") == "baseline_v1_v4" else "remy"
        add_task(r, c)

    # B. Ludo RetroGen hardened calibration (428 tasks, task_idx 120..179)
    for r in read_jsonl(LUDO_DIR / "CALIBRATED_ALL_GEMMA4_ENVS.jsonl"):
        add_task(r, "ludo")

    # C. Brad ChemOpt v3 recalibrated tasks (133 tasks, lead_idx 50..99, 3 validated families)
    for r in read_jsonl(BRAD_DIR / "calibrated" / "brad_chemopt_calibrated.jsonl"):
        li = extract_lead_idx(r)
        if li is None or not (50 <= li <= 99):
            stats["brad_calib_out_of_range"] += 1
            continue
        if str(r.get("family") or "") not in BRAD_VALIDATED_FAMILIES:
            stats["brad_calib_excluded_family"] += 1
            continue
        add_task(r, "brad")

    all_tasks = sorted(by_key.values(), key=lambda x: (x["domain"], x["family"], str(x["difficulty"]), x["task_id"]))

    # Build Balanced 4-Domain RL Pool (strictly 2/8-6/8 band, family-capped, deduplicated, Oracle-B clean)
    # 1. BioLab: start from Remy's balanced v2 BioLab tasks (already capped <=50/fam, capsule_10x_scrna_mt <=15)
    v2_bal = read_jsonl(REMY_V2_DIR / "BALANCED_RL_POOL_V2.jsonl")
    rl_pool: list[dict[str, Any]] = []
    seen_rl_ids: set[tuple[str, str]] = set()

    def push_rl(rec: dict[str, Any]) -> None:
        k = (rec["domain"], rec["task_id"])
        if k in seen_rl_ids:
            return
        seen_rl_ids.add(k)
        rl_pool.append(rec)

    # BioLab & MolBio from curated_v2 balanced pool (strictly audited & capped)
    v2_lookup = {(canonical_domain(str(r.get("env_suite") or ""), str(r.get("family") or "")), r["task_id"]): r for r in all_tasks}
    for r in v2_bal:
        dom = canonical_domain(str(r.get("env_suite") or ""), str(r.get("family") or ""))
        if dom in ("biolab", "molbio"):
            rec = v2_lookup.get((dom, r["task_id"]))
            if rec and rec["in_band_2_6"]:
                push_rl(rec)

    # RetroGen: combine baseline + Ludo in-band tasks, deduplicated by (family, target_smiles), capped <=45/fam
    retro_cands = [t for t in all_tasks if t["domain"] == "retrogen" and t["in_band_2_6"]]
    # Prefer core (3-5/8) and Ludo hardened tasks first
    retro_cands.sort(key=lambda x: (not x["in_core_3_5"], x["contributor"] != "ludo", abs(x["pass_rate"] - 0.5), x["task_id"]))
    retro_seen_smiles: set[tuple[str, str]] = set()
    retro_fam_cnt: Counter[str] = Counter()
    for t in retro_cands:
        fam = t["family"]
        if retro_fam_cnt[fam] >= 45:
            continue
        smi = str(t.get("target_smiles") or "").strip()
        if smi:
            sk = (fam, smi)
            if sk in retro_seen_smiles:
                stats["retro_rl_dedup_smiles"] += 1
                continue
            retro_seen_smiles.add(sk)
        retro_fam_cnt[fam] += 1
        push_rl(t)

    # ChemOpt: strictly Brad's 3 Oracle-B-validated families! Prefer Brad v3 (lead_idx 50..99, oracle_b >= 0.5),
    # deduplicated by (family, lead_idx), capped <=55/fam so ChemOpt gets a strong ~125-task share.
    chem_cands = [
        t
        for t in all_tasks
        if t["domain"] == "chemopt"
        and t["in_band_2_6"]
        and t["family"] in BRAD_VALIDATED_FAMILIES
    ]
    chem_cands.sort(
        key=lambda x: (
            x["contributor"] != "brad",
            not x["in_core_3_5"],
            -(float(x.get("oracle_b_agree_rate") or 0.0)),
            abs(x["pass_rate"] - 0.5),
            x["task_id"],
        )
    )
    chem_seen_lead: set[tuple[str, int]] = set()
    chem_fam_cnt: Counter[str] = Counter()
    for t in chem_cands:
        fam = t["family"]
        if chem_fam_cnt[fam] >= 55:
            continue
        if t["contributor"] == "brad":
            ob = t.get("oracle_b_agree_rate")
            if ob is not None and float(ob) < 0.5:
                stats["chem_rl_low_oracle_b"] += 1
                continue
        li = t.get("lead_idx")
        if li is not None:
            lk = (fam, int(li))
            if lk in chem_seen_lead:
                stats["chem_rl_dedup_lead"] += 1
                continue
            chem_seen_lead.add(lk)
        chem_fam_cnt[fam] += 1
        push_rl(t)

    rl_pool.sort(key=lambda x: (x["domain"], x["family"], str(x["difficulty"]), x["task_id"]))
    return all_tasks, rl_pool, dict(stats)


# ---------------------------------------------------------------------------
# 2. Clean SFT Datasets (On-Policy Gemma 4 + Teacher Nebius + Combined Kickstart)
# ---------------------------------------------------------------------------
def build_sft_datasets() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    stats: Counter[str] = Counter()
    onpolicy_cands: list[tuple[int, dict[str, Any]]] = []
    seen_hashes: set[str] = set()

    def try_add_sft(
        row: dict[str, Any],
        target_list: list[tuple[int, dict[str, Any]]],
        contributor: str,
        source_tag: str,
        *,
        strict_brad: bool = False,
    ) -> None:
        if is_held_out(row):
            stats[f"{source_tag}_excluded_heldout"] += 1
            return
        suite = str(row.get("env_suite") or "")
        fam = str(row.get("family") or "")
        dom = canonical_domain(suite, fam)

        if strict_brad:
            li = extract_lead_idx(row)
            if li is None or not (50 <= li <= 99):
                stats["brad_sft_out_of_range"] += 1
                return
            if fam not in BRAD_VALIDATED_FAMILIES:
                stats["brad_sft_excluded_family"] += 1
                return
            if row.get("oracle_b_agrees") is False:
                stats["brad_sft_oracle_b_disagree"] += 1
                return
        elif dom == "chemopt" and fam in BRAD_EXCLUDED_FAMILIES:
            # Drop unreliable ChemOpt families from v2/baseline SFT as well? Keep baseline only if validated
            stats["baseline_chemopt_excluded_unreliable_fam"] += 1
            return

        raw_msgs = row.get("prompt") or row.get("messages")
        msgs = canonicalize_messages(raw_msgs)
        if msgs is None:
            stats[f"{source_tag}_malformed"] += 1
            return
        if has_double_user(msgs):
            stats[f"{source_tag}_double_user"] += 1
            return
        if has_final_turn_nudge(msgs):
            stats[f"{source_tag}_final_turn_nudge"] += 1
            return
        if has_tool_syntax_or_eof_error(msgs):
            stats[f"{source_tag}_syntax_eof_err"] += 1
            return

        h = conversation_hash(msgs)
        if h in seen_hashes:
            stats[f"{source_tag}_dedup"] += 1
            return
        seen_hashes.add(h)

        mid_nudges = count_mid_user_nudges(msgs)
        clean_row = {
            "task_id": str(row.get("task_id") or ""),
            "domain": dom,
            "env_suite": suite,
            "family": fam,
            "difficulty": row.get("difficulty"),
            "contributor": contributor,
            "source_bucket": source_tag,
            "model": str(row.get("model") or ""),
            "reward": float(row.get("reward") if row.get("reward") is not None else 1.0),
            "turns": int(row.get("turns") or sum(1 for m in msgs if m["role"] == "assistant")),
            "prompt": msgs,
            "tools": canonicalize_tools(row.get("tools")),
        }
        # Priority key: 0 = zero mid-user nudges (cleanest), 1 = standard continuation nudge
        target_list.append((mid_nudges, clean_row))

    # A. Remy v2 clean on-policy Gemma 4 SFT (BioLab + MolBio + baseline RetroGen/ChemOpt)
    for r in read_jsonl(REMY_V2_DIR / "CLEAN_ONPOLICY_GEMMA4_SFT_V2.jsonl"):
        c = "baseline" if str(r.get("cohort") or "") == "baseline_v1_v4" else "remy"
        try_add_sft(r, onpolicy_cands, c, "onpolicy_v2")

    # B. Ludo RetroGen clean on-policy Gemma 4 SFT
    for r in read_jsonl(LUDO_DIR / "MASTER_ONPOLICY_GEMMA4_SFT.jsonl"):
        try_add_sft(r, onpolicy_cands, "ludo", "onpolicy_ludo")

    # C. Brad ChemOpt clean on-policy Gemma 4 SFT (ONLY safe tags, strictly excluding harvest & marginal!)
    for tag in BRAD_SAFE_TAGS:
        p = BRAD_DIR / "sft" / f"chemopt_brad_chemopt_{tag}_winning_sft.jsonl"
        if p.is_file():
            for r in read_jsonl(p):
                try_add_sft(r, onpolicy_cands, "brad", "onpolicy_brad", strict_brad=True)

    # Apply balanced per-family caps on on-policy SFT (prioritizing 0-nudge traces first)
    # Caps: BioLab <=220/fam, MolBio <=220/fam, RetroGen <=250/fam, ChemOpt <=300/fam
    DOMAIN_FAM_CAP = {"biolab": 220, "molbio": 220, "retrogen": 250, "chemopt": 300, "other": 100}
    onpolicy_cands.sort(key=lambda x: (x[0], -x[1]["reward"], x[1]["domain"], x[1]["family"], x[1]["task_id"]))
    fam_kept: Counter[tuple[str, str]] = Counter()
    clean_onpolicy: list[dict[str, Any]] = []
    for mid_n, row in onpolicy_cands:
        k = (row["domain"], row["family"])
        if fam_kept[k] >= DOMAIN_FAM_CAP[row["domain"]]:
            stats["onpolicy_capped"] += 1
            continue
        fam_kept[k] += 1
        clean_onpolicy.append(row)

    # D. Teacher Nebius DeepSeek-V4-Pro SFT (Remy v2 + Ludo)
    teacher_cands: list[tuple[int, dict[str, Any]]] = []
    for r in read_jsonl(REMY_V2_DIR / "COMBINED_TEACHER_NEBIUS_SFT_V2.jsonl"):
        try_add_sft(r, teacher_cands, "remy_baseline", "teacher_nebius")
    for r in read_jsonl(LUDO_DIR / "MASTER_TEACHER_NEBIUS_SFT.jsonl"):
        try_add_sft(r, teacher_cands, "ludo", "teacher_nebius")
    teacher_cands.sort(key=lambda x: (x[0], x[1]["domain"], x[1]["family"], x[1]["task_id"]))
    clean_teacher = [r for _, r in teacher_cands]

    # E. Audited RetroEnv-SFT chemist traces (1,300 rows from MASTER_RELEASE)
    retroenv_cands: list[tuple[int, dict[str, Any]]] = []
    for r in read_jsonl(BASELINE_DIR / "MASTER_RETROENV_CHEMIST_SFT.jsonl"):
        r_copy = dict(r)
        r_copy.setdefault("family", "retroenv_sft")
        r_copy.setdefault("model", "retroenv_verified_chemist")
        try_add_sft(r_copy, retroenv_cands, "baseline", "retroenv_sft")
    clean_retroenv = [r for _, r in retroenv_cands]

    combined_kickstart = clean_onpolicy + clean_teacher + clean_retroenv
    return clean_onpolicy, clean_teacher, combined_kickstart, dict(stats)


# ---------------------------------------------------------------------------
# 3. Halo 1.3.0 Offline-GRPO Dataset (4 domains, 3 teammates, pass@8 groups)
# ---------------------------------------------------------------------------
def build_offline_grpo_dataset() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    stats: Counter[str] = Counter()
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seen_rollout_hash: set[str] = set()

    # Collect trajectory sources across all 3 teammates + baseline
    sources: list[tuple[str, Path, bool]] = []
    # 1. Remy BioLab & MolBio raw Gemma 4 calibration runs (exclude nebius teacher files!)
    for p in sorted(glob.glob(str(REPO_ROOT / "bio_posttrain/envs/biolab/runs/*_trajectories.jsonl"))):
        if "nebius_teacher" not in Path(p).name:
            sources.append(("remy", Path(p), False))
    for p in sorted(glob.glob(str(REPO_ROOT / "bio_posttrain/envs/molbio/runs/*_trajectories.jsonl"))):
        if "nebius_teacher" not in Path(p).name:
            sources.append(("remy", Path(p), False))
    # 2. Ludo RetroGen hardened calibration trajectories
    sources.append(("ludo", LUDO_DIR / "MASTER_ALL_TRAJECTORIES.jsonl", False))
    # 3. Brad ChemOpt safe trajectories (strictly excluding harvest & marginal!)
    for tag in BRAD_SAFE_TAGS:
        p = BRAD_DIR / "trajectories" / f"chemopt_brad_chemopt_{tag}_trajectories.jsonl"
        if p.is_file():
            sources.append(("brad", p, True))
    # 4. Baseline MASTER_ALL_TRAJECTORIES
    sources.append(("baseline", BASELINE_DIR / "MASTER_ALL_TRAJECTORIES.jsonl", False))

    for contributor, path, strict_brad in sources:
        if not path.is_file():
            continue
        for row in read_jsonl(path):
            stats["raw_traj_rows"] += 1
            if is_held_out(row):
                stats["grpo_excluded_heldout"] += 1
                continue
            if row.get("error"):
                stats["grpo_skipped_error"] += 1
                continue
            model_name = str(row.get("model") or "").lower()
            if "deepseek" in model_name:
                stats["grpo_skipped_teacher"] += 1
                continue

            suite = str(row.get("env_suite") or "")
            fam = str(row.get("family") or "")
            dom = canonical_domain(suite, fam)

            if strict_brad:
                li = extract_lead_idx(row)
                if li is None or not (50 <= li <= 99):
                    stats["grpo_brad_out_of_range"] += 1
                    continue
                if fam not in BRAD_VALIDATED_FAMILIES:
                    stats["grpo_brad_excluded_fam"] += 1
                    continue
            elif dom == "chemopt" and fam in BRAD_EXCLUDED_FAMILIES:
                stats["grpo_chemopt_excluded_unreliable_fam"] += 1
                continue

            raw_msgs = row.get("messages") or row.get("prompt")
            msgs = canonicalize_messages(raw_msgs)
            if msgs is None:
                stats["grpo_skipped_malformed"] += 1
                continue
            if has_double_user(msgs):
                stats["grpo_skipped_double_user"] += 1
                continue

            # Split into [system?, user] prompt and [assistant, ...] completion
            first_asst = next((i for i, m in enumerate(msgs) if m["role"] == "assistant"), None)
            if first_asst is None or first_asst == 0:
                stats["grpo_skipped_no_asst"] += 1
                continue
            prompt_msgs = msgs[:first_asst]
            comp_msgs = msgs[first_asst:]
            if not any(m["role"] == "user" for m in prompt_msgs) or not comp_msgs:
                stats["grpo_skipped_bad_split"] += 1
                continue

            h = conversation_hash(msgs)
            if h in seen_rollout_hash:
                stats["grpo_dedup_rollout"] += 1
                continue
            seen_rollout_hash.add(h)

            grade = int(row.get("grade") if row.get("grade") is not None else (1 if float(row.get("reward") or 0) >= 0.5 else 0))
            reward = float(row.get("reward") if row.get("reward") is not None else float(grade))
            tid = str(row.get("task_id") or "")
            # Group by (domain, task_id, prompt_hash) so prompt_ref is 100% identical across every completion in a group
            prompt_sig = conversation_hash(prompt_msgs)
            gkey = (dom, f"{tid}::{prompt_sig[:8]}")
            groups[gkey].append(
                {
                    "task_id": tid,
                    "domain": dom,
                    "env_suite": suite,
                    "family": fam,
                    "difficulty": row.get("difficulty"),
                    "contributor": contributor,
                    "prompt": prompt_msgs,
                    "completion": comp_msgs,
                    "reward": round(reward, 6),
                    "grade": grade,
                    "tools": canonicalize_tools(row.get("tools")),
                }
            )

    # Assemble balanced Offline-GRPO groups (require >= 4 completions and BOTH pass & fail in every group!)
    raw_groups: list[dict[str, Any]] = []
    for gkey in sorted(groups):
        items = groups[gkey]
        # Keep up to 8 completions, preserving both passes and fails if >8
        if len(items) > 8:
            passes = [x for x in items if x["grade"] == 1]
            fails = [x for x in items if x["grade"] == 0]
            take_p = min(len(passes), 4)
            take_f = min(len(fails), 8 - take_p)
            take_p = min(len(passes), 8 - take_f)
            items = passes[:take_p] + fails[:take_f]

        if len(items) < 4:
            stats["grpo_dropped_too_few"] += 1
            continue
        grades = [x["grade"] for x in items]
        rewards = [x["reward"] for x in items]
        n_pass = sum(grades)
        if n_pass == 0 or n_pass == len(grades) or len(set(rewards)) < 2:
            stats["grpo_dropped_degenerate"] += 1
            continue

        pass_rate = n_pass / len(grades)
        raw_groups.append(
            {
                "task_id": items[0]["task_id"],
                "domain": items[0]["domain"],
                "env_suite": items[0]["env_suite"],
                "family": items[0]["family"],
                "difficulty": items[0]["difficulty"],
                "contributor": items[0]["contributor"],
                "pass_rate": round(pass_rate, 4),
                "prompt": items[0]["prompt"],
                "completions": [x["completion"] for x in items],
                "rewards": rewards,
                "verifier_rewards": list(rewards),  # preserved untouched by `whitehalo run score-offline-grpo`
                "grades": grades,
                "tools": items[0]["tools"],
            }
        )

    # Cap per-family groups so no single family dominates Offline-GRPO (closest to 50% pass rate first!)
    GRPO_FAM_CAP = {"biolab": 50, "molbio": 50, "retrogen": 55, "chemopt": 65, "other": 20}
    raw_groups.sort(key=lambda g: (abs(g["pass_rate"] - 0.5), -len(g["completions"]), g["domain"], g["family"], g["task_id"]))
    fam_gcnt: Counter[tuple[str, str]] = Counter()
    kept_groups: list[dict[str, Any]] = []
    for g in raw_groups:
        cap = 15 if g["family"] == "capsule_10x_scrna_mt" else GRPO_FAM_CAP[g["domain"]]
        k = (g["domain"], g["family"])
        if fam_gcnt[k] >= cap:
            stats["grpo_capped_family"] += 1
            continue
        fam_gcnt[k] += 1
        kept_groups.append(g)

    kept_groups.sort(key=lambda g: (g["domain"], g["family"], str(g["difficulty"]), g["task_id"]))
    stats["grpo_kept_groups"] = len(kept_groups)
    stats["grpo_kept_completions"] = sum(len(g["completions"]) for g in kept_groups)
    return kept_groups, dict(stats)


# ---------------------------------------------------------------------------
# 4. Live Jinja Rendering & Prefix-Invariant Verification
# ---------------------------------------------------------------------------
def verify_jinja_rendering(
    sft_rows: list[dict[str, Any]],
    grpo_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    tmpl_src = JINJA_TEMPLATE_PATH.read_text(encoding="utf-8")
    env = Environment()
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
    tmpl = env.from_string(tmpl_src)

    def render_conv(messages: list[dict[str, Any]], tools_raw: Any) -> str:
        parsed_msgs = parse_tool_call_arguments(messages)
        tools_obj = resolve_json_value(tools_raw)
        return tmpl.render(
            messages=parsed_msgs,
            tools=tools_obj,
            bos_token="<bos>",
            enable_thinking=True,
            add_generation_prompt=False,
        )

    # Sample up to 25 rows per domain from SFT and 20 groups per domain from Offline-GRPO
    sft_by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sft_rows:
        if len(sft_by_dom[r["domain"]]) < 25:
            sft_by_dom[r["domain"]].append(r)

    sft_checked = 0
    for dom, rows in sft_by_dom.items():
        for r in rows:
            txt = render_conv(r["prompt"], r["tools"])
            if "<|turn>model\n" not in txt:
                raise RuntimeError(f"SFT Jinja render missing model turn for {dom} {r['task_id']}")
            sft_checked += 1

    grpo_by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for g in grpo_rows:
        if len(grpo_by_dom[g["domain"]]) < 20:
            grpo_by_dom[g["domain"]].append(g)

    grpo_groups_checked = 0
    grpo_comps_checked = 0
    for dom, groups in grpo_by_dom.items():
        for g in groups:
            prompt_txt = render_conv(g["prompt"], g["tools"])
            for comp in g["completions"]:
                full_txt = render_conv(g["prompt"] + comp, g["tools"])
                if not full_txt.startswith(prompt_txt):
                    raise RuntimeError(f"Offline-GRPO prefix invariant broken for {dom} {g['task_id']}")
                grpo_comps_checked += 1
            grpo_groups_checked += 1

    return {
        "ok": True,
        "template": str(JINJA_TEMPLATE_PATH.relative_to(REPO_ROOT)),
        "sft_samples_rendered": sft_checked,
        "grpo_groups_rendered": grpo_groups_checked,
        "grpo_completions_prefix_invariant_verified": grpo_comps_checked,
    }


def scan_secrets(directory: Path) -> int:
    hits = 0
    for p in sorted(directory.glob("*")):
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if _SECRET_RE.search(line):
                    hits += 1
    return hits


def format_summary_md(report: dict[str, Any]) -> str:
    lines = [
        "# Halo `ft-gemma` Bio-Posttrain — Unified Team `curated_v3` Dataset Summary",
        "",
        "Combines all 3 teammates' verified work (**Rémy** BioLab-Broad & MolBio-Design v3–v6, **Ludo** hardened RetroGen, **Brad** recalibrated ChemOpt v3) plus the audited baseline & `RetroEnv-SFT` chemist corpus.",
        "",
        "## 1. Headline Inventory",
        "",
        "| File | Rows | Scope & Hygiene |",
        "|---|---:|---|",
        f"| `ALL_CALIBRATED_TASKS_TEAM_V3.jsonl` | **{report['calibrated']['total']:,}** | All deduplicated 4-domain tasks (`{report['calibrated']['in_band_2_6']:,}` in 2/8–6/8 band, `{report['calibrated']['in_core_3_5']:,}` in 3/8–5/8 core) |",
        f"| `BALANCED_RL_POOL_TEAM_V3.jsonl` | **{report['balanced_rl']['total']:,}** | Family-capped, SMILES/lead-deduplicated 4-domain RL pool (strictly Oracle-B-validated ChemOpt) |",
        f"| `CLEAN_ONPOLICY_GEMMA4_SFT_TEAM_V3.jsonl` | **{report['sft']['onpolicy_total']:,}** | Clean on-policy Gemma 4 passing trajectories (0 double-user, 0 FINAL-TURN, 0 Syntax/EOF) |",
        f"| `COMBINED_TEACHER_NEBIUS_SFT_TEAM_V3.jsonl` | **{report['sft']['teacher_total']:,}** | Clean DeepSeek-V4-Pro teacher trajectories (BioLab + MolBio + RetroGen + ChemOpt) |",
        f"| `COMBINED_KICKSTART_SFT_TEAM_V3.jsonl` | **{report['sft']['kickstart_total']:,}** | Stage 1 SFT mix: on-policy (`{report['sft']['onpolicy_total']:,}`) + teacher (`{report['sft']['teacher_total']:,}`) + RetroEnv-SFT (`{report['sft']['retroenv_total']:,}`) |",
        f"| `BIO_OFFLINE_GRPO_TEAM_V3.jsonl` | **{report['offline_grpo']['total_groups']:,} groups** (`{report['offline_grpo']['total_completions']:,}` completions) | Halo 1.3.0 Stage 2 Offline-GRPO (`prompt`, `completions`, `rewards`, `verifier_rewards`, `grades`, `tools`) |",
        "",
        "## 2. Four-Domain Balance Breakdown",
        "",
        "| Domain | All Calibrated | 2/8–6/8 Band | Balanced RL Pool | On-Policy SFT | Teacher SFT | Kickstart SFT | Offline-GRPO Groups (Completions) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dom in ("biolab", "molbio", "retrogen", "chemopt"):
        ac = report["calibrated"]["by_domain"].get(dom, 0)
        bd = report["calibrated"]["band_by_domain"].get(dom, 0)
        rl = report["balanced_rl"]["by_domain"].get(dom, 0)
        op = report["sft"]["onpolicy_by_domain"].get(dom, 0)
        tc = report["sft"]["teacher_by_domain"].get(dom, 0)
        ks = report["sft"]["kickstart_by_domain"].get(dom, 0)
        gg = report["offline_grpo"]["groups_by_domain"].get(dom, 0)
        gc = report["offline_grpo"]["completions_by_domain"].get(dom, 0)
        lines.append(f"| **{dom}** | {ac:,} | {bd:,} | **{rl:,}** | {op:,} | {tc:,} | **{ks:,}** | **{gg:,}** ({gc:,}) |")

    lines += [
        "",
        "## 3. Contributor Attribution (Balanced RL Pool & Offline-GRPO)",
        "",
        "| Contributor | Balanced RL Pool | On-Policy SFT | Offline-GRPO Groups |",
        "|---|---:|---:|---:|",
    ]
    for c in ("remy", "ludo", "brad", "baseline"):
        rl_c = report["balanced_rl"]["by_contributor"].get(c, 0)
        op_c = report["sft"]["onpolicy_by_contributor"].get(c, 0)
        gg_c = report["offline_grpo"]["groups_by_contributor"].get(c, 0)
        lines.append(f"| `{c}` | {rl_c:,} | {op_c:,} | {gg_c:,} |")

    lines += [
        "",
        "## 4. Independent Hygiene & Schema Verification",
        "",
        f"- **Held-out violations (`seed >= 90000`, `lead_idx >= 150`, `task_idx >= 180`, `eval_only`):** `{report['audit']['heldout_violations']}`",
        f"- **Brad `harvest`/`marginal` or out-of-range (`lead_idx` not in `50..99`) rows:** `0`",
        f"- **Brad Oracle-B-unreliable families (`cns_bbb_safety`, `cns_herg_bbb`, `pareto_tri_admet`) in RL/SFT/GRPO:** `0`",
        f"- **Double-user turns in SFT / Offline-GRPO:** `0`",
        f"- **FINAL-TURN nudges or SyntaxError/EOFError in SFT:** `0`",
        f"- **Arrow-safe OpenAI wire-form `arguments` & JSON-string `tools`:** `100%`",
        f"- **Gemma 4 Jinja rendering check (`gemma4-reasoning-effort.jinja`):** `{report['jinja_verification']['sft_samples_rendered']}` SFT samples + `{report['jinja_verification']['grpo_groups_rendered']}` GRPO groups (`{report['jinja_verification']['grpo_completions_prefix_invariant_verified']}` completions verified for exact prefix invariant)",
        f"- **Secret / API-key scan across all files:** `{report['audit']['secret_hits']}` hits",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Building calibrated & balanced RL pools...")
    all_tasks, rl_pool, rl_stats = build_calibrated_and_rl_pools()

    print("Building clean SFT datasets...")
    clean_onpolicy, clean_teacher, combined_kickstart, sft_stats = build_sft_datasets()

    print("Building Halo 1.3.0 Offline-GRPO dataset...")
    grpo_rows, grpo_stats = build_offline_grpo_dataset()

    print("Verifying live Gemma 4 Jinja template rendering & Offline-GRPO prefix invariant...")
    jinja_check = verify_jinja_rendering(combined_kickstart, grpo_rows)

    # Write all outputs
    write_jsonl(OUT_DIR / "ALL_CALIBRATED_TASKS_TEAM_V3.jsonl", all_tasks)
    write_jsonl(OUT_DIR / "BALANCED_RL_POOL_TEAM_V3.jsonl", rl_pool)
    write_jsonl(OUT_DIR / "CLEAN_ONPOLICY_GEMMA4_SFT_TEAM_V3.jsonl", clean_onpolicy)
    write_jsonl(OUT_DIR / "COMBINED_TEACHER_NEBIUS_SFT_TEAM_V3.jsonl", clean_teacher)
    write_jsonl(OUT_DIR / "COMBINED_KICKSTART_SFT_TEAM_V3.jsonl", combined_kickstart)
    write_jsonl(OUT_DIR / "BIO_OFFLINE_GRPO_TEAM_V3.jsonl", grpo_rows)

    # Final independent audit pass on written outputs
    heldout_violations = sum(
        1 for ds in (all_tasks, rl_pool, clean_onpolicy, clean_teacher, combined_kickstart, grpo_rows) for r in ds if is_held_out(r)
    )
    if heldout_violations != 0:
        raise RuntimeError(f"FATAL: {heldout_violations} held-out violations detected!")

    secret_hits = scan_secrets(OUT_DIR)
    if secret_hits != 0:
        raise RuntimeError(f"FATAL: {secret_hits} secret pattern hits detected in {OUT_DIR}!")

    report: dict[str, Any] = {
        "release": "curated_v3",
        "calibrated": {
            "total": len(all_tasks),
            "in_band_2_6": sum(1 for t in all_tasks if t["in_band_2_6"]),
            "in_core_3_5": sum(1 for t in all_tasks if t["in_core_3_5"]),
            "by_domain": dict(Counter(t["domain"] for t in all_tasks)),
            "band_by_domain": dict(Counter(t["domain"] for t in all_tasks if t["in_band_2_6"])),
            "by_contributor": dict(Counter(t["contributor"] for t in all_tasks)),
        },
        "balanced_rl": {
            "total": len(rl_pool),
            "by_domain": dict(Counter(t["domain"] for t in rl_pool)),
            "by_contributor": dict(Counter(t["contributor"] for t in rl_pool)),
            "by_family": dict(Counter(f"{t['domain']}::{t['family']}" for t in rl_pool)),
            "stats": rl_stats,
        },
        "sft": {
            "onpolicy_total": len(clean_onpolicy),
            "teacher_total": len(clean_teacher),
            "retroenv_total": len(combined_kickstart) - len(clean_onpolicy) - len(clean_teacher),
            "kickstart_total": len(combined_kickstart),
            "onpolicy_by_domain": dict(Counter(r["domain"] for r in clean_onpolicy)),
            "onpolicy_by_contributor": dict(Counter(r["contributor"] for r in clean_onpolicy)),
            "teacher_by_domain": dict(Counter(r["domain"] for r in clean_teacher)),
            "kickstart_by_domain": dict(Counter(r["domain"] for r in combined_kickstart)),
            "stats": sft_stats,
        },
        "offline_grpo": {
            "total_groups": len(grpo_rows),
            "total_completions": sum(len(g["completions"]) for g in grpo_rows),
            "groups_by_domain": dict(Counter(g["domain"] for g in grpo_rows)),
            "completions_by_domain": {
                d: sum(len(g["completions"]) for g in grpo_rows if g["domain"] == d)
                for d in ("biolab", "molbio", "retrogen", "chemopt")
            },
            "groups_by_contributor": dict(Counter(g["contributor"] for g in grpo_rows)),
            "groups_by_family": dict(Counter(f"{g['domain']}::{g['family']}" for g in grpo_rows)),
            "stats": grpo_stats,
        },
        "jinja_verification": jinja_check,
        "audit": {
            "heldout_violations": heldout_violations,
            "secret_hits": secret_hits,
            "arrow_safe_wire_form": True,
        },
    }

    (OUT_DIR / "TEAM_V3_AUDIT_REPORT.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    (OUT_DIR / "TEAM_V3_SUMMARY_TABLES.md").write_text(format_summary_md(report), encoding="utf-8")
    print(format_summary_md(report))


if __name__ == "__main__":
    main()
