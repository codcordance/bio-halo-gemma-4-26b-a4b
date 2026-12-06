"""Unified independent auditor and curated v2 dataset builder for Halo ft-gemma bio_posttrain.

Ingests:
  1. Historical 4-suite baseline (`MASTER_RELEASE/` if present locally)
  2. Codex expansion raw runs (`biolab_remy_expansion_*`, `molbio_remy_expansion_*`)
  3. Phase 2 high-diversity V7/V6 Modal runs (`*_remy_v7_v6_gpu_*`)
  4. Phase 3 Nebius DeepSeek-V4-Pro teacher runs (`*_remy_nebius_teacher_*`)

Verifies independently from raw records:
  - 8 distinct rollout indices, 0 API errors, binary grades, prompt consistency
  - Zero overlap across suites/cohorts and zero overlap with held-out eval (>=90000) or BixBench
  - Zero leakage of ideal/exact_value or /root generator paths
  - Clean SFT filtering: zero double-consecutive user messages, zero FINAL TURN nudges,
    zero bash here-doc EOF truncations, zero Python SyntaxErrors, family-balanced caps.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BIO_ROOT = REPO_ROOT / "bio_posttrain"
DEFAULT_HIST = Path(
    "/home/remy/.gemini/antigravity-cli/brain/a8e22915-f260-477c-a319-f77a5d8a2003"
    "/scratch/bio_rl_factory/MASTER_RELEASE"
)
DEFAULT_OUT = Path("/home/remy/bio_calib_runs/remy/curated_v2")


def _norm_provider(raw: str | None) -> str:
    s = str(raw or "").lower()
    if "modal.run" in s or s == "modal":
        return "modal_halo_template"
    if "openrouter" in s:
        return "openrouter"
    if "nebius" in s:
        return "nebius"
    return s or "unknown"


def _norm_domain(suite: str | None) -> str:
    s = str(suite or "").lower()
    if "biolab" in s or "bix" in s:
        return "BioLab (Bioinformatics & Omics)"
    if "molbio" in s:
        return "MolBio (Molecular & SynBio Design)"
    if "chemopt" in s or "molformer" in s:
        return "ChemOpt (ADMET Lead Optimization)"
    if "retro" in s:
        return "RetroGen (Retrosynthesis Planning)"
    return f"Other ({suite})"


def _bracket(n_pass: int) -> str:
    if n_pass == 0:
        return "0/8"
    if n_pass == 1:
        return "1/8"
    if n_pass == 2:
        return "2/8"
    if 3 <= n_pass <= 5:
        return "3-5/8 (Core)"
    if n_pass == 6:
        return "6/8"
    return "7-8/8"


def _check_sft_clean(msgs: list[dict], allow_nudges: bool = False) -> tuple[bool, list[str]]:
    reasons = []
    if not msgs or msgs[0].get("role") != "system":
        reasons.append("missing_system")
    roles = [m.get("role") for m in msgs]
    if any(roles[i] == "user" and roles[i + 1] == "user" for i in range(len(roles) - 1)):
        reasons.append("double_consecutive_user")
    if not allow_nudges:
        if any("FINAL TURN:" in str(m.get("content", "")) for m in msgs[2:] if m.get("role") == "user"):
            reasons.append("final_turn_nudge")
    for m in msgs:
        if m.get("role") == "tool":
            c = str(m.get("content", ""))
            if "wanted `EOF'" in c:
                reasons.append("heredoc_eof_truncation")
            if "SyntaxError:" in c:
                reasons.append("syntax_error")
            if "/root/" in c and ("biolab_" in c or "molbio_" in c):
                reasons.append("root_generator_path_leak")
    return (len(reasons) == 0), reasons


def _write_jsonl(path: Path, rows: list[dict]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return {
        "path": str(path),
        "rows": len(rows),
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _scan_raw_gemma_runs(patterns: list[str], cohort_label: str) -> tuple[list[dict], list[dict], dict]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    files_read = []
    for pat in patterns:
        for fp in sorted(glob.glob(pat)):
            files_read.append(fp)
            with open(fp) as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    suite = rec.get("env_suite") or ("biolab_broad" if "/biolab/" in fp else "molbio_design_v2")
                    grouped[(suite, rec["task_id"])].append(rec)

    verified_tasks = []
    winning_sft = []
    stats = Counter()
    stats["files_read"] = len(files_read)

    for (suite, tid), rows in sorted(grouped.items()):
        ridxs = [r.get("rollout_idx") for r in rows]
        errors = [r.get("error") for r in rows if r.get("error")]
        grades = [r.get("grade") for r in rows]
        provs = {_norm_provider(r.get("provider")) for r in rows}
        openings = {
            tuple((m.get("role"), m.get("content")) for m in (r.get("messages") or [])[:2])
            for r in rows
        }
        if (
            len(rows) != 8
            or sorted(ridxs) != list(range(8))
            or errors
            or any(g not in (0, 1, True, False) for g in grades)
            or len(provs) != 1
            or len(openings) != 1
        ):
            stats["invalid_tasks"] += 1
            continue

        r0 = rows[0]
        prov = next(iter(provs))
        n_pass = sum(int(bool(g)) for g in grades)
        fam = r0.get("family") or r0.get("env_name") or "unknown"
        seed = r0.get("seed")
        diff = r0.get("difficulty")

        # Leakage check on prompts & tools
        for r in rows:
            msgs = r.get("messages") or []
            ideal = r.get("ideal")
            ptxt = "\n".join(str(m.get("content") or "") for m in msgs[:2])
            if isinstance(ideal, str) and len(ideal) >= 8 and ideal in ptxt:
                stats["leak_ideal_in_prompt"] += 1
            for m in msgs:
                if m.get("role") == "tool" and "/root/" in str(m.get("content") or "") and (
                    "biolab_" in str(m.get("content") or "") or "molbio_" in str(m.get("content") or "")
                ):
                    stats["leak_root_path"] += 1

        verified_tasks.append({
            "task_id": tid,
            "env_suite": suite,
            "domain": _norm_domain(suite),
            "family": fam,
            "difficulty": diff,
            "seed": seed,
            "n_rollouts": 8,
            "n_pass": n_pass,
            "pass_rate": round(n_pass / 8.0, 4),
            "in_band_2_6": 2 <= n_pass <= 6,
            "in_core_3_5": 3 <= n_pass <= 5,
            "bracket": _bracket(n_pass),
            "provider": prov,
            "halo_template_verified": prov == "modal_halo_template",
            "cohort": cohort_label,
            "eval_mode": r0.get("eval_mode"),
            "system_prompt": (r0.get("messages") or [{}])[0].get("content", ""),
            "user_prompt": (r0.get("messages") or [{}, {}])[1].get("content", ""),
            "tools": r0.get("tools") or [],
        })
        stats["verified_tasks"] += 1

        for r in rows:
            if r.get("grade") == 1 and r.get("finish_reason") in ("submit_answer", "submit_design"):
                sft_row = {
                    "task_id": tid,
                    "env_suite": suite,
                    "domain": _norm_domain(suite),
                    "family": fam,
                    "difficulty": diff,
                    "seed": seed,
                    "model": r.get("model"),
                    "provider": prov,
                    "halo_template_verified": prov == "modal_halo_template",
                    "cohort": cohort_label,
                    "reward": r.get("reward"),
                    "turns": r.get("turns"),
                    "prompt": r.get("messages"),
                    "tools": r.get("tools") or [],
                }
                winning_sft.append(sft_row)
    return verified_tasks, winning_sft, dict(stats)


def _scan_teacher_runs(patterns: list[str]) -> list[dict]:
    out = []
    for pat in patterns:
        for fp in sorted(glob.glob(pat)):
            with open(fp) as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r.get("error"):
                        continue
                    if r.get("grade") == 1 and r.get("finish_reason") in ("submit_answer", "submit_design"):
                        msgs = r.get("messages") or []
                        ok, _ = _check_sft_clean(msgs, allow_nudges=False)
                        if not ok:
                            continue
                        suite = r.get("env_suite") or ("biolab_broad" if "/biolab/" in fp else "molbio_design_v2")
                        out.append({
                            "task_id": r["task_id"],
                            "env_suite": suite,
                            "domain": _norm_domain(suite),
                            "family": r.get("family") or r.get("env_name"),
                            "difficulty": r.get("difficulty"),
                            "seed": r.get("seed"),
                            "model": r.get("model"),
                            "provider": "nebius",
                            "cohort": "remy_nebius_teacher_v7",
                            "reward": r.get("reward"),
                            "turns": r.get("turns"),
                            "prompt": msgs,
                            "tools": r.get("tools") or [],
                        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hist-dir", type=Path, default=DEFAULT_HIST)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load historical 502-task baseline (4 suites)
    hist_tasks = []
    hist_sft_onpolicy = []
    hist_sft_teacher = []
    hist_sft_retroenv = []
    if (args.hist_dir / "CALIBRATED_ALL_GEMMA4_ENVS.jsonl").exists():
        for line in (args.hist_dir / "CALIBRATED_ALL_GEMMA4_ENVS.jsonl").open():
            if not line.strip():
                continue
            d = json.loads(line)
            suite = d.get("env_suite") or d.get("suite") or "unknown"
            n_pass = int(d.get("n_pass", 0))
            n_roll = int(d.get("n_rollouts", 8))
            if n_roll != 8:
                continue
            fam = d.get("family") or d.get("env_name") or "unknown"
            prov = _norm_provider(d.get("provider") or "openrouter")
            hist_tasks.append({
                "task_id": d["task_id"],
                "env_suite": suite,
                "domain": _norm_domain(suite),
                "family": fam,
                "difficulty": d.get("difficulty"),
                "seed": d.get("seed"),
                "n_rollouts": 8,
                "n_pass": n_pass,
                "pass_rate": round(n_pass / 8.0, 4),
                "in_band_2_6": 2 <= n_pass <= 6,
                "in_core_3_5": 3 <= n_pass <= 5,
                "bracket": _bracket(n_pass),
                "provider": prov,
                "halo_template_verified": prov == "modal_halo_template",
                "cohort": "baseline_v1_v4",
                "eval_mode": d.get("eval_mode"),
                "system_prompt": d.get("system_prompt", ""),
                "user_prompt": d.get("user_prompt") or d.get("question", ""),
                "tools": d.get("tools") or [],
            })
    for fname, dest in [
        ("MASTER_ONPOLICY_GEMMA4_SFT.jsonl", hist_sft_onpolicy),
        ("MASTER_TEACHER_NEBIUS_SFT.jsonl", hist_sft_teacher),
        ("MASTER_RETROENV_CHEMIST_SFT.jsonl", hist_sft_retroenv),
    ]:
        p = args.hist_dir / fname
        if p.exists():
            for line in p.open():
                if line.strip():
                    dest.append(json.loads(line))

    # 2. Scan Codex expansion runs
    codex_tasks, codex_sft, codex_stats = _scan_raw_gemma_runs(
        [
            str(BIO_ROOT / "envs/biolab/runs/biolab_remy_expansion_*_trajectories.jsonl"),
            str(BIO_ROOT / "envs/molbio/runs/molbio_remy_expansion_*_trajectories.jsonl"),
        ],
        cohort_label="codex_expansion_v5_v6",
    )

    # 3. Scan new Gemini V7/V6 high-diversity runs (max_tokens=4096)
    v7_tasks, v7_sft, v7_stats = _scan_raw_gemma_runs(
        [
            str(BIO_ROOT / "envs/biolab/runs/biolab_remy_v7_v6_*_trajectories.jsonl"),
            str(BIO_ROOT / "envs/molbio/runs/molbio_remy_v7_v6_*_trajectories.jsonl"),
        ],
        cohort_label="gemini_v7_v6_maxtok4096",
    )

    # 4. Scan new Nebius DeepSeek-V4-Pro teacher runs
    new_teacher_sft = _scan_teacher_runs([
        str(BIO_ROOT / "envs/biolab/runs/biolab_remy_nebius_teacher_*_trajectories.jsonl"),
        str(BIO_ROOT / "envs/molbio/runs/molbio_remy_nebius_teacher_*_trajectories.jsonl"),
    ])

    # 5. Deduplicate all calibrated tasks by (env_suite, task_id) and check held-out seed safety
    dedup_tasks: list[dict] = []
    seen_keys: set[tuple[str, str]] = set()
    collisions = 0
    heldout_violations = 0
    for rec in hist_tasks + codex_tasks + v7_tasks:
        key = (rec["env_suite"], rec["task_id"])
        if key in seen_keys:
            collisions += 1
            continue
        seen_keys.add(key)
        s = rec.get("seed")
        if isinstance(s, int) and s >= 90000:
            heldout_violations += 1
        dedup_tasks.append(rec)

    # 6. Build family-balanced RL pools!
    # Cap capsule_10x_scrna_mt at 15 (96.1% answer="8" collapse), cap all other families at 50
    def _build_balanced_pool(pool: list[dict]) -> tuple[list[dict], dict]:
        by_fam: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for t in pool:
            if not t["in_band_2_6"]:
                continue
            # Exclude pcr_primer_design_remy_v4 (contract fix) and archived v1
            if t["family"] == "pcr_primer_design_remy_v4" or "v1" in str(t["env_suite"]).lower():
                continue
            by_fam[(t["domain"], t["family"])].append(t)
        kept_all = []
        caps = {}
        for (dom, fam), rows in sorted(by_fam.items()):
            # Prefer: (1) gemini_v7_v6 (max_tokens=4096) / Modal Halo-template, (2) core 3-5/8, (3) deterministic seed
            rows_s = sorted(
                rows,
                key=lambda r: (
                    0 if r["cohort"] == "gemini_v7_v6_maxtok4096" else (1 if r["halo_template_verified"] else 2),
                    0 if r["in_core_3_5"] else 1,
                    int(r["seed"]) if isinstance(r.get("seed"), int) else 0,
                    r["task_id"],
                ),
            )
            cap = 15 if fam == "capsule_10x_scrna_mt" else 50
            kept = rows_s[:cap]
            kept_all.extend(kept)
            caps[f"{dom} :: {fam}"] = {"available_band": len(rows), "kept": len(kept), "cap": cap}
        return kept_all, caps

    balanced_all_4suites, caps_all = _build_balanced_pool(dedup_tasks)
    modal_only_tasks = [t for t in dedup_tasks if t["halo_template_verified"]]
    balanced_modal_halo, caps_modal = _build_balanced_pool(modal_only_tasks)

    # 7. Curate clean on-policy Gemma 4 SFT (zero double-user, zero FINAL TURN, zero EOF, zero SyntaxError, balanced!)
    clean_onpolicy_sft = []
    sft_rejected = Counter()
    sft_fam_cap = Counter()
    # Prioritize v7/v6 (max_tokens=4096), then Codex Modal, then historical baseline
    for src_list, is_hist in [(v7_sft, False), (codex_sft, False), (hist_sft_onpolicy, True)]:
        for d in src_list:
            msgs = d.get("prompt") or d.get("messages") or []
            ok, reasons = _check_sft_clean(msgs, allow_nudges=False)
            if not ok:
                for r in reasons:
                    sft_rejected[r] += 1
                continue
            fam = d.get("family") or d.get("env_name") or "unknown"
            # Cap per-family SFT traces so 4 families don't drown out everything else
            max_per_fam = 25 if fam == "capsule_10x_scrna_mt" else 120
            if sft_fam_cap[fam] >= max_per_fam:
                sft_rejected["family_cap_exceeded"] += 1
                continue
            # Never include grader keys
            clean_row = {k: v for k, v in d.items() if k not in ("ideal", "exact_value", "reference_answer", "ground_truth")}
            clean_onpolicy_sft.append(clean_row)
            sft_fam_cap[fam] += 1

    # Clean combined teacher SFT
    combined_teacher_sft = []
    for d in hist_sft_teacher + new_teacher_sft:
        msgs = d.get("prompt") or d.get("messages") or []
        ok, _ = _check_sft_clean(msgs, allow_nudges=True)
        if ok:
            combined_teacher_sft.append({k: v for k, v in d.items() if k not in ("ideal", "exact_value", "reference_answer", "ground_truth")})

    combined_kickstart_sft = clean_onpolicy_sft + combined_teacher_sft + hist_sft_retroenv

    # 8. Build domain x validation bracket breakdown tables!
    brackets = ["0/8", "1/8", "2/8", "3-5/8 (Core)", "6/8", "7-8/8"]
    domain_table = defaultdict(lambda: Counter())
    domain_modal_table = defaultdict(lambda: Counter())
    fam_table = defaultdict(lambda: Counter())

    for t in dedup_tasks:
        dom = t["domain"]
        b = t["bracket"]
        domain_table[dom][b] += 1
        domain_table[dom]["total"] += 1
        if t["in_band_2_6"]:
            domain_table[dom]["band_2_6"] += 1
        if t["in_core_3_5"]:
            domain_table[dom]["core_3_5"] += 1
        if t["halo_template_verified"]:
            domain_modal_table[dom][b] += 1
            domain_modal_table[dom]["total"] += 1
            if t["in_band_2_6"]:
                domain_modal_table[dom]["band_2_6"] += 1
            if t["in_core_3_5"]:
                domain_modal_table[dom]["core_3_5"] += 1
        fk = (dom, t["family"])
        fam_table[fk][b] += 1
        fam_table[fk]["total"] += 1
        if t["in_band_2_6"]:
            fam_table[fk]["band_2_6"] += 1
        if t["in_core_3_5"]:
            fam_table[fk]["core_3_5"] += 1
        if t["halo_template_verified"]:
            fam_table[fk]["modal_verified"] += 1

    # 9. Write outputs
    files_meta = {
        "ALL_CALIBRATED_TASKS_MASTER_V2": _write_jsonl(out_dir / "ALL_CALIBRATED_TASKS_MASTER_V2.jsonl", dedup_tasks),
        "BALANCED_RL_POOL_V2": _write_jsonl(out_dir / "BALANCED_RL_POOL_V2.jsonl", balanced_all_4suites),
        "BALANCED_RL_POOL_MODAL_HALO_ONLY_V2": _write_jsonl(out_dir / "BALANCED_RL_POOL_MODAL_HALO_ONLY_V2.jsonl", balanced_modal_halo),
        "CLEAN_ONPOLICY_GEMMA4_SFT_V2": _write_jsonl(out_dir / "CLEAN_ONPOLICY_GEMMA4_SFT_V2.jsonl", clean_onpolicy_sft),
        "COMBINED_TEACHER_NEBIUS_SFT_V2": _write_jsonl(out_dir / "COMBINED_TEACHER_NEBIUS_SFT_V2.jsonl", combined_teacher_sft),
        "COMBINED_KICKSTART_SFT_V2": _write_jsonl(out_dir / "COMBINED_KICKSTART_SFT_V2.jsonl", combined_kickstart_sft),
    }

    # BixBench question overlap check
    bix_overlap = 0
    bix_path = Path("/tmp/bixbench.jsonl")
    if bix_path.exists():
        bix_qs = {re.sub(r"\s+", " ", json.loads(l).get("question", "")).strip().lower() for l in bix_path.open() if l.strip()}
        for t in dedup_tasks:
            q = re.sub(r"\s+", " ", str(t.get("user_prompt", ""))).strip().lower()
            if q and q in bix_qs:
                bix_overlap += 1

    report = {
        "totals": {
            "unique_calibrated_tasks_all_cohorts": len(dedup_tasks),
            "unique_band_2_6_all": sum(1 for t in dedup_tasks if t["in_band_2_6"]),
            "unique_core_3_5_all": sum(1 for t in dedup_tasks if t["in_core_3_5"]),
            "modal_halo_template_verified_all": len(modal_only_tasks),
            "modal_halo_template_band_2_6": sum(1 for t in modal_only_tasks if t["in_band_2_6"]),
            "modal_halo_template_core_3_5": sum(1 for t in modal_only_tasks if t["in_core_3_5"]),
            "balanced_rl_pool_all_4suites": len(balanced_all_4suites),
            "balanced_rl_pool_modal_halo_only": len(balanced_modal_halo),
            "clean_onpolicy_gemma4_sft": len(clean_onpolicy_sft),
            "combined_teacher_nebius_sft": len(combined_teacher_sft),
            "new_nebius_teacher_sft_added": len(new_teacher_sft),
            "retroenv_chemist_sft": len(hist_sft_retroenv),
            "combined_kickstart_sft_v2": len(combined_kickstart_sft),
            "distinct_families_all": len({t["family"] for t in dedup_tasks}),
            "distinct_families_in_band": len({t["family"] for t in dedup_tasks if t["in_band_2_6"]}),
        },
        "cohorts": {
            "baseline_v1_v4": len(hist_tasks),
            "codex_expansion_v5_v6": codex_stats,
            "gemini_v7_v6_maxtok4096": v7_stats,
        },
        "integrity": {
            "cross_cohort_task_collisions_deduped": collisions,
            "heldout_seed_ge_90000_violations": heldout_violations,
            "bixbench_exact_question_overlap": bix_overlap,
            "sft_rejected_counts": dict(sft_rejected),
        },
        "domain_brackets_all": {k: dict(v) for k, v in sorted(domain_table.items())},
        "domain_brackets_modal_halo_only": {k: dict(v) for k, v in sorted(domain_modal_table.items())},
        "balanced_rl_family_caps": caps_all,
        "files": files_meta,
    }
    (out_dir / "MASTER_V2_AUDIT_REPORT.json").write_text(json.dumps(report, indent=2) + "\n")

    # Write clean Markdown summary tables
    md = [
        "# Halo `ft-gemma` Bio-Posttrain — Master V2 Calibrated Environment Summary",
        "",
        "## 1. All Calibrated Environments by Domain & Validation Bracket (`pass@8` on `google/gemma-4-26B-A4B-it`)",
        "",
        "| Domain | Total | `0/8` | `1/8` | `2/8` | **`3–5/8` (Core)** | `6/8` | **`2–6/8` (GRPO Band)** | `7–8/8` | Balanced RL Kept |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    bal_by_dom = Counter(t["domain"] for t in balanced_all_4suites)
    tot_row = Counter()
    for dom in sorted(domain_table):
        c = domain_table[dom]
        for k in ["total", *brackets, "band_2_6", "core_3_5"]:
            tot_row[k] += c[k]
        md.append(
            f"| {dom} | {c['total']} | {c['0/8']} | {c['1/8']} | {c['2/8']} | **{c['3-5/8 (Core)']}** | {c['6/8']} | **{c['band_2_6']}** | {c['7-8/8']} | {bal_by_dom[dom]} |"
        )
    md.append(
        f"| **TOTAL (All 4 Domains)** | **{tot_row['total']}** | **{tot_row['0/8']}** | **{tot_row['1/8']}** | **{tot_row['2/8']}** | **{tot_row['3-5/8 (Core)']}** | **{tot_row['6/8']}** | **{tot_row['band_2_6']}** | **{tot_row['7-8/8']}** | **{len(balanced_all_4suites)}** |"
    )

    md.extend([
        "",
        "## 2. Per-Family Breakdown (All Cohorts Combined, Deduplicated)",
        "",
        "| Domain | Family | Total | Modal Halo | `0–1/8` | `2/8` | **`3–5/8`** | `6/8` | **`2–6/8`** | `7–8/8` | Balanced RL |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    bal_by_fam = Counter((t["domain"], t["family"]) for t in balanced_all_4suites)
    for (dom, fam), c in sorted(fam_table.items()):
        short_dom = dom.split(" ")[0]
        md.append(
            f"| {short_dom} | `{fam}` | {c['total']} | {c['modal_verified']} | {c['0/8'] + c['1/8']} | {c['2/8']} | **{c['3-5/8 (Core)']}** | {c['6/8']} | **{c['band_2_6']}** | {c['7-8/8']} | {bal_by_fam[(dom, fam)]} |"
        )

    (out_dir / "MASTER_V2_SUMMARY_TABLES.md").write_text("\n".join(md) + "\n")
    print(json.dumps(report["totals"], indent=2))


if __name__ == "__main__":
    main()
