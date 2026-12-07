"""
Master Dataset Assembler, Halo 1.3.0 Schema Validator, Zero-Contamination Auditor,
and Calibration Summary Builder for the Bio-Chem RL Factory.

Reads all runs across:
  1. BioLab-Broad-RL (30 domains: 6 BixSkill + 12 broad multi-subtask + 12 hard multi-file research capsules)
  2. ChemOpt-MoLFormer-RL (4 multi-turn MoLFormer-XL 5-head ensemble + Mahalanobis OOD + Oracle B medchem envs)
  3. RetroGen-RL (5 RetroBench curriculum & generalization envs: 1-step, 2-step, RouteRepair, GreenConstrained, ReagentPartner)
  4. MolBio-Design-RL (4 synthetic biology design envs: PCR primers, Codon optimization, AMP peptide, CRISPR gRNA+HDR)

Produces clean unified Halo-ready artifacts under `scratch/bio_rl_factory/MASTER_RELEASE/`.
"""

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(os.environ.get("BIO_POSTTRAIN_RUNS_ROOT", str(Path(__file__).resolve().parents[1] / "envs")))
_BIX_EVAL_RAW = os.environ.get("BIXBENCH_EVAL_JSONL", "").strip()
# An unset variable must mean "no eval file", not Path("") == the working directory, which
# `exists()` accepts and then opens as a directory.
BIX_EVAL = Path(_BIX_EVAL_RAW) if _BIX_EVAL_RAW else None
OUT = BASE / "MASTER_RELEASE"
OUT.mkdir(parents=True, exist_ok=True)


def iter_jsonl(path: Path):
    if not path.exists():
        return
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def audit_halo_row(row: dict) -> list[str]:
    errs = []
    msgs = row.get("prompt")
    if not isinstance(msgs, list) or len(msgs) < 3:
        errs.append("short_or_missing_prompt")
        return errs
    has_asst = False
    for m in msgs:
        if m.get("role") == "assistant":
            has_asst = True
            for tc in (m.get("tool_calls") or []):
                args = (tc.get("function") or {}).get("arguments")
                if not isinstance(args, dict):
                    errs.append("unparsed_tool_args")
    if not has_asst:
        errs.append("no_assistant_turn")
    return errs


def main():
    # 1. Collect BixBench question strings for contamination audit
    bix_questions = set()
    if BIX_EVAL and BIX_EVAL.is_file():
        for r in iter_jsonl(BIX_EVAL):
            q = (r.get("question") or "").strip().lower()
            if q:
                bix_questions.add(q)

    # 2. Collect ALL calibration summaries (Gemma 4 pass@8)
    summary_files = sorted([
        *BASE.glob("bix_skill_*_summary.jsonl"),
        *(BASE / "biolab/runs").glob("*_summary.jsonl"),
        *(BASE / "chemopt/runs").glob("*_summary.jsonl"),
        *(BASE / "retrogen/runs").glob("*_summary.jsonl"),
        *(BASE / "molbio/runs").glob("*_summary.jsonl"),
    ])

    calib_rows = []
    for sf in summary_files:
        for r in iter_jsonl(sf):
            r["_file"] = sf.name
            calib_rows.append(r)

    # 3. Collect ALL trajectories & split winning SFT into on-policy Gemma 4 vs Nebius teacher
    traj_files = sorted([
        *BASE.glob("bix_skill_*_trajectories.jsonl"),
        *(BASE / "biolab/runs").glob("*_trajectories.jsonl"),
        *(BASE / "chemopt/runs").glob("*_trajectories.jsonl"),
        *(BASE / "retrogen/runs").glob("*_trajectories.jsonl"),
        *(BASE / "molbio/runs").glob("*_trajectories.jsonl"),
    ])

    onpolicy_sft = []
    teacher_sft = []
    all_traj_count = 0
    seen_traj_keys = set()
    suite_stats = defaultdict(lambda: {"rollouts": 0, "passes": 0, "gemma_rollouts": 0, "gemma_passes": 0, "teacher_rollouts": 0, "teacher_passes": 0, "api_cost": 0.0, "tokens_in": 0, "tokens_out": 0, "reasoning_tok": 0})
    oracle_b_checks = []
    halo_schema_errors = 0

    all_traj_out = OUT / "MASTER_ALL_TRAJECTORIES.jsonl"
    with open(all_traj_out, "w") as fa:
        for tf in traj_files:
            for r in iter_jsonl(tf):
                tkey = (tf.name, r.get("task_id"), r.get("rollout_idx"), r.get("model"))
                if tkey in seen_traj_keys:
                    continue
                seen_traj_keys.add(tkey)
                all_traj_count += 1
                fa.write(json.dumps(r) + "\n")

                suite = r.get("env_suite") or ("bix_skill" if "bix_skill" in tf.name else "unknown")
                st = suite_stats[suite]
                st["rollouts"] += 1
                st["passes"] += int(r.get("grade", 0))
                st["api_cost"] += float(r.get("api_cost") or 0.0)
                st["tokens_in"] += int(r.get("prompt_tokens") or 0)
                st["tokens_out"] += int(r.get("completion_tokens") or 0)
                st["reasoning_tok"] += int(r.get("reasoning_tokens") or 0)

                is_gemma = "gemma" in (r.get("model") or "").lower()
                if is_gemma:
                    st["gemma_rollouts"] += 1
                    st["gemma_passes"] += int(r.get("grade", 0))
                else:
                    st["teacher_rollouts"] += 1
                    st["teacher_passes"] += int(r.get("grade", 0))

                if r.get("grade") == 1 and r.get("oracle_b_agrees") is not None:
                    oracle_b_checks.append(bool(r["oracle_b_agrees"]))

                if r.get("grade") == 1 and r.get("finish_reason") in ("submit_answer", "submit_candidate", "emit_route", "submit_design"):
                    sft_rec = {
                        "task_id": r["task_id"],
                        "env_suite": suite,
                        "family": r.get("family"),
                        "difficulty": r.get("difficulty"),
                        "model": r.get("model"),
                        "provider": r.get("provider"),
                        "reward": r.get("reward"),
                        "turns": r.get("turns"),
                        "reasoning_tokens": r.get("reasoning_tokens", 0),
                        "prompt": r.get("messages"),
                        "tools": r.get("tools"),
                    }
                    errs = audit_halo_row(sft_rec)
                    if errs:
                        halo_schema_errors += 1
                        continue
                    if is_gemma:
                        onpolicy_sft.append(sft_rec)
                    else:
                        teacher_sft.append(sft_rec)

    # Write MASTER on-policy Gemma 4 SFT & MASTER teacher Nebius SFT
    p_onp = OUT / "MASTER_ONPOLICY_GEMMA4_SFT.jsonl"
    with open(p_onp, "w") as f:
        for r in onpolicy_sft:
            f.write(json.dumps(r) + "\n")

    p_tea = OUT / "MASTER_TEACHER_NEBIUS_SFT.jsonl"
    with open(p_tea, "w") as f:
        for r in teacher_sft:
            f.write(json.dumps(r) + "\n")

    # Copy & audit RetroEnv chemist SFT
    chemist_src = BASE / "retrogen/retroenv_chemist_audited_1500.jsonl"
    chemist_dst = OUT / "MASTER_RETROENV_CHEMIST_SFT.jsonl"
    chemist_cnt = 0
    chemist_schema_errs = 0
    if chemist_src.exists():
        with open(chemist_dst, "w") as f:
            for r in iter_jsonl(chemist_src):
                if audit_halo_row(r):
                    chemist_schema_errs += 1
                    continue
                f.write(json.dumps(r) + "\n")
                chemist_cnt += 1

    # Combined Kickstart SFT (On-policy Gemma 4 + Teacher Nebius + RetroEnv Chemist)
    p_comb = OUT / "MASTER_COMBINED_KICKSTART_SFT.jsonl"
    with open(p_comb, "w") as f:
        for r in onpolicy_sft + teacher_sft:
            f.write(json.dumps(r) + "\n")
        if chemist_dst.exists():
            for r in iter_jsonl(chemist_dst):
                f.write(json.dumps(r) + "\n")

    # 4. Collect ALL RL Task Pools & check zero BixBench contamination!
    pool_files = sorted([
        *(BASE / "biolab/runs").glob("*task_pool*.jsonl"),
        *(BASE / "chemopt/runs").glob("*task_pool*.jsonl"),
        *(BASE / "retrogen/runs").glob("*task_pool*.jsonl"),
        *(BASE / "molbio/runs").glob("*task_pool*.jsonl"),
    ])
    master_tasks = []
    pool_counts = Counter()
    bix_overlap = 0
    for pf in pool_files:
        for r in iter_jsonl(pf):
            q = (r.get("question") or r.get("prompt") or "").strip().lower()
            if q and q in bix_questions:
                bix_overlap += 1
            master_tasks.append(r)
            pool_counts[r.get("env_suite", pf.stem)] += 1

    p_tasks = OUT / "MASTER_RL_TASKS_POOL.jsonl"
    with open(p_tasks, "w") as f:
        for r in master_tasks:
            f.write(json.dumps(r) + "\n")

    # Build per-environment Gemma 4 pass@8 calibrated pools (excluding teacher & HTTP-402 error runs)
    # Also attach the exact user prompt from trajectories so each calibrated env is 100% self-contained!
    prompt_by_tid = {}
    for tf in traj_files:
        if any(k in tf.name.lower() for k in ("teacher", "deepseek", "nebius")):
            continue
        for r in iter_jsonl(tf):
            tid = r.get("task_id")
            if tid and tid not in prompt_by_tid:
                msgs = r.get("messages") or []
                u_msg = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
                s_msg = next((m.get("content", "") for m in msgs if m.get("role") == "system"), "")
                if u_msg:
                    prompt_by_tid[tid] = {"system_prompt": s_msg, "user_prompt": u_msg}

    unique_gemma_envs = {}
    gemma_calib = defaultdict(lambda: {"tasks": 0, "pass": 0, "rollouts": 0, "in_band": 0})
    for sf in summary_files:
        if any(k in sf.name.lower() for k in ("teacher", "deepseek", "nebius", "retro_onpolicy_gemma4_12t")):
            continue
        for r in iter_jsonl(sf):
            if int(r.get("n_rollouts", 0)) != 8:
                continue
            suite = r.get("env_suite") or ("bix_skill" if "bix_skill" in sf.name else "unknown")
            tid = r["task_id"]
            rec = dict(r)
            rec["env_suite"] = suite
            rec["_source_file"] = sf.name
            if tid in prompt_by_tid:
                rec["user_prompt"] = prompt_by_tid[tid]["user_prompt"]
                rec["system_prompt"] = prompt_by_tid[tid]["system_prompt"]
            unique_gemma_envs[(suite, tid)] = rec

    core_50_envs = []
    band_25_75_envs = []
    all_500_envs = []
    hist_pass8 = Counter()
    core_by_suite = Counter()
    band_by_suite = Counter()
    core_by_family = Counter()
    band_by_family = Counter()

    for (suite, tid), r in sorted(unique_gemma_envs.items()):
        np_ = int(r["n_pass"])
        hist_pass8[np_] += 1
        all_500_envs.append(r)
        key = f"{suite}::{r.get('family')}::d{r.get('difficulty')}"
        gemma_calib[key]["tasks"] += 1
        gemma_calib[key]["pass"] += np_
        gemma_calib[key]["rollouts"] += 8
        gemma_calib[key]["in_band"] += int(2 <= np_ <= 6)
        if 3 <= np_ <= 5:
            core_50_envs.append(r)
            core_by_suite[suite] += 1
            core_by_family[f"{suite}::{r.get('family')}"] += 1
        if 2 <= np_ <= 6:
            band_25_75_envs.append(r)
            band_by_suite[suite] += 1
            band_by_family[f"{suite}::{r.get('family')}"] += 1

    # Export dedicated calibrated RL environment manifests!
    with open(OUT / "CALIBRATED_100_AT_50PCT_ENVS.jsonl", "w") as f:
        for r in core_50_envs:
            f.write(json.dumps(r) + "\n")
    with open(OUT / "CALIBRATED_25_75_ENVS.jsonl", "w") as f:
        for r in band_25_75_envs:
            f.write(json.dumps(r) + "\n")
    with open(OUT / "CALIBRATED_ALL_GEMMA4_ENVS.jsonl", "w") as f:
        for r in all_500_envs:
            f.write(json.dumps(r) + "\n")

    sweet_families = []
    for k, v in sorted(gemma_calib.items()):
        pr = v["pass"] / max(1, v["rollouts"])
        if 0.12 <= pr <= 0.78:
            sweet_families.append({"key": k, **v, "pass_rate": round(pr, 4)})

    report = {
        "calibrated_individual_envs": {
            "total_unique_pass8_envs": len(all_500_envs),
            "core_50pct_3of8_to_5of8": len(core_50_envs),
            "exact_4of8_50pct": hist_pass8[4],
            "band_25_to_75pct_2of8_to_6of8": len(band_25_75_envs),
            "histogram_n_pass_of_8": {f"{k}/8": hist_pass8[k] for k in range(9)},
            "core_50pct_by_suite": dict(core_by_suite),
            "band_25_75_by_suite": dict(band_by_suite),
            "core_50pct_by_family": dict(core_by_family.most_common()),
            "band_25_75_by_family": dict(band_by_family.most_common()),
        },
        "total_rl_tasks_in_master_pool": len(master_tasks),
        "rl_tasks_by_suite": dict(pool_counts),
        "total_rollouts_archived": all_traj_count,
        "sft_datasets": {
            "onpolicy_gemma4_sft": len(onpolicy_sft),
            "teacher_nebius_dsv4_sft": len(teacher_sft),
            "retroenv_chemist_audited_sft": chemist_cnt,
            "combined_kickstart_sft": len(onpolicy_sft) + len(teacher_sft) + chemist_cnt,
        },
        "onpolicy_by_suite": dict(Counter(r["env_suite"] for r in onpolicy_sft)),
        "teacher_by_suite": dict(Counter(r["env_suite"] for r in teacher_sft)),
        "suite_stats": {k: dict(v) for k, v in suite_stats.items()},
        "audits": {
            "halo_schema_errors": halo_schema_errors,
            "chemist_schema_errors": chemist_schema_errs,
            "bixbench_question_overlap": bix_overlap,
            "oracle_b_antihack_checked": len(oracle_b_checks),
            "oracle_b_agreement_rate": round(sum(oracle_b_checks) / len(oracle_b_checks), 4) if oracle_b_checks else None,
        },
        "n_calibrated_sweet_spot_env_cells": len(sweet_families),
        "sweet_spot_cells": sweet_families,
        "total_modal_usd_est": round(sum(float(r.get("est_modal_usd") or 0.0) for r in calib_rows), 4),
        "total_openrouter_api_usd": round(sum(float(r.get("total_api_cost") or 0.0) for r in calib_rows), 4),
    }

    (OUT / "MASTER_REPORT.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
