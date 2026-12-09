#!/usr/bin/env python3
"""Publish unified global_step (0 -> 55) Stage 3 Online Env-GRPO metrics & W&B Report.

Stitches:
  - global_step 1..10  from Run #1 (0659c1ad, stage3_env_grpo_metrics.json)
  - global_step 11..55 from Run #2 (9527ef25, stage3_ludo_step10to55_metrics.json, local step + 10)
  - In-training stratified eval (seed=142) at global_step = 10, 20, 30, 40, 50, 55
  - Held-out & external OOD benchmarks at global_step = 0 (SFT), 10, 30, 50, 55 (with Base reference)

Usage:
  uv run --no-project --with wandb --with wandb-workspaces python3 bio_posttrain/reports/build_wandb_stage3_report.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

REPORTS_DIR = Path(__file__).resolve().parent
ENTITY = os.environ.get("WANDB_ENTITY", "remy-siahaan")
PROJECT = os.environ.get("WANDB_PROJECT", "halo")


def _load_env_if_needed() -> None:
    if os.environ.get("WANDB_API_KEY"):
        return
    env_file = Path.home() / ".env.bixbench"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k == "WANDB_API_KEY" and v:
                os.environ["WANDB_API_KEY"] = v
                break


def _rolling_mean(series: list[float | None], idx: int, window: int = 5) -> float | None:
    vals = [x for x in series[max(0, idx - window + 1) : idx + 1] if x is not None]
    return sum(vals) / len(vals) if vals else None


def build_unified_series() -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]], dict[int, dict[str, Any]], dict[str, float]]:
    r1 = json.loads((REPORTS_DIR / "stage3_env_grpo_metrics.json").read_text(encoding="utf-8"))
    r2 = json.loads((REPORTS_DIR / "stage3_ludo_step10to55_metrics.json").read_text(encoding="utf-8"))
    summary = json.loads((REPORTS_DIR / "POSTTRAIN_EVAL_SUMMARY.json").read_text(encoding="utf-8"))

    # 1. Stitched train steps: global_step 1..10 (Run #1) + 11..55 (Run #2)
    stitched: list[dict[str, Any]] = []
    for row in r1["train_steps"][:10]:
        stitched.append({
            "global_step": int(row["step"]),
            "source_run": "run1_0659c1ad",
            "molbio_fix": 0,
            "reward": row.get("reward"),
            "verified_pass_pct": (row["verified_pass"] * 100.0) if row.get("verified_pass") is not None else None,
            "submitted_via_tool_pct": (row["submitted_via_tool"] * 100.0) if row.get("submitted_via_tool") is not None else None,
            "truncation_rate_pct": (row["truncation_rate"] * 100.0) if row.get("truncation_rate") is not None else None,
            "biolab_reward": row.get("biolab_reward"),
            "molbio_reward": row.get("molbio_reward"),
            "retrogen_reward": row.get("retrogen_reward"),
            "entropy": row.get("entropy"),
            "is_ratio_mean": row.get("is_ratio_mean"),
            "grad_norm": row.get("grad_norm"),
            "learning_rate": row.get("learning_rate"),
        })
    for row in r2["train_steps"]:
        stitched.append({
            "global_step": int(row["global_step"]),
            "source_run": "run2_9527ef25",
            "molbio_fix": 1,
            "reward": row.get("reward"),
            "verified_pass_pct": (row["verified_pass"] * 100.0) if row.get("verified_pass") is not None else None,
            "submitted_via_tool_pct": (row["submitted_via_tool"] * 100.0) if row.get("submitted_via_tool") is not None else None,
            "truncation_rate_pct": (row["truncation_rate"] * 100.0) if row.get("truncation_rate") is not None else None,
            "biolab_reward": row.get("biolab_reward"),
            "molbio_reward": row.get("molbio_reward"),
            "retrogen_reward": row.get("retrogen_reward"),
            "entropy": row.get("entropy"),
            "is_ratio_mean": row.get("is_ratio_mean"),
            "grad_norm": row.get("grad_norm"),
            "learning_rate": row.get("learning_rate"),
        })

    # Add 5-step rolling smoothed metrics
    for field in ("reward", "verified_pass_pct", "submitted_via_tool_pct", "truncation_rate_pct", "biolab_reward", "molbio_reward", "retrogen_reward"):
        raw_vals = [r[field] for r in stitched]
        for i, r in enumerate(stitched):
            r[f"{field}_ma5"] = _rolling_mean(raw_vals, i, window=5)

    # 2. Seed-142 in-training evals (global_step 10, 20, 30, 40, 50, 55)
    eval_s142: dict[int, dict[str, Any]] = {}
    for key, ev in r2["evals_seed142"].items():
        gstep = int(key.split("_")[1])
        eval_s142[gstep] = {
            "eval_seed142/reward": ev["eval_reward"],
            "eval_seed142/verified_pass_pct": ev["verified_pass"] * 100.0,
            "eval_seed142/submitted_via_tool_pct": ev["submitted_via_tool"] * 100.0,
            "eval_seed142/truncation_rate_pct": ev["truncation_rate"] * 100.0,
            "eval_seed142/biolab_reward": ev["biolab_reward"],
            "eval_seed142/molbio_reward": ev["molbio_reward"],
            "eval_seed142/retrogen_reward": ev["retrogen_reward"],
            "eval_seed142/biolab_trunc_pct": ev["biolab_trunc"] * 100.0,
            "eval_seed142/molbio_trunc_pct": ev["molbio_trunc"] * 100.0,
            "eval_seed142/retrogen_trunc_pct": ev["retrogen_trunc"] * 100.0,
        }

    # 3. Held-out & OOD external benchmarks aligned on global_step = 0 (SFT), 10, 30, 50, 55
    b = summary["benchmarks"]
    base_ref = {
        "base/biolab_heldout_pct": b["biolab_heldout_primary_3seed"]["base"]["mean_pct"],
        "base/molbio_heldout_pct": b["molbio_heldout_18x3"]["base"]["pct"],
        "base/retrogen_heldout_pct": b["retrogen_heldout_18x3"]["base"]["pct"],
        "base/retrobench150_pct": b["retrobench_150_official_test_targets"]["base"]["pct"],
        "base/labbench_overall_pct": b["labbench_ood_1460"]["base"]["overall_pct"],
    }

    heldout_by_step: dict[int, dict[str, Any]] = {
        0: {
            "heldout/biolab_pct": b["biolab_heldout_primary_3seed"]["stage1_sft"]["mean_pct"],
            "heldout/molbio_pct": b["molbio_heldout_18x3"]["stage1_sft"]["pct"],
            "heldout/retrogen_pct": b["retrogen_heldout_18x3"]["stage1_sft"]["pct"],
            "ood/retrobench150_pct": b["retrobench_150_official_test_targets"]["stage1_sft"]["pct"],
            "ood/labbench_overall_pct": b["labbench_ood_1460"]["stage1_sft"]["overall_pct"],
        },
    }
    step_key_map = [
        (10, "stage3_online_env_grpo_step10"),
        (30, "stage3_online_env_grpo_step30"),
        (50, "stage3_online_env_grpo_step50"),
        (55, "stage3_online_env_grpo_step55"),
    ]
    for gstep, key in step_key_map:
        pt: dict[str, Any] = {}
        if key in b["biolab_heldout_primary_3seed"]:
            pt["heldout/biolab_pct"] = b["biolab_heldout_primary_3seed"][key]["mean_pct"]
        if key in b["molbio_heldout_18x3"]:
            pt["heldout/molbio_pct"] = b["molbio_heldout_18x3"][key]["pct"]
        if key in b["retrogen_heldout_18x3"]:
            pt["heldout/retrogen_pct"] = b["retrogen_heldout_18x3"][key]["pct"]
        if key in b["retrobench_150_official_test_targets"]:
            pt["ood/retrobench150_pct"] = b["retrobench_150_official_test_targets"][key]["pct"]
        if key in b["labbench_ood_1460"]:
            pt["ood/labbench_overall_pct"] = b["labbench_ood_1460"][key]["overall_pct"]
        if pt:
            heldout_by_step[gstep] = pt

    return stitched, eval_s142, heldout_by_step, base_ref


def log_unified_wandb_run(
    stitched: list[dict[str, Any]],
    eval_s142: dict[int, dict[str, Any]],
    heldout_by_step: dict[int, dict[str, Any]],
    base_ref: dict[str, float],
) -> tuple[str, str]:
    import wandb

    run = wandb.init(
        entity=ENTITY,
        project=PROJECT,
        name="stage3-online-env-grpo-unified-0to55",
        job_type="stage3-unified-report",
        tags=["stage3", "online-env-grpo", "unified-0to55", "gemma-4-26b-a4b"],
        config={
            "base_model": "google/gemma-4-26B-A4B-it",
            "stage1_sft": "hackhalogemmabio/gemma-4-26b-a4b-bio-halo@aa3b345f",
            "stage3_repo": "hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3",
            "tags": ["step-10", "step-20", "step-30", "step-40", "step-50", "step-55"],
            "run1_id": "0659c1ad",
            "run2_id": "9527ef25",
            "step_alignment": "global_step 1..10 from run1 + global_step 11..55 from run2 (local_step + 10)",
            "heldout_steps_evaluated": sorted(heldout_by_step.keys()),
        },
    )

    wandb.define_metric("global_step")
    wandb.define_metric("*", step_metric="global_step")

    train_by_step = {r["global_step"]: r for r in stitched}
    all_steps = sorted(set([0]) | set(train_by_step.keys()) | set(eval_s142.keys()) | set(heldout_by_step.keys()))

    for gstep in all_steps:
        payload: dict[str, Any] = {"global_step": gstep}
        # Constant Base reference lines across 0..55 for easy visual comparison
        if gstep in heldout_by_step:
            payload.update(base_ref)
            payload.update(heldout_by_step[gstep])
        if gstep in train_by_step:
            t = train_by_step[gstep]
            for k in (
                "reward",
                "reward_ma5",
                "verified_pass_pct",
                "verified_pass_pct_ma5",
                "submitted_via_tool_pct",
                "submitted_via_tool_pct_ma5",
                "truncation_rate_pct",
                "truncation_rate_pct_ma5",
                "biolab_reward",
                "biolab_reward_ma5",
                "molbio_reward",
                "molbio_reward_ma5",
                "retrogen_reward",
                "retrogen_reward_ma5",
                "entropy",
                "is_ratio_mean",
                "grad_norm",
                "learning_rate",
                "molbio_fix",
            ):
                if t.get(k) is not None:
                    payload[f"train/{k}"] = t[k]
        if gstep in eval_s142:
            payload.update(eval_s142[gstep])
        wandb.log(payload)

    # Log comparative benchmark table
    cols = ["Stage / Checkpoint", "Global Step", "BioLab Held-Out (%)", "MolBio Held-Out (%)", "RetroGen Held-Out (%)", "RetroBench-150 (%)", "LAB-Bench OOD (%)"]
    table_rows = [
        [
            "Base (gemma-4-26B-A4B-it)",
            -1,
            base_ref["base/biolab_heldout_pct"],
            base_ref["base/molbio_heldout_pct"],
            base_ref["base/retrogen_heldout_pct"],
            base_ref["base/retrobench150_pct"],
            base_ref["base/labbench_overall_pct"],
        ]
    ]
    labels = {0: "Stage 1 SFT (EP=8)", 10: "Stage 3 Online Env-GRPO @step-10", 30: "Stage 3 Online Env-GRPO @step-30", 50: "Stage 3 Online Env-GRPO @step-50", 55: "Stage 3 Online Env-GRPO @step-55"}
    for gs in sorted(heldout_by_step.keys()):
        h = heldout_by_step[gs]
        table_rows.append([
            labels.get(gs, f"Stage 3 @step-{gs}"),
            gs,
            h.get("heldout/biolab_pct"),
            h.get("heldout/molbio_pct"),
            h.get("heldout/retrogen_pct"),
            h.get("ood/retrobench150_pct"),
            h.get("ood/labbench_overall_pct"),
        ])
    wandb.log({"benchmark_progression_table": wandb.Table(columns=cols, data=table_rows)})

    run_id = run.id
    run_url = run.url
    wandb.finish()
    return run_id, run_url


def create_wandb_report(unified_run_id: str, heldout_by_step: dict[int, dict[str, Any]], base_ref: dict[str, float]) -> str:
    import wandb_workspaces.reports.v2 as wr

    runset = wr.Runset(
        entity=ENTITY,
        project=PROJECT,
        name="Stage 3 Unified (global_step 0 -> 55)",
        filters=f"Name == 'stage3-online-env-grpo-unified-0to55' and ID == '{unified_run_id}'",
    )

    evaluated_steps_str = ", ".join(f"step-{s}" if s > 0 else "step-0 (SFT)" for s in sorted(heldout_by_step.keys()))

    # Build clean markdown table of held-out / OOD results
    md_lines = [
        "| Stage / Checkpoint | BioLab Held-Out (54 eps) | MolBio Held-Out (54 eps) | RetroGen Held-Out (54 eps) | RetroBench-150 Official Test | LAB-Bench OOD (1,460 Qs) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| **Base (`gemma-4-26B-A4B-it`)** | `{base_ref['base/biolab_heldout_pct']:.2f}%` | `{base_ref['base/molbio_heldout_pct']:.2f}%` | `{base_ref['base/retrogen_heldout_pct']:.2f}%` | `{base_ref['base/retrobench150_pct']:.2f}%` | `{base_ref['base/labbench_overall_pct']:.2f}%` |",
    ]
    labels = {0: "**Stage 1 SFT (`EP=8`)**", 10: "**Stage 3 `@step-10`**", 30: "**Stage 3 `@step-30`**", 50: "**Stage 3 `@step-50`**", 55: "**Stage 3 `@step-55`**"}
    def _fmt(v: float | None) -> str:
        return f"**`{v:.2f}%`**" if v is not None else "*pending*"
    for gs in sorted(heldout_by_step.keys()):
        h = heldout_by_step[gs]
        md_lines.append(
            f"| {labels.get(gs, f'Stage 3 @step-{gs}')} | {_fmt(h.get('heldout/biolab_pct'))} | {_fmt(h.get('heldout/molbio_pct'))} | {_fmt(h.get('heldout/retrogen_pct'))} | {_fmt(h.get('ood/retrobench150_pct'))} | {_fmt(h.get('ood/labbench_overall_pct'))} |"
        )

    report = wr.Report(
        entity=ENTITY,
        project=PROJECT,
        title="Gemma 4 26B-A4B Bio-Chem Post-Training: Stage 3 Online Environmental GRPO (Steps 0 -> 55)",
        description="Unified global_step (0 -> 55) progression across BioLab, MolBio, RetroGen, RetroBench-150, and LAB-Bench OOD using Halo 1.3.0 Full-Param EP=4 Online Env-GRPO.",
        blocks=[
            wr.H1("Executive Summary"),
            wr.MarkdownBlock(
                "This report tracks our **Halo 1.3.0 Full-Parameter Online Environmental GRPO (`EP=4`, `bf16`, `AdamWBF16`)** post-training of **`google/gemma-4-26B-A4B-it`** starting from **Stage 1 SFT** (`hackhalogemmabio/gemma-4-26b-a4b-bio-halo@aa3b345f`).\n\n"
                "- **Weights (tagged checkpoints `step-10`, `step-20`, `step-30`, `step-40`, `step-50`, `step-55`):** `https://huggingface.co/hackhalogemmabio/gemma-4-26b-a4b-bio-halo-stage3`\n"
                "- **Raw training runs stitched cleanly on `global_step` (`0 -> 55`):**\n"
                "  - `global_step 1..10`: Run #1 (`0659c1ad`, `lr=5e-7`, NCCL parity `0.017 nats`)\n"
                "  - `global_step 11..55`: Run #2 (`9527ef25`, `lr=3.5e-7`, `seed=142`, MolBio `all_pass` verifier fix active, NCCL parity `0.003 nats`, 3,114 live rollouts, 0 OOMs)\n"
                f"- **Held-out & OOD checkpoints logged so far:** {evaluated_steps_str}\n\n"
                + "\n".join(md_lines)
            ),
            wr.H2("1. Held-Out & External OOD Progression (global_step 0 = SFT -> 55)"),
            wr.PanelGrid(
                runsets=[runset],
                panels=[
                    wr.LinePlot(
                        title="In-Distribution Held-Out Suites (% Pass, 3 seeds = 54 eps each)",
                        x="global_step",
                        y=["heldout/biolab_pct", "heldout/molbio_pct", "heldout/retrogen_pct", "base/biolab_heldout_pct", "base/molbio_heldout_pct", "base/retrogen_heldout_pct"],
                    ),
                    wr.LinePlot(
                        title="External OOD Benchmarks: RetroBench-150 & LAB-Bench 1,460 (%)",
                        x="global_step",
                        y=["ood/retrobench150_pct", "ood/labbench_overall_pct", "base/retrobench150_pct", "base/labbench_overall_pct"],
                    ),
                ],
            ),
            wr.H2("2. In-Training Stratified Eval (seed=142, 39 Rollouts Across BioLab / MolBio / RetroGen)"),
            wr.PanelGrid(
                runsets=[runset],
                panels=[
                    wr.LinePlot(
                        title="Stratified Eval: Verified Pass %, Submit %, Truncation % (step-10 -> step-55)",
                        x="global_step",
                        y=["eval_seed142/verified_pass_pct", "eval_seed142/submitted_via_tool_pct", "eval_seed142/truncation_rate_pct"],
                    ),
                    wr.LinePlot(
                        title="Stratified Eval: Reward by Domain (BioLab, MolBio, RetroGen)",
                        x="global_step",
                        y=["eval_seed142/reward", "eval_seed142/biolab_reward", "eval_seed142/molbio_reward", "eval_seed142/retrogen_reward"],
                    ),
                ],
            ),
            wr.H2("3. Unified Live Training Trajectory (global_step 1 -> 55, 64 Episodes/Step)"),
            wr.PanelGrid(
                runsets=[runset],
                panels=[
                    wr.LinePlot(
                        title="Training Reward & 5-Step Moving Average (global_step 1 -> 55)",
                        x="global_step",
                        y=["train/reward_ma5", "train/reward"],
                    ),
                    wr.LinePlot(
                        title="Training Pass %, Submit %, Truncation % (5-Step MA)",
                        x="global_step",
                        y=["train/verified_pass_pct_ma5", "train/submitted_via_tool_pct_ma5", "train/truncation_rate_pct_ma5"],
                    ),
                    wr.LinePlot(
                        title="Per-Domain Training Reward (5-Step MA, MolBio fix at step 11)",
                        x="global_step",
                        y=["train/biolab_reward_ma5", "train/molbio_reward_ma5", "train/retrogen_reward_ma5"],
                    ),
                    wr.LinePlot(
                        title="Policy Stability: Entropy & Importance Sampling Ratio",
                        x="global_step",
                        y=["train/entropy", "train/is_ratio_mean"],
                    ),
                ],
            ),
        ],
    )
    report.save()
    return report.url


def main() -> None:
    _load_env_if_needed()
    stitched, eval_s142, heldout_by_step, base_ref = build_unified_series()
    run_id, run_url = log_unified_wandb_run(stitched, eval_s142, heldout_by_step, base_ref)
    print(f"UNIFIED_RUN_ID={run_id}")
    print(f"UNIFIED_RUN_URL={run_url}")
    report_url = create_wandb_report(run_id, heldout_by_step, base_ref)
    print(f"WANDB_REPORT_URL={report_url}")
    meta = {
        "unified_run_id": run_id,
        "unified_run_url": run_url,
        "wandb_report_url": report_url,
        "heldout_steps_logged": sorted(heldout_by_step.keys()),
    }
    (REPORTS_DIR / "wandb_stage3_report_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
