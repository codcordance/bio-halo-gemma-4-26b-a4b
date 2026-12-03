"""End-to-end task generation: enumerate, calibrate, assemble, split, fit, write.

Writes the task sets, the generation report, the reward-scale overlay and the rung-switch
overlay.  The two overlays live inside the release directory so the manifest the verifier
loads carries the fitted scales and the measured rung without anyone hand-editing the
authored YAML.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from biosynthleadenv.assets.release import AssetRelease
from biosynthleadenv.generate.reward_fit import fit_reward_scales
from biosynthleadenv.generate.tasks import GenerationResult, TaskGenerator, make_fixed_target_task
from biosynthleadenv.manifest.loader import REWARD_FIT_FILENAME, RUNG_SWITCH_FILENAME
from biosynthleadenv.tasks.records import TaskRecord
from biosynthleadenv.tasks.store import write_tasks

GENERATION_REPORT = "GENERATION_REPORT.json"
MAX_FIXED_TARGET_TASKS = 40


def run_generation(
    release: AssetRelease,
    manifest: Any,
    *,
    out_dir: str | Path = "tasks",
    node_cap: int | None = None,
    max_fba_per_panel: int = 200,
    max_tasks_per_panel: int = 200,
    recovery_fba: int = 150,
    write_overlays: bool = True,
) -> dict[str, Any]:
    """Generate every task set and write it to ``out_dir``."""
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)

    generator = TaskGenerator(release, manifest)
    result: GenerationResult = generator.generate(
        node_cap=node_cap,
        max_fba_per_panel=max_fba_per_panel,
        max_tasks_per_panel=max_tasks_per_panel,
    )
    recovery, recovery_report = generator.generate_recovery(max_fba=recovery_fba)
    result.recovery = recovery
    result.report["recovery"] = recovery_report

    fixed_target = _fixed_target_tasks(result, manifest)
    result.report["fixed_target"] = {
        "tasks": len(fixed_target),
        "mode": "checks 1-4 plus exact target-molecule match; checks 5-6 disabled",
    }

    fit = fit_reward_scales(result.tasks.get("train", []), manifest)
    result.report["reward_fit"] = fit.diagnostics

    counts: dict[str, int] = {}
    for split, tasks in result.tasks.items():
        counts[split] = write_tasks(output / f"tasks_{split}.jsonl", tasks)
    counts["recovery"] = write_tasks(output / "tasks_recovery.jsonl", recovery)
    counts["fixed_target"] = write_tasks(output / "tasks_fixed_target.jsonl", fixed_target)
    result.report["written"] = counts
    result.report["achieved_vs_target"] = {
        split: {
            "achieved": counts.get(split, 0),
            "target": int(manifest["generator"]["target_sizes"].get(split, 0))
            if split in ("train", "val", "test")
            else None,
            "floor": int(manifest["generator"]["floors"].get(split, 0)),
            "underpowered": counts.get(split, 0)
            < int(manifest["generator"]["floors"].get(split, 0)),
        }
        for split in ("train", "val", "test", "recovery")
    }

    if write_overlays:
        _write_overlays(release, result, fit)

    (output / GENERATION_REPORT).write_text(
        json.dumps(result.report, indent=1, sort_keys=True, default=str), encoding="utf-8"
    )
    return result.report


def _fixed_target_tasks(result: GenerationResult, manifest: Any) -> list[TaskRecord]:
    """Derive fixed-target variants from design tasks that have reference solutions."""
    if not bool(manifest["fixed_target"]["enabled"]):
        return []
    source: list[TaskRecord] = [
        task
        for split in ("val", "test", "train")
        for task in result.tasks.get(split, [])
    ]
    derived: list[TaskRecord] = []
    for task in source[:MAX_FIXED_TARGET_TASKS]:
        if not task.private.reference_solutions:
            continue
        derived.append(
            make_fixed_target_task(
                task,
                target_smiles=task.private.reference_solutions[0].final_smiles,
                manifest=manifest,
            )
        )
    return derived


def _write_overlays(release: AssetRelease, result: GenerationResult, fit: Any) -> None:
    """Write the reward-fit and rung-switch overlays into the release directory."""
    directory = Path(release.directory)
    (directory / REWARD_FIT_FILENAME).write_text(
        yaml.safe_dump(fit.to_yaml_mapping(), sort_keys=True), encoding="utf-8"
    )
    (directory / RUNG_SWITCH_FILENAME).write_text(
        yaml.safe_dump(
            {
                "rung": result.rung,
                "rung_reason": result.rung_reason,
                "measured_ood_fraction": result.report["ood"]["pooled"].get("ood_fraction"),
                "decided_by": "biosynthlead tasks generate",
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
