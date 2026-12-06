"""Run explicit BioLab and MolBio calibration plans with continuously filled slots."""

import argparse
import concurrent.futures
import importlib
import json
import os
import re
import sys
import urllib.request
from contextlib import ExitStack
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
MODEL = "google/gemma-4-26b-a4b-it"


def write_event(event):
    json.dump(event, sys.stdout)
    sys.stdout.write("\n")
    sys.stdout.flush()


def _read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _recorded_seeds(value):
    if isinstance(value, dict):
        found = {value["seed"]} if type(value.get("seed")) is int else set()
        for item in value.values():
            found.update(_recorded_seeds(item))
        return found
    if isinstance(value, list):
        return set().union(*(_recorded_seeds(item) for item in value)) if value else set()
    return set()


def load_plan(path):
    """Validate every planned seed against the lane and existing calibration records."""
    payload = json.loads(path.read_text())
    tasks = payload.get("tasks") if isinstance(payload, dict) else payload
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Plan must contain a nonempty tasks list")
    baseline = _read_jsonl(BASE / "reports/CALIBRATED_25_75_ENVS.jsonl")
    master = json.loads((BASE / "reports/MASTER_REPORT.json").read_text())
    recorded = list(baseline)
    for folder in (BASE / "envs/biolab/runs", BASE / "envs/molbio/runs"):
        for summary in folder.glob("*_summary.jsonl"):
            recorded.extend(_read_jsonl(summary))
    used = _recorded_seeds(recorded) | _recorded_seeds(master)
    planned = set()
    result = []
    for item in tasks:
        if not isinstance(item, dict):
            raise ValueError("Every planned task must be an object")
        suite = item.get("env_suite", item.get("suite"))
        if suite not in ("biolab_broad", "molbio_design_v2"):
            raise ValueError(f"Unsupported suite {suite!r}")
        family = item.get("family", item.get("env_name"))
        seed, difficulty = item.get("seed"), item.get("difficulty")
        if not isinstance(family, str) or re.fullmatch(r"[a-z][a-z0-9_]*", family) is None:
            raise ValueError("Every task needs a valid family name")
        if type(seed) is not int or not 5000 <= seed < 30000:
            raise ValueError("Every planned seed must be within 5000–29999")
        if seed in used or seed in planned:
            raise ValueError(f"Seed {seed} is already calibrated or repeated in the plan")
        if type(difficulty) is not int or difficulty not in (1, 2, 3):
            raise ValueError("Difficulty must be 1, 2 or 3")
        turns = item.get("max_turns", 8 if suite == "biolab_broad" else 10)
        if type(turns) is not int or not 2 <= turns <= 16:
            raise ValueError("max_turns must be an integer within 2–16")
        planned.add(seed)
        result.append(
            {"env_suite": suite, "family": family, "seed": seed, "difficulty": difficulty, "max_turns": turns}
        )
    return result


def _load_runner(path):
    sys.path.insert(0, str(path.parent))
    return importlib.import_module(path.stem)


def _openrouter_balance(key):
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/auth/key",
        headers={"Authorization": f"Bearer {key}"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.load(response)["data"]
    return {name: data.get(name) for name in ("usage", "limit_remaining")}


def _require_exhausted(key, ledger):
    balance = _openrouter_balance(key)
    write_event(balance)
    if balance["limit_remaining"] is not None and float(balance["limit_remaining"]) <= 0:
        return
    if ledger is not None:
        for record in _read_jsonl(ledger):
            if (
                record.get("event") == "openrouter_http_error"
                and record.get("status") == 402
                and record.get("model") == MODEL
            ):
                return
    raise ValueError("GPU calibration requires exhausted OpenRouter credit or a recorded model HTTP 402")


def _append(path, row, key):
    serialized = json.dumps(row)
    if key:
        serialized = serialized.replace(key, "[REDACTED]")
    with path.open("a") as handle:
        handle.write(serialized + "\n")
        handle.flush()


def _save_result(result, task, provider, tag, key):
    suite = task["env_suite"]
    if (
        result["env_suite"] != suite
        or result["seed"] != task["seed"]
        or result["family"] != task["family"]
        or result["difficulty"] != task["difficulty"]
    ):
        raise ValueError("Worker result disagrees with planned task")
    rollouts = result["rollouts"]
    valid = (
        len(rollouts) == 8
        and type(result["n_rollouts"]) is int
        and result["n_rollouts"] == 8
        and {row.get("rollout_idx") for row in rollouts} == set(range(8))
        and all(
            type(row.get("rollout_idx")) is int
            and type(row.get("grade")) is int
            and row["grade"] in (0, 1)
            and row.get("model", "").lower() == MODEL
            and row.get("provider") == provider
            and row.get("env_suite") == suite
            and row.get("family") == task["family"]
            and row.get("seed") == task["seed"]
            and row.get("difficulty") == task["difficulty"]
            and row.get("task_id") == result["task_id"]
            and not row.get("error")
            and row.get("finish_reason")
            in ("max_turns", "no_submit", "xml_answer", "prose_final", "submit_answer", "submit_design")
            and type(row.get("turns")) is int
            and 1 <= row["turns"] <= task["max_turns"]
            for row in rollouts
        )
        and type(result["n_pass"]) is int
        and result["n_pass"] == sum(row["grade"] for row in rollouts)
    )
    summary = {k: v for k, v in result.items() if k != "rollouts"}
    summary.update(
        {
            "model": MODEL,
            "provider": provider,
            "reasoning_effort": "low",
            "max_turns": task["max_turns"],
            "calibration_valid": valid,
        }
    )
    folder_name, prefix = ("biolab", "biolab") if suite == "biolab_broad" else ("molbio", "molbio")
    folder = BASE / "envs" / folder_name / "runs"
    folder.mkdir(parents=True, exist_ok=True)
    for row in rollouts:
        _append(folder / f"{prefix}_{tag}_trajectories.jsonl", row, key)
        if row["grade"] == 1 and row["finish_reason"] in ("submit_answer", "submit_design"):
            sft = {
                name: row[name]
                for name in (
                    "task_id",
                    "env_suite",
                    "family",
                    "difficulty",
                    "model",
                    "provider",
                    "reward",
                    "turns",
                    "tools",
                )
            }
            sft["prompt"] = row["messages"]
            _append(folder / f"{prefix}_{tag}_winning_sft.jsonl", sft, key)
    _append(folder / f"{prefix}_{tag}_summary.jsonl", summary, key)
    write_event(
        {
            "task_id": result["task_id"],
            "n_pass": result["n_pass"],
            "calibration_valid": valid,
            "total_api_cost": result["total_api_cost"],
            "est_modal_usd": result["est_modal_usd"],
        }
    )


def _collect_result(future, task, args, key):
    try:
        result = future.result()
    except Exception as error:
        error_type = type(error).__name__
        _append(
            args.plan.with_suffix(".failures.jsonl"),
            {**task, "error_type": error_type, "error": str(error)},
            key,
        )
        write_event({**task, "error_type": error_type})
        return
    _save_result(result, task, args.provider, args.tag, key)


def run_batch(tasks, args):
    gpu = args.provider != "openrouter"
    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not openrouter_key:
        raise ValueError("OPENROUTER_API_KEY must be supplied through the environment")
    if gpu:
        key = os.environ.get("MODAL_VLLM_API_KEY", "")
        if not key:
            raise ValueError("MODAL_VLLM_API_KEY must be supplied through the environment for GPU calibration")
        if not args.provider.startswith("https://"):
            raise ValueError("GPU provider must be an HTTPS chat-completion base URL")
        if not 16 <= args.concurrency <= 24 or len(tasks) < 16:
            raise ValueError("GPU batches require 16–24 concurrent tasks and at least 16 planned tasks")
        _require_exhausted(openrouter_key, args.exhaustion_ledger)
    else:
        key = openrouter_key
    base_url = args.provider if gpu else "https://openrouter.ai/api/v1"
    runners = {}
    if any(task["env_suite"] == "biolab_broad" for task in tasks):
        runners["biolab_broad"] = _load_runner(BASE / "envs/biolab/run_biolab_broad_modal.py")
    if any(task["env_suite"] == "molbio_design_v2" for task in tasks):
        runners["molbio_design_v2"] = _load_runner(BASE / "envs/molbio/molbio_design_v2_modal.py")
    pending = {}
    remaining = iter(tasks)
    with ExitStack() as stack:
        for runner in runners.values():
            stack.enter_context(runner.app.run())
        app_ids = {suite: runner.app.app_id for suite, runner in runners.items()}
        args.plan.with_suffix(".apps.json").write_text(json.dumps(app_ids, indent=2) + "\n")
        write_event({"worker_app_ids": app_ids})
        executor = stack.enter_context(concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency))
        exhausted = False
        try:
            while pending or not exhausted:
                while len(pending) < args.concurrency and not exhausted:
                    task = next(remaining, None)
                    if task is None:
                        exhausted = True
                        break
                    runner = runners[task["env_suite"]]
                    function = (
                        runner.run_biolab_task if task["env_suite"] == "biolab_broad" else runner.run_molbio_v2_task
                    )
                    family_key = "family" if task["env_suite"] == "biolab_broad" else "env_name"
                    call = function.spawn(
                        **{family_key: task["family"]},
                        difficulty=task["difficulty"],
                        seed=task["seed"],
                        n_rollouts=8,
                        provider=args.provider,
                        base_url=base_url,
                        api_key=key,
                        model=MODEL,
                        temperature=0.7,
                        max_turns=task["max_turns"],
                        reasoning_effort="low",
                    )
                    pending[executor.submit(call.get)] = (task, call)
                if gpu and exhausted and len(pending) <= 2:
                    for future, (task, call) in pending.items():
                        if future.done():
                            _collect_result(future, task, args, key)
                        else:
                            call.cancel(terminate_containers=True)
                            _append(args.plan.with_suffix(".cancelled.jsonl"), {**task, "reason": "gpu_tail"}, key)
                    pending.clear()
                    break
                if not pending:
                    break
                completed, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in completed:
                    task, call = pending.pop(future)
                    _collect_result(future, task, args, key)
        finally:
            for _task, call in pending.values():
                call.cancel(terminate_containers=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--provider", default="openrouter")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--exhaustion-ledger", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if re.fullmatch(r"remy_[a-z0-9_]+", args.tag) is None:
        parser.error("tag must start with remy_ and contain lowercase letters, digits or underscores")
    if not 1 <= args.concurrency <= 24:
        parser.error("concurrency must be within 1–24")
    tasks = load_plan(args.plan)
    write_event(
        {
            "tasks": len(tasks),
            "seed_min": min(t["seed"] for t in tasks),
            "seed_max": max(t["seed"] for t in tasks),
        }
    )
    if not args.validate_only:
        run_batch(tasks, args)


if __name__ == "__main__":
    main()
