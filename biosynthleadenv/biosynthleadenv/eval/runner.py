"""The eval suite runner.

Runs a split (or a single task) against an inference client, writes artifacts, and
aggregates.  Episodes can run in a process pool with one environment per worker, which is
how the COBRApy thread-safety constraint is respected while still getting parallelism.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

from biosynthleadenv.env import Environment
from biosynthleadenv.eval.aggregate import aggregate
from biosynthleadenv.eval.artifacts import RunStore
from biosynthleadenv.inference.client import DEFAULT_TIMEOUT, InferenceClient
from biosynthleadenv.inference.rollout import DEFAULT_SYSTEM_PROMPT, run_episode
from biosynthleadenv.inference.stub import StubClient

DEFAULT_RUNS_ROOT = "runs"


@dataclass
class EvalConfig:
    """Everything that defines one eval run."""

    split: str = "val"
    limit: int | None = None
    task_ids: tuple[str, ...] = ()
    endpoint: str | None = None
    model: str | None = None
    stub: bool = False
    workers: int = 1
    temperature: float = 0.2
    max_tokens: int = 2048
    seed: int | None = 1234
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    request_timeout_s: float = DEFAULT_TIMEOUT
    max_turns: int | None = None
    release: str = "v1"
    tasks_dir: str = "tasks"
    runs_root: str = DEFAULT_RUNS_ROOT
    resume: bool = False
    episode_timeout_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = dict(self.__dict__)
        payload["system_prompt_preview"] = self.system_prompt[:160]
        payload.pop("system_prompt", None)
        return payload


def build_client(config: EvalConfig):
    """Either the stub or a real OpenAI-compatible client."""
    if config.stub or not config.endpoint:
        return StubClient()
    return InferenceClient(
        endpoint=config.endpoint,
        model=config.model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        seed=config.seed,
        timeout=config.request_timeout_s,
    )


def _select_tasks(environment: Environment, config: EvalConfig, done: set[str]):
    if config.task_ids:
        tasks = [environment.task(task_id, split=config.split) for task_id in config.task_ids]
    else:
        tasks = list(environment.tasks(config.split))
    tasks = [task for task in tasks if task.task_id not in done]
    if config.limit is not None:
        tasks = tasks[: config.limit]
    return tasks


def run_eval(config: EvalConfig, *, run_id: str | None = None) -> dict[str, Any]:
    """Run an eval suite and return the aggregated summary."""
    environment = Environment.load(release=config.release, tasks_dir=config.tasks_dir)
    identifier = run_id or time.strftime("%Y%m%d-%H%M%S")
    store = RunStore.open(
        config.runs_root,
        identifier,
        fingerprint=environment.fingerprint(),
        config=config.to_dict(),
        resume=config.resume,
    )
    done = store.completed_task_ids() if config.resume else set()
    tasks = _select_tasks(environment, config, done)

    started = time.time()
    # Episodes are persisted as they finish, not buffered to the end: a long run that is
    # interrupted must still be resumable, and `--resume` reads this file to decide what
    # is already done.
    records: list[dict[str, Any]] = []
    if config.workers > 1 and len(tasks) > 1:
        for record in _run_parallel(config, [task.task_id for task in tasks]):
            records.append(record)
            store.append_episode(dict(record))
    else:
        client = build_client(config)
        for task in tasks:
            record = _run_one(environment, client, task.task_id, config)
            records.append(record)
            store.append_episode(dict(record))

    elapsed = time.time() - started
    episodes = store.episodes()
    summary = aggregate(episodes, environment.report_header())
    summary["run_id"] = identifier
    summary["split"] = config.split
    summary["wall_clock_s"] = round(elapsed, 3)
    summary["episodes_per_minute"] = (
        round(len(records) / (elapsed / 60.0), 3) if elapsed > 0 and records else None
    )
    summary["workers"] = config.workers
    summary["resumed"] = bool(config.resume and done)
    summary["artifacts"] = str(store.directory)
    summary["budget_headroom_note"] = (
        "If the median headroom is below "
        f"{environment.manifest['eval']['min_budget_headroom_calls']} calls, raise "
        "session.max_tool_calls in the manifest and record the change."
    )
    store.write_summary(summary)
    return summary


def _run_one(
    environment: Environment,
    client: Any,
    task_id: str,
    config: EvalConfig,
) -> dict[str, Any]:
    """One episode, with its report attached for aggregation."""
    task = environment.task(task_id, split=config.split)
    if hasattr(client, "reset"):
        client.reset()
    session = environment.make_session(task)
    result = run_episode(
        session,
        client,
        system_prompt=config.system_prompt,
        deadline_s=config.episode_timeout_s,
        max_turns=config.max_turns,
    )
    record = result.to_dict()
    report = session.report
    record["report"] = report.to_dict() if report else None
    record["submission"] = (
        report.submission.to_dict() if report and report.submission else None
    )
    return record


# ------------------------------------------------------------------ process pool
_WORKER_STATE: dict[str, Any] = {}


def _worker_init(release: str, tasks_dir: str) -> None:
    """One environment — and therefore one COBRApy model — per worker process."""
    _WORKER_STATE["environment"] = Environment.load(release=release, tasks_dir=tasks_dir)


def _worker_run(task_id: str, config: EvalConfig) -> dict[str, Any]:
    environment = _WORKER_STATE["environment"]
    client = build_client(config)
    return _run_one(environment, client, task_id, config)


def _run_parallel(config: EvalConfig, task_ids: list[str]) -> Iterator[dict[str, Any]]:
    """Yield episode records as workers finish them, so the caller can persist each one."""
    with ProcessPoolExecutor(
        max_workers=config.workers,
        initializer=_worker_init,
        initargs=(config.release, config.tasks_dir),
    ) as pool:
        futures = {pool.submit(_worker_run, task_id, config): task_id for task_id in task_ids}
        for future in as_completed(futures):
            yield future.result()


def replay_submission(
    environment: Environment,
    task_id: str,
    submission: dict[str, Any] | None,
    *,
    split: str | None = None,
) -> dict[str, Any]:
    """Re-score a stored submission — the first rung of the zero-score triage ladder."""
    from biosynthleadenv.verifier.types import Submission

    task = environment.task(task_id, split=split)
    parsed = Submission.from_dict(submission) if submission else None
    return environment.verifier.verify(task, parsed).to_dict()


def replay_reference_solution(
    environment: Environment,
    task_id: str,
    *,
    index: int = 0,
    split: str | None = None,
) -> dict[str, Any]:
    """Replay one of a task's reference solutions through the live verifier.

    This is triage step 1 for a zero score: if a reference solution still passes, the
    environment is sound and the finding is about the model or the integration.
    """
    from biosynthleadenv.verifier.types import Step, Submission

    task = environment.task(task_id, split=split)
    if not task.private.reference_solutions:
        raise ValueError(f"task {task_id} ships no reference solutions")
    reference = task.private.reference_solutions[index]
    submission = Submission(
        starting_bigg_id=reference.starting_bigg_id,
        pathway=tuple(Step(rxn_id=rxn_id) for rxn_id in reference.rxn_ids),
        final_smiles=reference.final_smiles,
    )
    report = environment.verifier.verify(task, submission)
    return {
        "task_id": task_id,
        "reference_index": index,
        "passes": all(report.gates.values()),
        "reward": report.reward,
        "bucket": report.bucket,
        "gates": report.gates,
        "reason": str(report.reason) if report.reason else None,
        "interpretation": (
            "reference solution still passes: the environment is sound and a zero score "
            "is a model or integration result"
            if all(report.gates.values())
            else "reference solution no longer passes: this is an environment regression, "
            "not a model result"
        ),
    }
