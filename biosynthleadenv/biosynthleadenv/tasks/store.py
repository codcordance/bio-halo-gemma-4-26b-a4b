"""Reading and writing task sets as JSONL."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

from biosynthleadenv.tasks.records import TaskRecord


class TaskStoreError(RuntimeError):
    """Raised when a task set is missing or malformed."""


def write_tasks(path: str | Path, tasks: Iterable[TaskRecord]) -> int:
    """Write tasks as one JSON object per line.  Returns the number written."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as handle:
        for task in tasks:
            handle.write(json.dumps(task.to_dict(), sort_keys=True) + "\n")
            count += 1
    return count


def iter_tasks(path: str | Path) -> Iterator[TaskRecord]:
    """Stream tasks from a JSONL file."""
    target = Path(path)
    if not target.is_file():
        raise TaskStoreError(
            f"task set not found: {target}. Run `biosynthlead tasks generate` first."
        )
    with target.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield TaskRecord.from_dict(json.loads(line))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise TaskStoreError(
                    f"{target}:{number} is not a valid task record: {exc}"
                ) from exc


def load_tasks(path: str | Path) -> list[TaskRecord]:
    """Load an entire task set."""
    return list(iter_tasks(path))


def read_task(path: str | Path, task_id: str) -> TaskRecord:
    """Find one task by id."""
    for task in iter_tasks(path):
        if task.task_id == task_id:
            return task
    raise TaskStoreError(f"task {task_id!r} is not in {path}")


def tasks_dir(root: str | Path = "tasks") -> Path:
    """Default directory holding the generated task sets."""
    return Path(root)


def split_path(split: str, root: str | Path = "tasks") -> Path:
    """Conventional path of one split's JSONL file."""
    return tasks_dir(root) / f"tasks_{split}.jsonl"
