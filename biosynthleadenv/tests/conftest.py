"""Shared fixtures.

The real asset release and the real generated task sets are used wherever possible:
synthetic data is confined to the catalog-level golden cases, where a deliberately broken
reaction is the only way to exercise a check.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_DIR = REPO_ROOT / "tasks"


def _release_available() -> bool:
    from biosynthleadenv.assets.paths import release_dir

    return (release_dir("v1") / "CHECKSUMS.json").is_file()


def _tasks_available() -> bool:
    return (TASKS_DIR / "tasks_val.jsonl").is_file()


requires_release = pytest.mark.skipif(
    not _release_available(),
    reason="no built asset release; run `biosynthlead assets build --release v1`",
)
requires_tasks = pytest.mark.skipif(
    not _tasks_available(),
    reason="no generated task sets; run `biosynthlead tasks generate`",
)


@pytest.fixture(scope="session")
def manifest():
    from biosynthleadenv.manifest import default_manifest

    return default_manifest()


@pytest.fixture(scope="session")
def environment():
    """The real environment: built release plus generated tasks."""
    if not (_release_available() and _tasks_available()):
        pytest.skip("asset release or task sets missing")
    from biosynthleadenv.env import Environment

    return Environment.load(tasks_dir=str(TASKS_DIR))


@pytest.fixture(scope="session")
def release(environment):
    return environment.release


@pytest.fixture(scope="session")
def verifier(environment):
    return environment.verifier


@pytest.fixture(scope="session")
def design_task(environment):
    """A design-mode task with at least two reference solutions."""
    from biosynthleadenv.tasks.records import MODE_DESIGN

    for split in ("val", "test", "train"):
        for task in environment.tasks(split):
            if task.mode == MODE_DESIGN and len(task.private.reference_solutions) >= 2:
                return task
    pytest.skip("no design task with two reference solutions")


@pytest.fixture(scope="session")
def corpus(environment):
    from biosynthleadenv.generate.fixtures import build_corpus

    return build_corpus(environment, target=80)


def with_reactions(release_obj: Any, extra: dict[str, Any]) -> Any:
    """A copy of a release whose catalog carries extra (possibly broken) reactions.

    Used only by the golden catalog-level cases: a wrong cofactor pairing or an
    unbalanced step cannot be expressed as a submission, because stoichiometry comes
    from the frozen catalog and not from agent input.
    """
    reactions = {**release_obj.reactions, **extra}
    return dataclasses.replace(release_obj, reactions=reactions)
