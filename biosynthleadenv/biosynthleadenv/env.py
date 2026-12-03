"""The environment facade.

One object that owns the release, the manifest and the verifier and hands out sessions.
The server, the Halo adapter, the eval runner and the CLI all go through this, which is
why the three call paths cannot drift apart: they share these objects rather than
reimplementing them.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from biosynthleadenv.assets.release import AssetRelease, load_release
from biosynthleadenv.manifest import FrozenDict, load_manifest, manifest_digest
from biosynthleadenv.manifest.loader import DEFAULT_MANIFEST_PATH
from biosynthleadenv.session.session import Session
from biosynthleadenv.tasks.records import TaskRecord
from biosynthleadenv.tasks.store import TaskStoreError, load_tasks, split_path
from biosynthleadenv.verifier.engine import Verifier

DEFAULT_TASKS_DIR = "tasks"


@dataclass
class Environment:
    """A ready-to-use environment: release, manifest, verifier and task sets."""

    release: AssetRelease
    manifest: FrozenDict
    tasks_dir: Path

    def __post_init__(self) -> None:
        self.verifier = Verifier(self.release, self.manifest)
        self._task_cache: dict[str, list[TaskRecord]] = {}

    # ----------------------------------------------------------------- construction
    @classmethod
    def load(
        cls,
        *,
        release: str = "v1",
        tasks_dir: str | Path = DEFAULT_TASKS_DIR,
        manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
        verify_assets: bool = False,
    ) -> Environment:
        """Load a release and the manifest, applying the release's own overlays.

        The fitted reward scales and the measured rung live in the release directory, so
        loading the manifest *through* the release is what makes a run use the frozen
        numbers rather than the authored defaults.
        """
        asset_release = load_release(release, verify=verify_assets)
        manifest = load_manifest(manifest_path, release_dir=asset_release.directory)
        return cls(release=asset_release, manifest=manifest, tasks_dir=Path(tasks_dir))

    # ------------------------------------------------------------------------ tasks
    def tasks(self, split: str) -> list[TaskRecord]:
        """Every task in a split, cached per process."""
        if split not in self._task_cache:
            self._task_cache[split] = load_tasks(split_path(split, self.tasks_dir))
        return self._task_cache[split]

    def task(self, task_id: str, *, split: str | None = None) -> TaskRecord:
        """Find a task by id, searching every split when none is given."""
        splits = [split] if split else ["val", "test", "train", "recovery", "fixed_target"]
        tried: list[str] = []
        for candidate in splits:
            path = split_path(candidate, self.tasks_dir)
            if not path.is_file():
                continue
            tried.append(candidate)
            for task in self.tasks(candidate):
                if task.task_id == task_id:
                    return task
        raise TaskStoreError(
            f"task {task_id!r} not found in splits {tried or splits} under {self.tasks_dir}"
        )

    def available_splits(self) -> list[str]:
        """Splits that have a task file on disk."""
        return [
            name
            for name in ("train", "val", "test", "recovery", "fixed_target")
            if split_path(name, self.tasks_dir).is_file()
        ]

    # --------------------------------------------------------------------- sessions
    def make_session(self, task: TaskRecord) -> Session:
        """A fresh, isolated session for one task."""
        return Session(
            task=task,
            release=self.release,
            manifest=self.manifest,
            verifier=self.verifier,
        )

    # ------------------------------------------------------------------ fingerprint
    def fingerprint(self) -> dict[str, Any]:
        """The resume fingerprint: assets, manifest, versions, solver, code."""
        lock = self.release.manifest_lock
        return {
            "release": self.release.release,
            "asset_files": dict(sorted(self.release.checksums.items())),
            "manifest_sha256": manifest_digest(self.manifest),
            "rung": str(self.manifest["rung"]),
            "versions": lock.get("versions", {}),
            "reward_fit_slice_sha256": self.manifest["reward"]["fit_slice_sha256"],
            "tasks_dir": str(self.tasks_dir),
        }

    def report_header(self) -> dict[str, Any]:
        """The provenance block every artifact carries."""
        return {
            "release": self.release.release,
            "rung": str(self.manifest["rung"]),
            "rung_reason": str(self.manifest.get("rung_reason", "")),
            "provider": str(self.manifest["pharmacology"]["provider"]),
            "not_comparable_to": sorted(
                self.manifest["pharmacology"]["substitute_for"].to_dict().values()
            ),
            "pass_at_1_label": "validity_metric_not_therapeutic_success",
        }


@lru_cache(maxsize=2)
def default_environment(
    release: str = "v1",
    tasks_dir: str = DEFAULT_TASKS_DIR,
) -> Environment:
    """A process-wide environment, for the server and worker processes."""
    return Environment.load(release=release, tasks_dir=tasks_dir)
