"""Run artifacts: transcripts, submissions, diagnostics, summaries and resume state.

One directory per run id.  ``episodes.jsonl`` is append-only and is what resume reads to
decide which tasks are already done; the fingerprint is written once and checked on every
resume.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from biosynthleadenv.eval.fingerprint import require_match

EPISODES_FILE = "episodes.jsonl"
FINGERPRINT_FILE = "fingerprint.json"
SUMMARY_FILE = "summary.json"
CONFIG_FILE = "config.json"
TRANSCRIPTS_DIR = "transcripts"


@dataclass
class RunStore:
    """The on-disk state of one eval run."""

    directory: Path
    run_id: str

    @classmethod
    def open(
        cls,
        root: str | Path,
        run_id: str,
        *,
        fingerprint: dict[str, Any],
        config: dict[str, Any],
        resume: bool,
    ) -> RunStore:
        """Open or create a run directory, enforcing the fingerprint on resume."""
        directory = Path(root) / run_id
        directory.mkdir(parents=True, exist_ok=True)
        (directory / TRANSCRIPTS_DIR).mkdir(exist_ok=True)

        fingerprint_path = directory / FINGERPRINT_FILE
        if fingerprint_path.is_file():
            stored = json.loads(fingerprint_path.read_text(encoding="utf-8"))
            require_match(stored, fingerprint, run_id=run_id)
        else:
            fingerprint_path.write_text(
                json.dumps(fingerprint, indent=1, sort_keys=True, default=str), encoding="utf-8"
            )

        if not resume:
            (directory / EPISODES_FILE).write_text("", encoding="utf-8")

        (directory / CONFIG_FILE).write_text(
            json.dumps(
                {**config, "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
                indent=1,
                sort_keys=True,
                default=str,
            ),
            encoding="utf-8",
        )
        return cls(directory=directory, run_id=run_id)

    # ------------------------------------------------------------------- episodes
    def completed_task_ids(self) -> set[str]:
        """Task ids already recorded for this run id."""
        path = self.directory / EPISODES_FILE
        if not path.is_file():
            return set()
        done: set[str] = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            task_id = (record.get("summary") or {}).get("task_id")
            if task_id:
                done.add(str(task_id))
        return done

    def append_episode(self, record: dict[str, Any]) -> None:
        """Append one episode record and write its transcript separately."""
        summary = record.get("summary") or {}
        task_id = str(summary.get("task_id", "unknown"))
        transcript = record.pop("transcript", None)
        if transcript is not None:
            (self.directory / TRANSCRIPTS_DIR / f"{_safe(task_id)}.json").write_text(
                json.dumps(transcript, indent=1, sort_keys=True, default=str), encoding="utf-8"
            )
        with (self.directory / EPISODES_FILE).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")

    def episodes(self) -> list[dict[str, Any]]:
        """Every recorded episode."""
        path = self.directory / EPISODES_FILE
        if not path.is_file():
            return []
        records: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return records

    def write_summary(self, summary: dict[str, Any]) -> Path:
        """Write the aggregated summary."""
        path = self.directory / SUMMARY_FILE
        path.write_text(
            json.dumps(summary, indent=1, sort_keys=True, default=str), encoding="utf-8"
        )
        return path

    def replay_path(self, task_id: str) -> Path:
        return self.directory / TRANSCRIPTS_DIR / f"{_safe(task_id)}.json"


def _safe(name: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_." else "_"
        for character in name
    )
