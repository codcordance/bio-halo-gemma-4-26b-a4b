"""The resume fingerprint.

Asset release version, per-file SHA256, config hash, code git SHA, Halo git SHA, solver
name and version, and the RDKit/COBRApy/eQuilibrator versions.  On mismatch a run fails
hard with a printed diff and requires a new run id: never silently continue, never dedup
across fingerprints.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


class FingerprintMismatch(RuntimeError):
    """Raised when a resumed run's fingerprint differs from the stored one."""


@dataclass(frozen=True)
class FingerprintDiff:
    """What changed between two fingerprints."""

    changed: dict[str, tuple[Any, Any]]
    added: dict[str, Any]
    removed: dict[str, Any]

    @property
    def empty(self) -> bool:
        return not (self.changed or self.added or self.removed)

    def render(self) -> str:
        lines: list[str] = []
        for key, (before, after) in sorted(self.changed.items()):
            lines.append(f"  changed {key}:\n    stored: {before!r}\n    current: {after!r}")
        for key, value in sorted(self.added.items()):
            lines.append(f"  added   {key}: {value!r}")
        for key, value in sorted(self.removed.items()):
            lines.append(f"  removed {key}: {value!r}")
        return "\n".join(lines)


def _flatten(payload: Any, prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    if isinstance(payload, dict):
        for key, value in payload.items():
            flat.update(_flatten(value, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(payload, (list, tuple)):
        flat[prefix] = json.dumps(list(payload), sort_keys=True, default=str)
    else:
        flat[prefix] = payload
    return flat


def diff_fingerprints(stored: dict[str, Any], current: dict[str, Any]) -> FingerprintDiff:
    """Compare two fingerprints field by field."""
    left = _flatten(stored)
    right = _flatten(current)
    changed = {
        key: (left[key], right[key])
        for key in sorted(set(left) & set(right))
        if left[key] != right[key]
    }
    return FingerprintDiff(
        changed=changed,
        added={key: right[key] for key in sorted(set(right) - set(left))},
        removed={key: left[key] for key in sorted(set(left) - set(right))},
    )


def require_match(stored: dict[str, Any], current: dict[str, Any], *, run_id: str) -> None:
    """Raise :class:`FingerprintMismatch` unless the fingerprints agree exactly."""
    difference = diff_fingerprints(stored, current)
    if difference.empty:
        return
    raise FingerprintMismatch(
        f"run {run_id} cannot be resumed: its fingerprint no longer matches this "
        f"environment.\n{difference.render()}\n"
        "Start a new run id rather than mixing results across fingerprints."
    )
