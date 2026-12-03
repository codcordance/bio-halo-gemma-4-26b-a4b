"""Fitting the reward scales on the train calibration slice.

The fit source is the **reference solutions of the train split** — available by
construction, independent of any model's performance.  The scales are frozen before any
val or test run; tuning them after seeing held-out results would be overfitting and is
recorded as such if it ever happens.

Target shape (plan section 9): observed ``s`` on the slice spans roughly [-3, 3] with the
interquartile range covering at least [-1, 1].
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from biosynthleadenv.reward.normalize import normalize_terms
from biosynthleadenv.tasks.records import TaskRecord

TARGET_SPAN = (-3.0, 3.0)
TARGET_IQR = (-1.0, 1.0)


@dataclass(frozen=True)
class RewardFit:
    """Fitted scales plus the diagnostics that justify them."""

    values: dict[str, Any]
    diagnostics: dict[str, Any]

    def to_yaml_mapping(self) -> dict[str, Any]:
        """The overlay written to ``reward_fit.yaml`` inside the release."""
        return dict(self.values)


def _slice_records(tasks: list[TaskRecord]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task in tasks:
        for solution in task.private.reference_solutions:
            rows.append(
                {
                    "task_id": task.task_id,
                    "selectivity": solution.selectivity_margin,
                    "demand_flux": solution.demand_flux,
                    "enzymes": len(solution.rxn_ids),
                    "max_enzymes": task.private.max_foreign_enzymes,
                }
            )
    return rows


def slice_digest(rows: list[dict[str, Any]]) -> str:
    """SHA256 over the calibration slice, recorded as ``reward.fit_slice_sha256``."""
    payload = json.dumps(sorted(rows, key=lambda r: (r["task_id"], r["enzymes"])), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def fit_reward_scales(train_tasks: list[TaskRecord], manifest: Any) -> RewardFit:
    """Fit ``sel_lo``, ``sel_hi``, ``flux_ref`` and the weights on the train slice.

    Scales are set from the slice's own spread: the selectivity window spans its 10th to
    90th percentile, the flux reference is its 90th percentile, and the weights and
    offset are then chosen so ``s`` is centred and non-saturating.
    """
    rows = _slice_records(train_tasks)
    usable = [r for r in rows if r["demand_flux"] is not None]
    if len(usable) < 4:
        return RewardFit(
            values=dict(manifest["reward"].to_dict()),
            diagnostics={
                "fitted": False,
                "n": len(usable),
                "reason": "fewer than four reference solutions with a demand flux; "
                "the authored manifest scales are retained",
            },
        )

    selectivity = np.asarray([r["selectivity"] for r in usable], dtype=float)
    flux = np.asarray([r["demand_flux"] for r in usable], dtype=float)
    enzymes = np.asarray([r["enzymes"] for r in usable], dtype=float)
    max_enzymes = np.asarray([r["max_enzymes"] for r in usable], dtype=float)

    sel_lo = float(np.percentile(selectivity, 10))
    sel_hi = float(np.percentile(selectivity, 90))
    if sel_hi - sel_lo < 0.25:  # a degenerate window would make the term binary
        centre = float(np.median(selectivity))
        sel_lo, sel_hi = centre - 0.5, centre + 0.5
    flux_ref = max(float(np.percentile(flux, 90)), 1e-6)

    base = dict(manifest["reward"].to_dict())
    candidate = {
        **base,
        "sel_lo": round(sel_lo, 4),
        "sel_hi": round(sel_hi, 4),
        "flux_ref": round(flux_ref, 6),
    }

    # Centre the offset on the slice so `s` is not saturated, then scale the weights up
    # until the interquartile range covers the target band.
    best = None
    for gain in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0):
        trial = {
            **candidate,
            "w_sel": round(float(base["w_sel"]) * gain, 4),
            "w_flux": round(float(base["w_flux"]) * gain, 4),
            "w_enz": round(float(base["w_enz"]) * gain, 4),
        }
        values = _s_values(trial, selectivity, flux, enzymes, max_enzymes, manifest)
        offset = float(np.median(values))
        trial["b"] = round(float(trial["b"]) + offset, 4)
        centred = _s_values(trial, selectivity, flux, enzymes, max_enzymes, manifest)
        q1, q3 = (float(np.percentile(centred, 25)), float(np.percentile(centred, 75)))
        span = (float(centred.min()), float(centred.max()))
        score = min(q3, TARGET_IQR[1]) - max(q1, TARGET_IQR[0])
        record = {
            "gain": gain,
            "iqr": [round(q1, 4), round(q3, 4)],
            "span": [round(span[0], 4), round(span[1], 4)],
            "covers_target_iqr": q1 <= TARGET_IQR[0] and q3 >= TARGET_IQR[1],
            "within_target_span": span[0] >= TARGET_SPAN[0] * 1.5
            and span[1] <= TARGET_SPAN[1] * 1.5,
        }
        if best is None or score > best[0]:
            best = (score, trial, record)
        if record["covers_target_iqr"] and record["within_target_span"]:
            best = (float("inf"), trial, record)
            break

    assert best is not None
    _, fitted, record = best
    final = _s_values(fitted, selectivity, flux, enzymes, max_enzymes, manifest)
    fitted["fit_source"] = "train_reference_solutions"
    fitted["fit_slice_sha256"] = slice_digest(rows)

    return RewardFit(
        values=fitted,
        diagnostics={
            "fitted": True,
            "n": len(usable),
            "selected": record,
            "s_distribution": {
                "min": round(float(final.min()), 4),
                "p25": round(float(np.percentile(final, 25)), 4),
                "median": round(float(np.median(final)), 4),
                "p75": round(float(np.percentile(final, 75)), 4),
                "max": round(float(final.max()), 4),
                "std": round(float(final.std()), 4),
            },
            "raw_ranges": {
                "selectivity": [
                    round(float(selectivity.min()), 4),
                    round(float(selectivity.max()), 4),
                ],
                "demand_flux": [round(float(flux.min()), 6), round(float(flux.max()), 6)],
                "enzymes": [int(enzymes.min()), int(enzymes.max())],
            },
        },
    )


def _s_values(
    reward: dict[str, Any],
    selectivity: np.ndarray,
    flux: np.ndarray,
    enzymes: np.ndarray,
    max_enzymes: np.ndarray,
    manifest: Any,
) -> np.ndarray:
    """Evaluate ``s`` for a candidate scale set over the slice."""
    overlay = _ManifestView(manifest, reward)
    return np.asarray(
        [
            normalize_terms(
                selectivity=float(selectivity[i]),
                demand_flux=float(flux[i]),
                enzyme_count=int(enzymes[i]),
                max_enzymes=int(max_enzymes[i]),
                manifest=overlay,
            ).s
            for i in range(selectivity.size)
        ],
        dtype=float,
    )


class _ManifestView:
    """A read-only manifest with the reward section replaced, for trial evaluation."""

    def __init__(self, manifest: Any, reward: dict[str, Any]):
        self._manifest = manifest
        self._reward = reward

    def __getitem__(self, key: str) -> Any:
        if key == "reward":
            return self._reward
        return self._manifest[key]
