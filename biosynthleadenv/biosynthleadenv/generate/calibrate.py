"""Threshold calibration from the reachable candidate pool, and the rung decision.

Thresholds derived from the pool the catalog can actually reach are by construction
neither circular nor unreachable.  The eMOSAIC-analogue in-distribution rate falls out
of the same pass for free, and if it exceeds ``generator.max_ood_fraction`` the rung
switch to B′ fires here — before any task set is frozen.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from biosynthleadenv.pharmacology.surrogate import SurrogateOracle, TargetPanel

RUNG_B = "B"
RUNG_B_PRIME = "B-prime"


@dataclass(frozen=True)
class ProductScore:
    """One product scored against one protein panel."""

    smiles: str
    block: str
    on_pki: float
    max_off_pki: float
    selectivity: float
    worst_abs_err: float
    worst_rel_err: float
    all_in_distribution: bool

    def passes_calibration(self, *, relative: bool, limit: float) -> bool:
        return (self.worst_rel_err if relative else self.worst_abs_err) <= limit


def score_products(
    oracle: SurrogateOracle,
    panel: TargetPanel,
    products: dict[str, str],
) -> list[ProductScore]:
    """Score every ``block -> smiles`` product against one panel."""
    scores: list[ProductScore] = []
    for block, smiles in sorted(products.items()):
        predictions = oracle.predict_panel(panel, smiles)
        on = predictions[panel.on_target]
        offs = [predictions[target] for target in panel.off_targets]
        max_off = max((p.pki for p in offs), default=0.0)
        every = [on, *offs]
        scores.append(
            ProductScore(
                smiles=smiles,
                block=block,
                on_pki=on.pki,
                max_off_pki=max_off,
                selectivity=on.pki - max_off if offs else on.pki,
                worst_abs_err=max(p.predicted_abs_err for p in every),
                # Same definition check 6 applies: every target's predicted error
                # normalized by the on-target pKi, so selectivity is not punished.
                worst_rel_err=round(
                    max(p.predicted_abs_err for p in every) / on.pki
                    if on.pki > 0
                    else float("inf"),
                    4,
                ),
                all_in_distribution=all(p.in_distribution for p in every),
            )
        )
    return scores


def measure_ood(scores: list[ProductScore]) -> dict[str, Any]:
    """The OOD fraction over the enumerated pool — published either way."""
    if not scores:
        return {"n": 0, "ood_fraction": None}
    out_of_distribution = sum(1 for score in scores if not score.all_in_distribution)
    return {
        "n": len(scores),
        "ood_fraction": round(out_of_distribution / len(scores), 4),
        "in_distribution": len(scores) - out_of_distribution,
    }


def decide_rung(ood_fraction: float | None, manifest: Any) -> tuple[str, str]:
    """Return ``(rung, reason)`` after applying the plan's automatic B′ switch."""
    current = str(manifest["rung"])
    threshold = float(manifest["generator"]["max_ood_fraction"])
    if current not in {RUNG_B, "A"}:
        return current, f"rung {current} is already in force; no switch applied"
    if ood_fraction is None:
        return current, "no products scored; rung unchanged"
    if ood_fraction > threshold:
        return (
            RUNG_B_PRIME,
            (
                f"measured OOD fraction {ood_fraction:.4f} exceeds "
                f"generator.max_ood_fraction {threshold}; check 6 switches from absolute "
                "to relative calibration error (plan section 2.4, rung B-prime)"
            ),
        )
    return current, (
        f"measured OOD fraction {ood_fraction:.4f} is within "
        f"generator.max_ood_fraction {threshold}; rung {current} retained"
    )


def derive_thresholds(
    scores: list[ProductScore],
    manifest: Any,
    *,
    relative: bool,
) -> dict[str, Any]:
    """Percentile thresholds over the *eligible* pool, as section 7.4 specifies.

    Eligible means: passes the calibration gate in force.  Drug-likeness and the
    metabolic checks are applied by the caller before this point, so the percentiles are
    taken over products an agent could actually submit.
    """
    settings = manifest["generator"]
    limit = float(
        manifest["checks"]["calibration"][
            "max_emosaic_rel_err" if relative else "max_emosaic_abs_err"
        ]
    )
    eligible = [s for s in scores if s.passes_calibration(relative=relative, limit=limit)]
    if len(eligible) < 2:
        return {
            "eligible": len(eligible),
            "target_pki_min": None,
            "max_off_pki": None,
            "reason": "fewer than two eligible products; no thresholds derivable",
        }

    on_values = np.asarray([s.on_pki for s in eligible], dtype=float)
    off_values = np.asarray([s.max_off_pki for s in eligible], dtype=float)
    decimals = int(manifest["rounding"]["pki_decimals"])
    return {
        "eligible": len(eligible),
        "target_pki_min": round(
            float(np.percentile(on_values, float(settings["target_pki_percentile"]))), decimals
        ),
        "max_off_pki": round(
            float(np.percentile(off_values, float(settings["max_off_pki_percentile"]))),
            decimals,
        ),
        "on_pki_range": [round(float(on_values.min()), 3), round(float(on_values.max()), 3)],
        "off_pki_range": [round(float(off_values.min()), 3), round(float(off_values.max()), 3)],
        "calibration_limit": limit,
        "calibration_mode": "relative" if relative else "absolute",
    }
