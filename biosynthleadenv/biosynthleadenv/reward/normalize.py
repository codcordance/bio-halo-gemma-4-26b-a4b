"""Normalizing the objective terms.

``s`` combines pKi units, mmol/gDW/hr and an integer count.  Unnormalized,
``sigmoid(s)`` saturates at 0 or 1 for nearly every passing trajectory and the reward
collapses to binary, so each term is mapped into [0, 1] first with scales frozen in the
manifest and fitted on the train calibration slice of reference solutions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


def sigmoid(x: float) -> float:
    """Numerically stable logistic function."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exponential = math.exp(x)
    return exponential / (1.0 + exponential)


def clip01(value: float) -> float:
    """Clamp to [0, 1]."""
    return 0.0 if value < 0.0 else (1.0 if value > 1.0 else value)


@dataclass(frozen=True)
class NormalizedTerms:
    """The three normalized objective terms plus the scalar they combine into."""

    s_hat_sel: float
    s_hat_flux: float
    s_hat_enz: float
    s: float

    def to_dict(self) -> dict[str, float]:
        return {
            "s_hat_sel": self.s_hat_sel,
            "s_hat_flux": self.s_hat_flux,
            "s_hat_enz": self.s_hat_enz,
            "s": self.s,
        }


def normalize_terms(
    *,
    selectivity: float,
    demand_flux: float,
    enzyme_count: int,
    max_enzymes: int,
    manifest: Any,
) -> NormalizedTerms:
    """Map raw objective components onto ``s`` using the manifest's frozen scales."""
    reward = manifest["reward"]
    sel_lo = float(reward["sel_lo"])
    sel_hi = float(reward["sel_hi"])
    flux_ref = float(reward["flux_ref"])
    n_min = int(reward["n_min"])

    s_hat_sel = clip01((selectivity - sel_lo) / (sel_hi - sel_lo))
    s_hat_flux = clip01(demand_flux / flux_ref)
    span = max(max_enzymes - n_min, 1)
    s_hat_enz = clip01((enzyme_count - n_min) / span)

    s = (
        float(reward["w_sel"]) * s_hat_sel
        + float(reward["w_flux"]) * s_hat_flux
        - float(reward["w_enz"]) * s_hat_enz
        - float(reward["b"])
    )
    return NormalizedTerms(
        s_hat_sel=s_hat_sel,
        s_hat_flux=s_hat_flux,
        s_hat_enz=s_hat_enz,
        s=s,
    )
