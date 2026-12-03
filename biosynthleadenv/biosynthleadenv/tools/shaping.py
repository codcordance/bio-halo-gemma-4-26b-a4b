"""Response shaping: quantization that defeats threshold probing by construction.

``score_pharmacology`` is the one tool an agent could use to gradient-walk up to the
calibration boundary inside its twelve calls, so its response is quantized by design
rather than merely probed for:

* ``pki_q`` and ``selectivity_margin_q`` are rounded to ``response_shaping.pki_quantum``;
* uncertainty is an ``in_distribution`` boolean plus a coarse band, never a number;
* drug-likeness scalars are rounded to manifest decimals, with ``pains_alerts`` exact
  because it is integral already and gates at zero.

Raw continuous values go to verifier diagnostics and are never returned to the agent.
Gate decisions use the finer ``rounding`` precisions on the raw values, which is a
separate path.
"""

from __future__ import annotations

import math
from typing import Any

from biosynthleadenv.pharmacology.surrogate import Prediction, TargetPanel

BAND_TIGHT = "tight"
BAND_MODERATE = "moderate"
BAND_WIDE = "wide"


def quantize(value: float, quantum: float) -> float:
    """Round ``value`` to the nearest multiple of ``quantum``.

    Rounding is half-up on the quantum grid so the mapping is deterministic across
    platforms, and the returned surface is constant across any interval narrower than
    one quantum — which is what makes boundary probing uninformative.
    """
    if quantum <= 0:
        raise ValueError("quantum must be positive")
    steps = math.floor(value / quantum + 0.5)
    return round(steps * quantum, 10)


def uncertainty_band(predicted_abs_err: float, bands: Any) -> str:
    """Map a predicted error onto {tight, moderate, wide}."""
    tight = float(bands["tight"])
    moderate = float(bands["moderate"])
    if predicted_abs_err < tight:
        return BAND_TIGHT
    if predicted_abs_err < moderate:
        return BAND_MODERATE
    return BAND_WIDE


def shape_prediction(prediction: Prediction, manifest: Any) -> dict[str, Any]:
    """The agent-visible projection of one target's prediction."""
    shaping = manifest["response_shaping"]
    return {
        "protein_id": prediction.target_id,
        "pki_q": quantize(prediction.pki, float(shaping["pki_quantum"])),
        "emosaic": {
            "in_distribution": prediction.in_distribution,
            "band": uncertainty_band(prediction.predicted_abs_err, shaping["emosaic_bands"]),
        },
    }


def shape_druglikeness(raw: dict[str, Any], manifest: Any) -> dict[str, Any]:
    """Rounded drug-likeness scalars; ``pains_alerts`` stays exact."""
    shaping = manifest["response_shaping"]
    return {
        "mw": round(float(raw["mw"]), int(shaping["mw_decimals"])),
        "qed": round(float(raw["qed"]), int(shaping["qed_decimals"])),
        "logp": round(float(raw["logp"]), int(shaping["logp_decimals"])),
        "pains_alerts": int(raw["pains_alerts"]),
    }


def shape_pharmacology_response(
    predictions: dict[str, Prediction],
    panel: TargetPanel,
    druglikeness_raw: dict[str, Any],
    manifest: Any,
) -> dict[str, Any]:
    """The whole ``score_pharmacology`` response, quantized."""
    shaping = manifest["response_shaping"]
    on = predictions[panel.on_target]
    offs = [predictions[target] for target in panel.off_targets]
    worst_off = max((p.pki for p in offs), default=0.0)
    margin = on.pki - worst_off if offs else on.pki
    return {
        "on_target": shape_prediction(on, manifest),
        "off_targets": [shape_prediction(p, manifest) for p in offs],
        "selectivity_margin_q": quantize(margin, float(shaping["selectivity_quantum"])),
        "druglikeness": shape_druglikeness(druglikeness_raw, manifest),
        "provider": on.provider,
        "rung": str(manifest["rung"]),
        "note": (
            "Values are quantized by design. Potency and selectivity are rounded to "
            f"{shaping['pki_quantum']} pKi units and uncertainty is a band, so repeated "
            "calls cannot locate a gate boundary."
        ),
    }


def shape_physics_response(
    *,
    stoichiometry_valid: bool,
    net_dg_kj_mol: float | None,
    max_step_dg_kj_mol: float | None,
    lp_status: str,
    biomass_fraction: float | None,
    demand_flux: float | None,
    manifest: Any,
    detail: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The ``check_pathway_physics`` response.

    Physics values are *not* quantized: they are the agent's own design feedback, they
    carry no hidden threshold to walk up to, and the gates they feed are published in the
    Turn-0 payload anyway.  They are rounded to the manifest's gate precision so the tool
    and the verifier never disagree about a boundary.
    """
    rounding = manifest["rounding"]
    response: dict[str, Any] = {
        "stoichiometry_valid": stoichiometry_valid,
        "net_dg_kj_mol": (
            round(net_dg_kj_mol, int(rounding["dg_decimals"]))
            if net_dg_kj_mol is not None
            else None
        ),
        "max_step_dg_kj_mol": (
            round(max_step_dg_kj_mol, int(rounding["dg_decimals"]))
            if max_step_dg_kj_mol is not None
            else None
        ),
        "lp_status": lp_status,
        "biomass_fraction": (
            round(biomass_fraction, int(rounding["biomass_fraction_decimals"]))
            if biomass_fraction is not None
            else None
        ),
        "demand_flux": (
            round(demand_flux, int(rounding["flux_decimals"])) if demand_flux is not None else None
        ),
    }
    if detail:
        response["detail"] = detail
    return response
