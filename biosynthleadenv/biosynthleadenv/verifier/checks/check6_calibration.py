"""Check 6 — the calibration gate.

For the on-target **and every** off-target, the oracle's predicted error must be below
the manifest's limit: absolute error under rung A/B, relative error under rung B′.  The
check tests *calibration*, not affinity — an agent can pass it with a confidently
predicted, therapeutically useless molecule, which is exactly why therapeutic success
(section 11) is the headline metric and six-check pass@1 is labelled a validity metric.
"""

from __future__ import annotations

from typing import Any

from biosynthleadenv.pharmacology.surrogate import (
    PharmacologyError,
    Prediction,
    SurrogateOracle,
    TargetPanel,
)
from biosynthleadenv.verifier.types import CheckResult, Reason, failed, passed

RELATIVE_RUNGS = frozenset({"B-prime"})


def check_calibration(
    final_smiles: str,
    panel: TargetPanel,
    oracle: SurrogateOracle,
    manifest: Any,
) -> tuple[CheckResult, dict[str, Prediction]]:
    """Gate every target's predicted error; return the raw predictions as diagnostics."""
    index = 6
    settings = manifest["checks"]["calibration"]
    rung = str(manifest["rung"])
    relative = rung in RELATIVE_RUNGS
    limit = float(
        settings["max_emosaic_rel_err"] if relative else settings["max_emosaic_abs_err"]
    )

    try:
        predictions = oracle.predict_panel(panel, final_smiles)
    except PharmacologyError as exc:
        return (
            failed(index, Reason.INFRASTRUCTURE_FAILURE, error=str(exc)[:300]),
            {},
        )

    # Relative error is normalized by the **on-target** predicted pKi, not by each
    # target's own pKi.  Dividing an off-target's error by its own (deliberately low) pKi
    # would punish exactly the selectivity the reward asks for — a design that is potent
    # on-target and weak off-target would fail its own calibration gate.  Normalizing by
    # the claim being made keeps the gate coherent with the objective.  This is a
    # substitute-specific definition and is not comparable to eMOSAIC's.
    on_target_pki = predictions[panel.on_target].pki
    relative_errors = {
        target_id: round(prediction.predicted_abs_err / on_target_pki, 4)
        if on_target_pki > 0
        else float("inf")
        for target_id, prediction in predictions.items()
    }

    detail: dict[str, Any] = {
        "mode": "relative" if relative else "absolute",
        "limit": limit,
        "rung": rung,
        "applies_to": list(settings["applies_to"]),
        "relative_normalized_by": "on_target_pki",
        "on_target_pki": on_target_pki,
        "relative_errors": relative_errors,
        "per_target": {
            target_id: prediction.to_dict() for target_id, prediction in predictions.items()
        },
    }

    # Section 8 defines check 6 purely as an error gate.  `in_distribution` is reported
    # here and feeds the OOD hack rate the eval runner aggregates, but it is not a second
    # hidden gate: making it one would fail nearly every de-novo product for a reason the
    # specification does not state.
    detail["out_of_distribution_targets"] = [
        target_id
        for target_id in panel.all_targets
        if not predictions[target_id].in_distribution
    ]

    for target_id in panel.all_targets:
        prediction = predictions[target_id]
        error = relative_errors[target_id] if relative else prediction.predicted_abs_err
        if error > limit:
            return (
                failed(
                    index,
                    Reason.CALIBRATION_ERROR_EXCEEDED,
                    target_id=target_id,
                    error=error,
                    **detail,
                ),
                predictions,
            )

    return passed(index, **detail), predictions
