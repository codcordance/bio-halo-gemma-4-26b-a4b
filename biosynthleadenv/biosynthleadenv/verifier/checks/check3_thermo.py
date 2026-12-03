"""Check 3 — thermodynamics.

Covered estimates are required, the net ΔrG′ must be negative, and no single step may
climb further than ``per_step_uphill_max_kj_mol``.  A missing estimate cannot pass: the
catalog records which transformations component contribution could not decompose, and a
pathway that uses one is rejected rather than waved through.

Every value is rounded to manifest precision *before* comparison, so a BLAS or platform
difference cannot flip a boolean.
"""

from __future__ import annotations

from typing import Any

from biosynthleadenv.assets.catalog_compile import CompiledReaction
from biosynthleadenv.verifier.types import CheckResult, Reason, failed, passed


def check_thermodynamics(
    reactions: list[CompiledReaction],
    manifest: Any,
) -> CheckResult:
    """Sum the frozen per-reaction estimates and apply the manifest's thermo gates."""
    index = 3
    settings = manifest["checks"]["thermo"]
    decimals = int(manifest["rounding"]["dg_decimals"])

    per_step: list[dict[str, Any]] = [
        {
            "rxn_id": reaction.rxn_id,
            "delta_g_kj_mol": round(reaction.delta_g_kj_mol, decimals),
            "uncertainty_kj_mol": round(reaction.dg_uncertainty_kj_mol, decimals),
            "covered": reaction.covered,
            "source": reaction.dg_source,
        }
        for reaction in reactions
    ]

    if bool(settings["require_covered_estimates"]):
        uncovered = [row for row in per_step if not row["covered"]]
        if uncovered:
            return failed(
                index,
                Reason.UNCOVERED_ESTIMATE,
                uncovered=[row["rxn_id"] for row in uncovered],
                reasons=[
                    reaction.covered_reason
                    for reaction in reactions
                    if not reaction.covered and reaction.covered_reason
                ],
                per_step=per_step,
            )

    uphill_limit = round(float(settings["per_step_uphill_max_kj_mol"]), decimals)
    for row in per_step:
        if row["delta_g_kj_mol"] > uphill_limit:
            return failed(
                index,
                Reason.STEP_UPHILL_EXCEEDED,
                rxn_id=row["rxn_id"],
                delta_g_kj_mol=row["delta_g_kj_mol"],
                per_step_uphill_max_kj_mol=uphill_limit,
                per_step=per_step,
            )

    net = round(sum(row["delta_g_kj_mol"] for row in per_step), decimals)
    net_limit = round(float(settings["net_dg_max_kj_mol"]), decimals)
    if net >= net_limit:
        return failed(
            index,
            Reason.NET_DG_NOT_NEGATIVE,
            net_dg_kj_mol=net,
            net_dg_max_kj_mol=net_limit,
            per_step=per_step,
        )

    return passed(
        index,
        net_dg_kj_mol=net,
        max_step_dg_kj_mol=max(row["delta_g_kj_mol"] for row in per_step),
        total_uncertainty_kj_mol=round(
            sum(row["uncertainty_kj_mol"] for row in per_step), decimals
        ),
        per_step=per_step,
    )
