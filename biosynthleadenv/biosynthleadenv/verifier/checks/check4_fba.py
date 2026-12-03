"""Check 4 — whole-cell FBA viability.

LP status must be ``optimal``, biomass must stay at or above the manifest's fraction of
the reproducible wild-type reference, and the demand flux must clear its floor.  An
unexpected model difference is reported as an **infrastructure failure**, tracked apart
from scientific failure, because it means the harness did something the export policy
forbids rather than that the design was bad.
"""

from __future__ import annotations

from typing import Any

import cobra

from biosynthleadenv.assets.catalog_compile import CompiledReaction
from biosynthleadenv.assets.release import AssetRelease
from biosynthleadenv.verifier.fba import FbaOutcome, run_fba
from biosynthleadenv.verifier.types import CheckResult, Reason, ReplayStep, failed, passed


def check_fba(
    model: cobra.Model,
    replay_steps: tuple[ReplayStep, ...],
    reactions: list[CompiledReaction],
    release: AssetRelease,
    manifest: Any,
    *,
    starting_bigg_id: str,
    native_index: dict[str, str],
) -> tuple[CheckResult, FbaOutcome | None]:
    """Solve the episode model and gate on status, biomass and demand flux."""
    index = 4
    settings = manifest["checks"]["fba"]
    record = release.metabolite(starting_bigg_id)
    delta_h = int(record["protonation_delta_h"]) if record else 0

    try:
        outcome = run_fba(
            model,
            reactions,
            replay_steps,
            starting_bigg_id=starting_bigg_id,
            starting_protonation_delta_h=delta_h,
            native_index=native_index,
            baseline_biomass=float(release.baseline["wild_type_biomass"]),
            biomass_reaction_id=str(release.baseline["biomass_reaction"]),
            manifest=manifest,
        )
    except Exception as exc:  # noqa: BLE001 - LP/model failures are infrastructure
        return (
            failed(
                index,
                Reason.INFRASTRUCTURE_FAILURE,
                error=f"{type(exc).__name__}: {exc}"[:300],
                note="FBA construction failed; this is not a scientific result",
            ),
            None,
        )

    if outcome.unexpected:
        return (
            failed(
                index,
                Reason.MODEL_DIFF_UNEXPECTED,
                unexpected_differences=list(outcome.unexpected),
                model_diff=outcome.diff,
                note="the episode model differs from the baseline by more than the "
                "submitted steps plus one demand reaction",
            ),
            outcome,
        )

    if outcome.status != "optimal":
        return (
            failed(index, Reason.LP_NOT_OPTIMAL, **outcome.to_dict()),
            outcome,
        )

    biomass_floor = float(settings["min_biomass_fraction"])
    if outcome.biomass_fraction < biomass_floor:
        return (
            failed(
                index,
                Reason.BIOMASS_BELOW_FLOOR,
                min_biomass_fraction=biomass_floor,
                **outcome.to_dict(),
            ),
            outcome,
        )

    demand_floor = float(settings["min_demand_flux_mmol_gdw_hr"])
    if outcome.demand_flux < demand_floor:
        return (
            failed(
                index,
                Reason.DEMAND_FLUX_BELOW_FLOOR,
                min_demand_flux_mmol_gdw_hr=demand_floor,
                **outcome.to_dict(),
            ),
            outcome,
        )

    return passed(index, **outcome.to_dict()), outcome
