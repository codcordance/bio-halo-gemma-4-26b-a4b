"""Check 2 — atom and charge balance.

Exact counts for **every** element present, not a C/H/N/O/P/S subset, plus formal
charge, across reactants, products and cofactors, for every step.  Cofactor
stoichiometry comes from the frozen reaction record — the same source check 3 and check 4
read, so the three cannot disagree.
"""

from __future__ import annotations

from typing import Any

from biosynthleadenv.assets.catalog_compile import Cofactor, CompiledReaction, check_balance
from biosynthleadenv.assets.release import AssetRelease
from biosynthleadenv.verifier.types import CheckResult, Reason, ReplayStep, failed, passed


def _cofactor_table(release: AssetRelease, bigg_ids: set[str]) -> dict[str, Cofactor]:
    """Cofactor formulas and charges, taken from the frozen model's own metabolites."""
    table: dict[str, Cofactor] = {}
    for bigg_id in bigg_ids:
        record = release.metabolite(bigg_id)
        if record is not None:
            table[bigg_id] = Cofactor(
                bigg_id=bigg_id,
                formula=str(record["model_formula"]),
                charge=int(record["model_charge"]),
            )
            continue
        raw = release.baseline.get("cofactors", {}).get(bigg_id)
        if raw is not None:
            table[bigg_id] = Cofactor(
                bigg_id=bigg_id, formula=str(raw["formula"]), charge=int(raw["charge"])
            )
    return table


def check_balance_all(
    replay_steps: tuple[ReplayStep, ...],
    reactions: list[CompiledReaction],
    release: AssetRelease,
    manifest: Any,
    *,
    starting_protonation_delta_h: int = 0,
) -> CheckResult:
    """Balance every replayed step exactly, or name the first imbalance."""
    index = 2
    needed = {
        bigg_id
        for reaction in reactions
        for bigg_id in (*reaction.cofactors_in, *reaction.cofactors_out)
    }
    table = _cofactor_table(release, needed)
    missing = sorted(needed - set(table))
    if missing:
        return failed(index, Reason.UNKNOWN_COFACTOR, missing_cofactors=missing)

    per_step: list[dict[str, Any]] = []
    for step, reaction in zip(replay_steps, reactions, strict=True):
        result = check_balance(
            reaction.rxn_id,
            step.substrate_smiles,
            step.product_smiles,
            reaction.cofactors_in,
            reaction.cofactors_out,
            table,
        )
        per_step.append(
            {
                "step": step.index,
                "rxn_id": reaction.rxn_id,
                "element_delta": result.element_delta,
                "charge_delta": result.charge_delta,
                "cofactors_in": dict(reaction.cofactors_in),
                "cofactors_out": dict(reaction.cofactors_out),
            }
        )
        if result.element_delta:
            return failed(
                index,
                Reason.ELEMENT_IMBALANCE,
                step=step.index,
                rxn_id=reaction.rxn_id,
                element_delta=result.element_delta,
                charge_delta=result.charge_delta,
                per_step=per_step,
            )
        if result.charge_delta:
            return failed(
                index,
                Reason.CHARGE_IMBALANCE,
                step=step.index,
                rxn_id=reaction.rxn_id,
                charge_delta=result.charge_delta,
                per_step=per_step,
            )

    return passed(
        index,
        per_step=per_step,
        # The stored structure differs from the model's species by this many protons; the
        # difference is an acid-base equilibrium, and check 4 pays for it in the LP.
        starting_protonation_delta_h=starting_protonation_delta_h,
    )
