"""Whole-cell flux balance analysis for check 4.

The export policy is frozen (plan section 8):

* exactly **one** standardized intracellular demand reaction, ``DM_<target>_c``, is added;
* **no** exchange reaction is added or modified, and the diff proves it;
* the objective maximizes that demand subject to a biomass floor;
* there is no free precursor supply and no artificial cofactor source — cofactor
  stoichiometry is read from the frozen reaction record, the same source the
  thermodynamic accounting uses, so the two cannot disagree;
* degenerate optima are resolved by parsimonious secondary minimization, so the reported
  flux is unique.

The quantity is called ``demand_flux`` everywhere, never ``export_flux``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cobra
from cobra.flux_analysis import pfba

from biosynthleadenv.assets.catalog_compile import CompiledReaction
from biosynthleadenv.chem.balance import strip_charge_suffix
from biosynthleadenv.chem.smiles import formal_charge, inchikey_block, molecular_formula
from biosynthleadenv.verifier.model_diff import ModelSnapshot, assert_expected, diff_models
from biosynthleadenv.verifier.types import ReplayStep

INTERMEDIATE_PREFIX = "BSL_M"
STEP_PREFIX = "BSL_RXN"


@dataclass(frozen=True)
class FbaOutcome:
    """Everything check 4 and the reward need from one LP solve."""

    status: str
    biomass: float
    biomass_fraction: float
    demand_flux: float
    demand_reaction_id: str
    added_reactions: tuple[str, ...]
    diff: dict[str, Any]
    unexpected: tuple[str, ...]
    parsimonious: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "biomass": self.biomass,
            "biomass_fraction": self.biomass_fraction,
            "demand_flux": self.demand_flux,
            "demand_reaction_id": self.demand_reaction_id,
            "added_reactions": list(self.added_reactions),
            "model_diff": self.diff,
            "unexpected_differences": list(self.unexpected),
            "parsimonious_secondary": self.parsimonious,
        }


def demand_reaction_id(template: str, final_smiles: str) -> str:
    """``DM_<target>_c`` where ``<target>`` is the product's InChIKey first block."""
    return template.format(target=inchikey_block(final_smiles))


def _metabolite_for(
    model: cobra.Model,
    native_index: dict[str, str],
    smiles: str,
    fallback_id: str,
) -> cobra.Metabolite:
    """Reuse the native cytosolic metabolite when the product is one, else create it.

    Reusing the native pool matters: a de-novo intermediate that happens to be a native
    metabolite must share that pool rather than get a private, consumption-free one.
    """
    native = native_index.get(inchikey_block(smiles))
    if native and native in model.metabolites:
        return model.metabolites.get_by_id(native)
    metabolite = cobra.Metabolite(
        fallback_id,
        formula=strip_charge_suffix(molecular_formula(smiles)),
        charge=formal_charge(smiles),
        compartment="c",
    )
    return metabolite


def run_fba(
    model: cobra.Model,
    reactions: list[CompiledReaction],
    replay_steps: tuple[ReplayStep, ...],
    *,
    starting_bigg_id: str,
    starting_protonation_delta_h: int,
    native_index: dict[str, str],
    baseline_biomass: float,
    biomass_reaction_id: str,
    manifest: Any,
    parsimonious_override: bool | None = None,
) -> FbaOutcome:
    """Add the submitted pathway plus one demand reaction, then solve.

    All modifications happen inside ``with model:`` so the frozen baseline is never
    mutated; the diff is computed before the context exits.
    """
    settings = manifest["checks"]["fba"]
    rounding = manifest["rounding"]
    before = ModelSnapshot.of(model)

    final_smiles = replay_steps[-1].product_smiles
    demand_id = demand_reaction_id(str(settings["demand_reaction_template"]), final_smiles)

    expected_reactions: set[str] = {demand_id}
    expected_metabolites: set[str] = set()

    with model:
        current = model.metabolites.get_by_id(starting_bigg_id)
        proton = model.metabolites.get_by_id("h_c")

        for position, (step, reaction) in enumerate(zip(replay_steps, reactions, strict=True), 1):
            product_id = f"{INTERMEDIATE_PREFIX}{position}_c"
            product = _metabolite_for(model, native_index, step.product_smiles, product_id)
            if product.id not in model.metabolites:
                model.add_metabolites([product])
                expected_metabolites.add(product.id)

            reaction_id = f"{STEP_PREFIX}_{position}_{reaction.rxn_id}"
            heterologous = cobra.Reaction(reaction_id, lower_bound=0.0, upper_bound=1000.0)
            stoichiometry: dict[cobra.Metabolite, float] = {current: -1.0, product: 1.0}

            # The neutral-form convention: the stored SMILES differs from the model
            # species by this many protons, and step 1 pays for them explicitly.
            if position == 1 and starting_protonation_delta_h:
                stoichiometry[proton] = (
                    stoichiometry.get(proton, 0.0) - float(starting_protonation_delta_h)
                )

            for bigg_id, coefficient in reaction.cofactors_in.items():
                metabolite = model.metabolites.get_by_id(bigg_id)
                stoichiometry[metabolite] = stoichiometry.get(metabolite, 0.0) - float(coefficient)
            for bigg_id, coefficient in reaction.cofactors_out.items():
                metabolite = model.metabolites.get_by_id(bigg_id)
                stoichiometry[metabolite] = stoichiometry.get(metabolite, 0.0) + float(coefficient)

            heterologous.add_metabolites(stoichiometry)
            model.add_reactions([heterologous])
            expected_reactions.add(reaction_id)
            current = product

        demand = cobra.Reaction(
            demand_id, lower_bound=0.0, upper_bound=float(settings["demand_upper_bound"])
        )
        demand.add_metabolites({current: -1.0})
        model.add_reactions([demand])

        biomass = model.reactions.get_by_id(biomass_reaction_id)
        biomass.lower_bound = float(settings["min_biomass_fraction"]) * baseline_biomass
        model.objective = demand

        solution = model.optimize()
        status = str(solution.status)
        parsimonious = False
        # The secondary minimization keeps the objective at its optimum, so `demand_flux`
        # — and therefore every check-4 gate decision — is identical with or without it.
        # Only the reported biomass and the total flux change, which is why the generator
        # may skip it for speed while the verifier always applies it for uniqueness.
        want_parsimonious = (
            bool(settings["parsimonious_secondary"])
            if parsimonious_override is None
            else parsimonious_override
        )
        if status == "optimal" and want_parsimonious:
            try:
                solution = pfba(model)
                status = str(solution.status)
                parsimonious = True
            except Exception:  # noqa: BLE001 - keep the primal result if pFBA fails
                parsimonious = False

        if status == "optimal":
            demand_flux = float(solution.fluxes[demand_id])
            biomass_flux = float(solution.fluxes[biomass_reaction_id])
        else:
            demand_flux = 0.0
            biomass_flux = 0.0

        after = ModelSnapshot.of(model)

    diff = diff_models(before, after)
    unexpected = assert_expected(diff, expected_reactions, expected_metabolites)

    fraction = biomass_flux / baseline_biomass if baseline_biomass else 0.0
    return FbaOutcome(
        status=status,
        biomass=round(biomass_flux, int(rounding["flux_decimals"])),
        biomass_fraction=round(fraction, int(rounding["biomass_fraction_decimals"])),
        demand_flux=round(demand_flux, int(rounding["flux_decimals"])),
        demand_reaction_id=demand_id,
        added_reactions=tuple(sorted(expected_reactions)),
        diff=diff.to_dict(),
        unexpected=tuple(unexpected),
        parsimonious=parsimonious,
    )
