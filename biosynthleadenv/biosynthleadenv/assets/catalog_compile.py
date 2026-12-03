"""Compiling and validating the frozen enzyme catalog.

Validation is the point of this module.  A catalog reaction enters the release only if
it parses, applies to its declared examples, and balances exactly for every element and
for formal charge against the iML1515 cofactor formulas.  Nothing here reads the
manifest: coverage and balance policy are passed in by the build step.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from rdkit import Chem

from biosynthleadenv.chem.balance import (
    ElementCount,
    balance_delta,
    count_elements_from_formula,
    count_elements_from_smiles,
    scale,
    strip_charge_suffix,
)
from biosynthleadenv.chem.smiles import ChemError, canonical_smiles, formal_charge, inchikey_block
from biosynthleadenv.chem.transform import (
    TransformError,
    apply_lookup,
    apply_smirks,
    smirks_is_valid,
)

# A reaction-class estimate wider than this is no estimate at all; component
# contribution reports roughly 1e5 kJ/mol when group decomposition fails.
MAX_USABLE_DG_UNCERTAINTY_KJ_MOL = 30.0

REQUIRED_FIELDS = (
    "rxn_id",
    "enzyme_name",
    "ec_number",
    "family",
    "reaction_class",
    "mode",
    "cofactors_in",
    "cofactors_out",
    "delta_g_kj_mol",
    "dg_uncertainty_kj_mol",
    "dg_source",
    "covered",
    "stereo_defined",
)


class CatalogError(ValueError):
    """Raised when the catalog source is structurally invalid."""


@dataclass(frozen=True)
class Cofactor:
    """A BiGG cofactor as the frozen model defines it."""

    bigg_id: str
    formula: str
    charge: int

    @property
    def elements(self) -> ElementCount:
        return count_elements_from_formula(strip_charge_suffix(self.formula))


@dataclass(frozen=True)
class BalanceResult:
    """Outcome of an element/charge balance check for one applied reaction."""

    rxn_id: str
    substrate_smiles: str
    product_smiles: str
    element_delta: dict[str, int]
    charge_delta: int

    @property
    def balanced(self) -> bool:
        return not self.element_delta and self.charge_delta == 0


@dataclass(frozen=True)
class CompiledReaction:
    """A validated catalog reaction, ready to be frozen into a release."""

    rxn_id: str
    enzyme_name: str
    ec_number: str
    family: str
    reaction_class: str
    mode: str
    smirks: str | None
    substrate_filter: str | None
    lookup: Mapping[str, str]
    cofactors_in: Mapping[str, int]
    cofactors_out: Mapping[str, int]
    delta_g_kj_mol: float
    dg_uncertainty_kj_mol: float
    dg_source: str
    dg_formula: str | None
    covered: bool
    covered_reason: str | None
    stereo_defined: bool
    examples: tuple[str, ...]
    validated_pairs: tuple[tuple[str, str], ...] = field(default=())

    def to_dict(self) -> dict[str, Any]:
        return {
            "rxn_id": self.rxn_id,
            "enzyme_name": self.enzyme_name,
            "ec_number": self.ec_number,
            "family": self.family,
            "reaction_class": self.reaction_class,
            "mode": self.mode,
            "smirks": self.smirks,
            "substrate_filter": self.substrate_filter,
            "lookup": dict(self.lookup),
            "cofactors_in": dict(self.cofactors_in),
            "cofactors_out": dict(self.cofactors_out),
            "delta_g_kj_mol": self.delta_g_kj_mol,
            "dg_uncertainty_kj_mol": self.dg_uncertainty_kj_mol,
            "dg_source": self.dg_source,
            "dg_formula": self.dg_formula,
            "covered": self.covered,
            "covered_reason": self.covered_reason,
            "stereo_defined": self.stereo_defined,
            "examples": list(self.examples),
            "validated_pairs": [list(pair) for pair in self.validated_pairs],
        }


def substitute_fragments(text: str, fragments: Mapping[str, str]) -> str:
    """Replace ``{NAME}`` placeholders with the catalog's shared structure fragments."""
    result = text
    for name, value in fragments.items():
        result = result.replace("{" + name + "}", value)
    if "{" in result and "}" in result:
        remaining = result[result.index("{") : result.index("}") + 1]
        if remaining.strip("{}").isupper():
            raise CatalogError(f"unknown catalog fragment {remaining}")
    return result


def cofactor_elements(
    stoichiometry: Mapping[str, int],
    cofactors: Mapping[str, Cofactor],
) -> tuple[ElementCount, int]:
    """Total element counts and total charge for a cofactor stoichiometry."""
    total: ElementCount = ElementCount()
    charge = 0
    for bigg_id, coefficient in stoichiometry.items():
        cofactor = cofactors.get(bigg_id)
        if cofactor is None:
            raise CatalogError(f"cofactor {bigg_id} is not present in the frozen model")
        if not isinstance(coefficient, int) or coefficient <= 0:
            raise CatalogError(f"cofactor {bigg_id} needs a positive integer coefficient")
        total += scale(cofactor.elements, coefficient)
        charge += cofactor.charge * coefficient
    return total, charge


def check_balance(
    rxn_id: str,
    substrate_smiles: str,
    product_smiles: str,
    cofactors_in: Mapping[str, int],
    cofactors_out: Mapping[str, int],
    cofactors: Mapping[str, Cofactor],
) -> BalanceResult:
    """Exact element and charge balance for one applied reaction."""
    left_elements = count_elements_from_smiles(substrate_smiles)
    right_elements = count_elements_from_smiles(product_smiles)
    left_charge = formal_charge(substrate_smiles)
    right_charge = formal_charge(product_smiles)

    in_elements, in_charge = cofactor_elements(cofactors_in, cofactors)
    out_elements, out_charge = cofactor_elements(cofactors_out, cofactors)

    return BalanceResult(
        rxn_id=rxn_id,
        substrate_smiles=substrate_smiles,
        product_smiles=product_smiles,
        element_delta=balance_delta(left_elements + in_elements, right_elements + out_elements),
        charge_delta=(left_charge + in_charge) - (right_charge + out_charge),
    )


def matches_filter(smiles: str, substrate_filter: str | None) -> bool:
    """True when ``smiles`` satisfies a reaction's substrate SMARTS filter."""
    if not substrate_filter:
        return True
    pattern = Chem.MolFromSmarts(substrate_filter)
    if pattern is None:
        raise CatalogError(f"unparsable substrate_filter: {substrate_filter!r}")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    return mol.HasSubstructMatch(pattern)


def apply_reaction(reaction: CompiledReaction, substrate_smiles: str) -> tuple[str, ...]:
    """Apply a compiled reaction to a substrate, honouring its substrate filter."""
    if not matches_filter(substrate_smiles, reaction.substrate_filter):
        return ()
    if reaction.mode == "smirks":
        if reaction.smirks is None:
            raise CatalogError(f"{reaction.rxn_id}: smirks mode without a template")
        return apply_smirks(reaction.smirks, substrate_smiles)
    if reaction.mode == "lookup":
        return apply_lookup(reaction.lookup, substrate_smiles)
    raise CatalogError(f"{reaction.rxn_id}: unknown mode {reaction.mode!r}")


def _require_fields(raw: Mapping[str, Any]) -> None:
    missing = [name for name in REQUIRED_FIELDS if name not in raw]
    if missing:
        raise CatalogError(f"catalog entry {raw.get('rxn_id', '<unknown>')} missing {missing}")


def compile_reaction(raw: Mapping[str, Any], fragments: Mapping[str, str]) -> CompiledReaction:
    """Validate one raw catalog entry and substitute its shared fragments."""
    _require_fields(raw)
    rxn_id = str(raw["rxn_id"])
    mode = str(raw["mode"])
    if mode not in {"smirks", "lookup"}:
        raise CatalogError(f"{rxn_id}: mode must be 'smirks' or 'lookup'")

    smirks = raw.get("smirks")
    if mode == "smirks":
        if not smirks:
            raise CatalogError(f"{rxn_id}: smirks mode requires a template")
        smirks = substitute_fragments(str(smirks), fragments)
        if not smirks_is_valid(smirks):
            raise CatalogError(f"{rxn_id}: SMIRKS does not parse")
    else:
        smirks = None

    lookup_raw = raw.get("lookup") or {}
    if mode == "lookup" and not lookup_raw:
        raise CatalogError(f"{rxn_id}: lookup mode requires a lookup table")
    lookup: dict[str, str] = {}
    for key, product in lookup_raw.items():
        if len(str(key)) != 14 or not str(key).isalpha() or not str(key).isupper():
            raise CatalogError(f"{rxn_id}: lookup key {key!r} is not an InChIKey first block")
        try:
            lookup[str(key)] = canonical_smiles(substitute_fragments(str(product), fragments))
        except ChemError as exc:
            raise CatalogError(f"{rxn_id}: lookup product for {key} is unparsable: {exc}") from exc

    uncertainty = float(raw["dg_uncertainty_kj_mol"])
    declared_covered = bool(raw["covered"])
    measured_covered = uncertainty < MAX_USABLE_DG_UNCERTAINTY_KJ_MOL
    if declared_covered != measured_covered:
        raise CatalogError(
            f"{rxn_id}: declared covered={declared_covered} but the recorded uncertainty "
            f"{uncertainty} kJ/mol implies covered={measured_covered} "
            f"(threshold {MAX_USABLE_DG_UNCERTAINTY_KJ_MOL})"
        )

    substrate_filter = raw.get("substrate_filter")
    if substrate_filter is not None:
        substrate_filter = substitute_fragments(str(substrate_filter), fragments)
        if Chem.MolFromSmarts(substrate_filter) is None:
            raise CatalogError(f"{rxn_id}: substrate_filter does not parse")

    return CompiledReaction(
        rxn_id=rxn_id,
        enzyme_name=str(raw["enzyme_name"]),
        ec_number=str(raw["ec_number"]),
        family=str(raw["family"]),
        reaction_class=str(raw["reaction_class"]),
        mode=mode,
        smirks=smirks,
        substrate_filter=substrate_filter,
        lookup=lookup,
        cofactors_in={str(k): int(v) for k, v in (raw["cofactors_in"] or {}).items()},
        cofactors_out={str(k): int(v) for k, v in (raw["cofactors_out"] or {}).items()},
        delta_g_kj_mol=float(raw["delta_g_kj_mol"]),
        dg_uncertainty_kj_mol=uncertainty,
        dg_source=str(raw["dg_source"]),
        dg_formula=raw.get("dg_formula"),
        covered=declared_covered,
        # `dg_cycle` documents a thermodynamic-cycle estimate; it lands in the same
        # provenance field so the release always carries the reason a value is what it is.
        covered_reason=raw.get("covered_reason") or raw.get("dg_cycle"),
        stereo_defined=bool(raw["stereo_defined"]),
        examples=tuple(
            canonical_smiles(substitute_fragments(str(x), fragments))
            for x in (raw.get("examples") or ())
        ),
    )


def validate_reaction(
    reaction: CompiledReaction,
    cofactors: Mapping[str, Cofactor],
    extra_substrates: Mapping[str, tuple[str, ...]] | None = None,
) -> tuple[CompiledReaction, list[BalanceResult]]:
    """Apply a reaction to every known substrate and balance-check each outcome.

    ``extra_substrates`` lets the build step supply substrates discovered by applying
    earlier reactions (an acyl-CoA produced by a ligase, for example), so that templates
    with no hand-written example are still exercised.
    """
    substrates: list[str] = list(reaction.examples)
    if reaction.mode == "lookup":
        substrates.extend(_lookup_substrates(reaction, extra_substrates))
    if extra_substrates:
        substrates.extend(extra_substrates.get(reaction.rxn_id, ()))

    results: list[BalanceResult] = []
    pairs: list[tuple[str, str]] = []
    for substrate in dict.fromkeys(substrates):
        for product in apply_reaction(reaction, substrate):
            results.append(
                check_balance(
                    reaction.rxn_id,
                    substrate,
                    product,
                    reaction.cofactors_in,
                    reaction.cofactors_out,
                    cofactors,
                )
            )
            pairs.append((substrate, product))

    validated = CompiledReaction(**{**reaction.__dict__, "validated_pairs": tuple(pairs)})
    return validated, results


def _lookup_substrates(
    reaction: CompiledReaction,
    extra_substrates: Mapping[str, tuple[str, ...]] | None,
) -> list[str]:
    """Substrates for a lookup reaction, matched to its declared keys."""
    candidates = list(extra_substrates.get(reaction.rxn_id, ())) if extra_substrates else []
    return [s for s in candidates if inchikey_block(s) in reaction.lookup]


def compile_catalog(
    raw_catalog: Mapping[str, Any],
) -> tuple[list[CompiledReaction], dict[str, str]]:
    """Compile every entry, returning the reactions and the fragment table used."""
    fragments = {str(k): str(v) for k, v in (raw_catalog.get("fragments") or {}).items()}
    entries = raw_catalog.get("reactions")
    if not isinstance(entries, list) or not entries:
        raise CatalogError("catalog must define a non-empty 'reactions' list")

    reactions = [compile_reaction(entry, fragments) for entry in entries]
    seen: set[str] = set()
    for reaction in reactions:
        if reaction.rxn_id in seen:
            raise CatalogError(f"duplicate rxn_id {reaction.rxn_id}")
        seen.add(reaction.rxn_id)
    return reactions, fragments


__all__ = [
    "MAX_USABLE_DG_UNCERTAINTY_KJ_MOL",
    "BalanceResult",
    "CatalogError",
    "Cofactor",
    "CompiledReaction",
    "TransformError",
    "apply_reaction",
    "check_balance",
    "compile_catalog",
    "compile_reaction",
    "matches_filter",
    "substitute_fragments",
    "validate_reaction",
]
