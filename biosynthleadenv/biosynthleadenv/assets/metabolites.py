"""Building the validated BiGG -> SMILES table.

The frozen model is the authority on formula, charge and connectivity.  A SMILES entry
is accepted only if it is the same molecule as the model's metabolite, differing at most
by protonation — and the number of protons is recorded so that check 2 can account for
it explicitly instead of hiding it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import cobra

from biosynthleadenv.chem.balance import (
    balance_delta,
    count_elements_from_formula,
    count_elements_from_smiles,
    strip_charge_suffix,
)
from biosynthleadenv.chem.smiles import (
    ChemError,
    canonical_smiles,
    formal_charge,
    inchikey,
    inchikey_block,
)


def _model_inchikey(metabolite: cobra.Metabolite) -> str | None:
    key = metabolite.annotation.get("inchi_key")
    if isinstance(key, list):
        key = key[0] if key else None
    return str(key) if key else None


def _reconcile(
    metabolite: cobra.Metabolite,
    smiles: str,
) -> tuple[dict[str, Any] | None, str]:
    """Validate one candidate SMILES against the model metabolite.

    Returns ``(record, reason)``; ``record`` is ``None`` when the candidate is rejected.
    """
    try:
        canonical = canonical_smiles(smiles)
        smiles_charge = formal_charge(canonical)
        smiles_elements = count_elements_from_smiles(canonical)
        computed_key = inchikey(canonical)
    except ChemError as exc:
        return None, f"unparsable: {exc}"

    if not metabolite.formula:
        return None, "model metabolite has no formula"

    model_elements = count_elements_from_formula(strip_charge_suffix(metabolite.formula))
    model_charge = int(metabolite.charge or 0)
    proton_delta = smiles_charge - model_charge

    delta = balance_delta(smiles_elements, model_elements)
    expected = {"H": proton_delta} if proton_delta else {}
    if delta != expected:
        return None, (
            f"not a protonation variant of the model species: element delta {delta}, "
            f"expected {expected} for charge delta {proton_delta}"
        )

    model_key = _model_inchikey(metabolite)
    agreement = "unknown"
    if model_key:
        if model_key == computed_key:
            agreement = "full"
        elif model_key.split("-")[0] == computed_key.split("-")[0]:
            agreement = "connectivity"
        else:
            return None, (
                f"connectivity mismatch: model {model_key.split('-')[0]} vs "
                f"structure {computed_key.split('-')[0]}"
            )

    return (
        {
            "bigg_id": metabolite.id,
            "name": metabolite.name,
            "compartment": metabolite.compartment,
            "model_formula": metabolite.formula,
            "model_charge": model_charge,
            "model_inchikey": model_key,
            "smiles": canonical,
            "inchikey": computed_key,
            "inchikey_block": inchikey_block(canonical),
            "smiles_charge": smiles_charge,
            # Protons to add to the *model* species to obtain `smiles`.  Check 2 adds
            # this many explicit H+ to the first step's left-hand side.
            "protonation_delta_h": proton_delta,
            "inchikey_agreement": agreement,
        },
        "accepted",
    )


def build_metabolite_table(
    model: cobra.Model,
    metanetx: Mapping[str, Any],
    curated: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Merge curated and MetaNetX structures into one validated table.

    Curated entries win, because they were written to match the model's protonation
    state.  Every accepted record carries its provenance and its protonation delta.
    """
    curated_by_id = {
        str(entry["bigg_id"]): entry for entry in (curated.get("metabolites") or [])
    }
    metanetx_by_id = metanetx.get("metabolites") or {}

    records: dict[str, dict[str, Any]] = {}
    rejected: list[dict[str, str]] = []
    counts = {"curated": 0, "metanetx": 0, "rejected": 0, "seeds": 0}

    for metabolite in model.metabolites:
        candidates: list[tuple[str, str, dict[str, Any]]] = []
        curated_entry = curated_by_id.get(metabolite.id)
        if curated_entry:
            candidates.append(("curated", str(curated_entry["smiles"]), curated_entry))
        metanetx_entry = metanetx_by_id.get(metabolite.id)
        if metanetx_entry and metanetx_entry.get("smiles"):
            candidates.append(("metanetx", str(metanetx_entry["smiles"]), metanetx_entry))

        for provenance, smiles, entry in candidates:
            record, reason = _reconcile(metabolite, smiles)
            if record is None:
                rejected.append(
                    {"bigg_id": metabolite.id, "provenance": provenance, "reason": reason}
                )
                continue
            record["provenance"] = provenance
            record["enumeration_seed"] = bool(entry.get("enumeration_seed", False))
            record["family_role"] = entry.get("family_role")
            record["precursor"] = metabolite.compartment == "c"
            records[metabolite.id] = record
            counts[provenance] += 1
            if record["enumeration_seed"]:
                counts["seeds"] += 1
            break

    counts["rejected"] = len(rejected)
    missing_curated = sorted(set(curated_by_id) - set(records))
    report = {
        "model_metabolites": len(model.metabolites),
        "mapped": len(records),
        "cytosolic_mapped": sum(1 for r in records.values() if r["compartment"] == "c"),
        "enumeration_seeds": sorted(
            bigg_id for bigg_id, r in records.items() if r["enumeration_seed"]
        ),
        "provenance_counts": counts,
        "rejected": rejected[:50],
        "rejected_total": len(rejected),
        "curated_not_accepted": missing_curated,
        "inchikey_agreement": {
            level: sum(1 for r in records.values() if r["inchikey_agreement"] == level)
            for level in ("full", "connectivity", "unknown")
        },
    }
    return records, report
