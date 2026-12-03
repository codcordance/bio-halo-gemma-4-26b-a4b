"""Tool implementations.

Each handler takes a :class:`ToolContext` and the agent's arguments and returns a plain
JSON-serialisable dict.  Handlers validate their own input and never raise on bad agent
data: a malformed call becomes a structured error that the session accounts for.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from biosynthleadenv.assets.catalog_compile import apply_reaction, matches_filter
from biosynthleadenv.assets.release import AssetRelease
from biosynthleadenv.chem.smiles import ChemError, canonical_smiles, molecular_formula, sanitize_ok
from biosynthleadenv.pharmacology.descriptors import druglikeness
from biosynthleadenv.pharmacology.surrogate import PharmacologyError, TargetPanel
from biosynthleadenv.tasks.records import MODE_FIXED_TARGET, TaskRecord
from biosynthleadenv.tools.schemas import (
    CHECK_PATHWAY_PHYSICS,
    LIST_APPLICABLE_ENZYMES,
    SCORE_PHARMACOLOGY,
    SEARCH_NATIVE_SCAFFOLDS,
)
from biosynthleadenv.tools.shaping import shape_pharmacology_response, shape_physics_response
from biosynthleadenv.verifier.checks import check_balance_all, check_thermodynamics
from biosynthleadenv.verifier.engine import Verifier
from biosynthleadenv.verifier.types import ReplayStep

MAX_LIMIT = 50

# Every tool result is re-sent to the model on every later turn, so an unbounded result
# list quietly consumes the context window and can stall a local endpoint long before the
# call budget runs out.  Results are trimmed to this character budget and the response
# says so, rather than silently returning less than it claims.
MAX_RESPONSE_CHARS = 6000


class ToolError(ValueError):
    """Raised for a malformed tool call; the session converts it into a schema error."""


@dataclass
class ToolContext:
    """Everything a tool handler needs: the release, the manifest, the task, the verifier."""

    release: AssetRelease
    manifest: Any
    task: TaskRecord
    verifier: Verifier

    @property
    def panel(self) -> TargetPanel:
        on_target, off_targets = self.task.panel
        return TargetPanel(on_target=on_target, off_targets=off_targets)

    @property
    def pharmacology_enabled(self) -> bool:
        return self.verifier.pharmacology_enabled and self.task.mode != MODE_FIXED_TARGET


def trim_results(response: dict[str, Any], *, budget: int = MAX_RESPONSE_CHARS) -> dict[str, Any]:
    """Trim a response's ``results`` list to a character budget, saying what was dropped."""
    import json as _json

    results = response.get("results")
    if not isinstance(results, list) or not results:
        return response
    kept: list[Any] = []
    size = len(_json.dumps({k: v for k, v in response.items() if k != "results"}))
    for row in results:
        row_size = len(_json.dumps(row, default=str)) + 1
        if kept and size + row_size > budget:
            break
        kept.append(row)
        size += row_size
    if len(kept) < len(results):
        response["results"] = kept
        response["results_truncated"] = True
        response["results_total"] = len(results)
        response["results_note"] = (
            f"{len(results) - len(kept)} further result(s) were trimmed to keep the "
            "transcript small; narrow the query or lower 'limit' to see different ones."
        )
    return response


def _require_string(arguments: dict[str, Any], name: str) -> str:
    value = arguments.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"{name!r} must be a non-empty string")
    return value.strip()


def _limit(arguments: dict[str, Any], default: int) -> int:
    value = arguments.get("limit", default)
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ToolError("'limit' must be an integer") from exc
    return max(1, min(number, MAX_LIMIT))


def search_native_scaffolds(context: ToolContext, arguments: dict[str, Any]) -> dict[str, Any]:
    """Search native cytosolic metabolites usable as starting points.

    An empty query means "no text filter": browsing by molecular weight alone is a
    reasonable request and should not cost the agent a schema error.
    """
    if "query" not in arguments or not isinstance(arguments["query"], str):
        raise ToolError("'query' must be a string (empty means no text filter)")
    query = arguments["query"].strip().lower()
    try:
        min_mw = float(arguments.get("min_mw", 0) or 0)
        max_mw = float(arguments.get("max_mw", 1000) or 1000)
    except (TypeError, ValueError) as exc:
        raise ToolError("'min_mw' and 'max_mw' must be numbers") from exc
    limit = _limit(arguments, 10)

    capacities = context.release.baseline.get("native_flux_capacity", {})
    results: list[dict[str, Any]] = []
    for bigg_id, record in sorted(context.release.metabolites.items()):
        if record["compartment"] != "c":
            continue
        haystack = f"{bigg_id} {record['name']} {record.get('family_role') or ''}".lower()
        if query and query not in haystack and not _token_match(query, haystack):
            continue
        try:
            weight = _molecular_weight(record["smiles"])
        except ChemError:
            continue
        if not min_mw <= weight <= max_mw:
            continue
        results.append(
            {
                "bigg_id": bigg_id,
                "name": record["name"],
                "smiles": record["smiles"],
                "mw": round(weight, 1),
                "native_flux_capacity": capacities.get(bigg_id),
                "is_enumeration_seed": bool(record.get("enumeration_seed")),
            }
        )
        if len(results) >= limit:
            break
    return trim_results(
        {
            "tool": SEARCH_NATIVE_SCAFFOLDS,
            "query": query,
            "results": results,
            "note": (
                "native_flux_capacity is the maximum demand flux the wild-type model "
                "can carry for that metabolite at the biomass floor, in mmol/gDW/hr; "
                "null means it was not precomputed in this release."
            ),
        }
    )


def _token_match(query: str, haystack: str) -> bool:
    tokens = [token for token in query.replace(",", " ").split() if token]
    return bool(tokens) and all(token in haystack for token in tokens)


def _molecular_weight(smiles: str) -> float:
    from rdkit.Chem import Descriptors

    from biosynthleadenv.chem.smiles import mol_from_smiles

    return float(Descriptors.MolWt(mol_from_smiles(smiles)))


def list_applicable_enzymes(context: ToolContext, arguments: dict[str, Any]) -> dict[str, Any]:
    """List catalog reactions that act on a substrate, with cofactors and ΔrG′."""
    substrate = _require_string(arguments, "substrate_smiles")
    if not sanitize_ok(substrate):
        raise ToolError(f"'substrate_smiles' is not a valid SMILES: {substrate!r}")
    class_filter = arguments.get("reaction_class_filter")
    if class_filter is not None and not isinstance(class_filter, str):
        raise ToolError("'reaction_class_filter' must be a string when provided")
    limit = _limit(arguments, 20)

    substrate = canonical_smiles(substrate)
    results: list[dict[str, Any]] = []
    for rxn_id, reaction in sorted(context.release.reactions.items()):
        if class_filter and reaction.reaction_class != class_filter:
            continue
        if not matches_filter(substrate, reaction.substrate_filter):
            continue
        products = apply_reaction(reaction, substrate)
        if not products:
            continue
        for product in products[:2]:
            results.append(
                {
                    "rxn_id": rxn_id,
                    "ec_number": reaction.ec_number,
                    "enzyme_name": reaction.enzyme_name,
                    "reaction_class": reaction.reaction_class,
                    "family": reaction.family,
                    "cofactors_in_bigg": dict(reaction.cofactors_in),
                    "cofactors_out_bigg": dict(reaction.cofactors_out),
                    "delta_g_kj_mol": reaction.delta_g_kj_mol,
                    "delta_g_uncertainty_kj_mol": reaction.dg_uncertainty_kj_mol,
                    "thermodynamic_estimate_covered": reaction.covered,
                    "product_smiles": product,
                }
            )
        if len(results) >= limit:
            break
    return trim_results(
        {
            "tool": LIST_APPLICABLE_ENZYMES,
            "substrate_smiles": substrate,
            "results": results[:limit],
            "catalog_size": len(context.release.reactions),
        }
    )


def score_pharmacology(context: ToolContext, arguments: dict[str, Any]) -> dict[str, Any]:
    """Score a candidate molecule against the task's panel, quantized."""
    smiles = _require_string(arguments, "smiles")
    if not sanitize_ok(smiles):
        raise ToolError(f"'smiles' is not a valid SMILES: {smiles!r}")
    if not context.pharmacology_enabled:
        return {
            "tool": SCORE_PHARMACOLOGY,
            "disabled": True,
            "reason": (
                "score_pharmacology is disabled for this task: fixed-target mode, or the "
                f"active rung ({context.manifest['rung']}) ships without pharmacology."
            ),
        }
    try:
        predictions = context.verifier.oracle.predict_panel(context.panel, smiles)
    except PharmacologyError as exc:
        raise ToolError(str(exc)) from exc
    response = shape_pharmacology_response(
        predictions, context.panel, druglikeness(smiles), context.manifest
    )
    response["tool"] = SCORE_PHARMACOLOGY
    response["smiles"] = canonical_smiles(smiles)
    return response


def check_pathway_physics(context: ToolContext, arguments: dict[str, Any]) -> dict[str, Any]:
    """Check stoichiometry, thermodynamics and flux feasibility without submitting."""
    starting = _require_string(arguments, "starting_bigg_id")
    steps_raw = arguments.get("steps")
    if not isinstance(steps_raw, list) or not steps_raw:
        raise ToolError("'steps' must be a non-empty list of pathway steps")

    rxn_ids: list[str] = []
    for item in steps_raw:
        if isinstance(item, str):
            rxn_ids.append(item)
        elif isinstance(item, dict) and item.get("rxn_id"):
            rxn_ids.append(str(item["rxn_id"]))
        else:
            raise ToolError("each step must be a string or an object with 'rxn_id'")

    record = context.release.metabolite(starting)
    if record is None:
        return shape_physics_response(
            stoichiometry_valid=False,
            net_dg_kj_mol=None,
            max_step_dg_kj_mol=None,
            lp_status="not_run",
            biomass_fraction=None,
            demand_flux=None,
            manifest=context.manifest,
            detail={"error": f"unknown or unmapped starting metabolite {starting!r}"},
        )

    reactions = []
    for rxn_id in rxn_ids:
        reaction = context.release.reaction(rxn_id)
        if reaction is None:
            return shape_physics_response(
                stoichiometry_valid=False,
                net_dg_kj_mol=None,
                max_step_dg_kj_mol=None,
                lp_status="not_run",
                biomass_fraction=None,
                demand_flux=None,
                manifest=context.manifest,
                detail={"error": f"unknown rxn_id {rxn_id!r}"},
            )
        reactions.append(reaction)

    # Replay the chain exactly as the verifier would, taking the first product at each
    # step so the tool reports the same chemistry the verifier will.
    current = record["smiles"]
    replay: list[ReplayStep] = []
    for index, reaction in enumerate(reactions, 1):
        products = apply_reaction(reaction, current)
        if not products:
            return shape_physics_response(
                stoichiometry_valid=False,
                net_dg_kj_mol=None,
                max_step_dg_kj_mol=None,
                lp_status="not_run",
                biomass_fraction=None,
                demand_flux=None,
                manifest=context.manifest,
                detail={
                    "error": "dead end",
                    "step": index,
                    "rxn_id": reaction.rxn_id,
                    "substrate_smiles": current,
                },
            )
        replay.append(
            ReplayStep(
                index=index,
                rxn_id=reaction.rxn_id,
                substrate_smiles=current,
                product_smiles=products[0],
            )
        )
        current = products[0]

    balance = check_balance_all(tuple(replay), reactions, context.release, context.manifest)
    thermo = check_thermodynamics(reactions, context.manifest)

    from biosynthleadenv.verifier.checks import check_fba

    fba_result, outcome = check_fba(
        context.verifier.model,
        tuple(replay),
        reactions,
        context.release,
        context.manifest,
        starting_bigg_id=starting,
        native_index=context.verifier.native_index,
    )
    return shape_physics_response(
        stoichiometry_valid=balance.passed,
        net_dg_kj_mol=thermo.detail.get("net_dg_kj_mol"),
        max_step_dg_kj_mol=thermo.detail.get("max_step_dg_kj_mol"),
        lp_status=(outcome.status if outcome else "not_run"),
        biomass_fraction=(outcome.biomass_fraction if outcome else None),
        demand_flux=(outcome.demand_flux if outcome else None),
        manifest=context.manifest,
        detail={
            "tool": CHECK_PATHWAY_PHYSICS,
            "final_product_smiles": current,
            "final_product_formula": molecular_formula(current),
            "stoichiometry_reason": str(balance.reason) if balance.reason else None,
            "thermodynamics_reason": str(thermo.reason) if thermo.reason else None,
            "fba_reason": str(fba_result.reason) if fba_result.reason else None,
            "steps": [step.to_dict() for step in replay],
        },
    )


HANDLERS = {
    SEARCH_NATIVE_SCAFFOLDS: search_native_scaffolds,
    LIST_APPLICABLE_ENZYMES: list_applicable_enzymes,
    SCORE_PHARMACOLOGY: score_pharmacology,
    CHECK_PATHWAY_PHYSICS: check_pathway_physics,
}
