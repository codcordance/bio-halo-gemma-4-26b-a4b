"""Loading the frozen metabolic model and computing its reproducible baseline.

The baseline is what check 4 compares an episode model against: the wild-type biomass
flux, the exact exchange-reaction set, and a signature over that set.  ``model_diff``
later asserts that an episode model differs from this baseline by exactly the submitted
heterologous steps plus one demand reaction.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import cobra
from cobra.io import read_sbml_model

from biosynthleadenv.assets.catalog_compile import Cofactor


class ModelError(RuntimeError):
    """Raised when the metabolic model cannot be loaded or solved."""


@lru_cache(maxsize=2)
def load_model(path: str | Path) -> cobra.Model:
    """Load an SBML model.  Cached per process; callers must not mutate the result.

    Use ``with model:`` for scoped modifications — COBRApy reverts them on exit, which is
    how the verifier adds heterologous steps without touching the frozen baseline.
    """
    target = Path(path)
    if not target.is_file():
        raise ModelError(f"metabolic model not found: {target}")
    try:
        return read_sbml_model(str(target))
    except Exception as exc:  # cobra raises a variety of parse errors
        raise ModelError(f"could not read SBML model {target}: {exc}") from exc


def cofactor_table(model: cobra.Model) -> dict[str, Cofactor]:
    """Every metabolite as a :class:`Cofactor` record (formula and charge)."""
    table: dict[str, Cofactor] = {}
    for metabolite in model.metabolites:
        if not metabolite.formula:
            continue
        table[metabolite.id] = Cofactor(
            bigg_id=metabolite.id,
            formula=metabolite.formula,
            charge=int(metabolite.charge or 0),
        )
    return table


def exchange_signature(model: cobra.Model) -> str:
    """SHA256 over the exchange set and its bounds — the 'no new exchanges' invariant."""
    digest = hashlib.sha256()
    for reaction in sorted(model.exchanges, key=lambda r: r.id):
        digest.update(
            f"{reaction.id}|{reaction.lower_bound:.6f}|{reaction.upper_bound:.6f}\n".encode()
        )
    return digest.hexdigest()


def objective_reaction_id(model: cobra.Model) -> str:
    """The id of the single objective (biomass) reaction."""
    active = [r.id for r in model.reactions if r.objective_coefficient]
    if len(active) != 1:
        raise ModelError(f"expected exactly one objective reaction, found {active}")
    return active[0]


def compute_baseline(model: cobra.Model, *, decimals: int = 6) -> dict[str, Any]:
    """Solve the wild-type model and record everything check 4 needs to compare against."""
    solution = model.optimize()
    if solution.status != "optimal":
        raise ModelError(f"wild-type model is not optimal: {solution.status}")
    return {
        "model_id": model.id,
        "reactions": len(model.reactions),
        "metabolites": len(model.metabolites),
        "genes": len(model.genes),
        "biomass_reaction": objective_reaction_id(model),
        "wild_type_biomass": round(float(solution.objective_value), decimals),
        "exchange_count": len(model.exchanges),
        "exchange_signature": exchange_signature(model),
        "exchange_ids": sorted(r.id for r in model.exchanges),
        "solver": str(model.solver.interface.__name__).rsplit(".", 1)[-1],
        # Every metabolite id, so check 1 can tell "not in the model" from "in the model
        # but without a validated structure".
        "all_metabolite_ids": sorted(m.id for m in model.metabolites),
        # Formula and charge for every metabolite, so check 2 can balance cofactors that
        # have no SMILES of their own (h_c, o2_c, ppi_c and the rest).
        "cofactors": {
            metabolite.id: {
                "formula": metabolite.formula,
                "charge": int(metabolite.charge or 0),
            }
            for metabolite in sorted(model.metabolites, key=lambda m: m.id)
            if metabolite.formula
        },
    }


def solver_version() -> dict[str, str]:
    """Name and version of the LP solver actually in use.

    The solver is pinned by name *and* exact version in the release, because an LP
    solver change can move a flux enough to matter even when every gate still holds.
    """
    from importlib.metadata import PackageNotFoundError, version

    def _version(distribution: str) -> str:
        try:
            return str(version(distribution))
        except PackageNotFoundError:
            return "unknown"

    try:
        import swiglpk  # noqa: F401
    except ImportError:  # pragma: no cover - environment without glpk
        return {"name": "optlang-default", "version": _version("optlang")}
    return {"name": "glpk", "version": _version("swiglpk"), "binding": "swiglpk"}
