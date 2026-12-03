"""Forward pathway enumeration.

Breadth-first from native cytosolic precursors, applying every frozen catalog reaction
whose template matches the current molecule.  The frontier is deduplicated by InChIKey
first block and the walk stops at the manifest's node cap.

Tasks are generated *from* what this produces, never the other way round, so every
shipped task has at least two verified solutions by construction.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from biosynthleadenv.assets.catalog_compile import apply_reaction
from biosynthleadenv.assets.release import AssetRelease
from biosynthleadenv.chem.smiles import ChemError, inchikey_block

# More than this many distinct routes to one product adds no information to a task but
# multiplies the FBA bill, so the walk keeps the first few.
MAX_ROUTES_PER_PRODUCT = 3


@dataclass(frozen=True)
class Pathway:
    """One enumerated route: an ordered reaction list and its terminal product."""

    starting_bigg_id: str
    rxn_ids: tuple[str, ...]
    intermediates: tuple[str, ...]
    final_smiles: str

    @property
    def depth(self) -> int:
        return len(self.rxn_ids)

    @property
    def block(self) -> str:
        return inchikey_block(self.final_smiles)

    @property
    def uses_uncovered(self) -> bool:
        """Set by the caller; kept as a method on the enumerator's report instead."""
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "starting_bigg_id": self.starting_bigg_id,
            "rxn_ids": list(self.rxn_ids),
            "final_smiles": self.final_smiles,
            "depth": self.depth,
            "inchikey_block": self.block,
        }


def enumerate_pathways(
    release: AssetRelease,
    *,
    seeds: dict[str, str] | None = None,
    max_depth: int = 4,
    node_cap: int = 200_000,
    covered_only: bool = True,
) -> Iterator[Pathway]:
    """Yield every pathway reachable within ``max_depth`` steps.

    ``covered_only`` drops reactions whose thermodynamic estimate is uncovered, because
    a pathway using one cannot pass check 3 and spending enumeration budget on it is
    waste.  The dropped set is published in the generation report.
    """
    reactions = [
        reaction
        for reaction in release.reactions.values()
        if reaction.covered or not covered_only
    ]
    starting = seeds if seeds is not None else _default_seeds(release)

    # frontier: list of (molecule, pathway)
    frontier: list[tuple[str, Pathway]] = []
    for bigg_id, smiles in sorted(starting.items()):
        frontier.append(
            (
                smiles,
                Pathway(
                    starting_bigg_id=bigg_id,
                    rxn_ids=(),
                    intermediates=(),
                    final_smiles=smiles,
                ),
            )
        )

    routes_per_block: dict[str, int] = {}
    nodes = 0

    for _ in range(max_depth):
        next_frontier: list[tuple[str, Pathway]] = []
        for molecule, pathway in frontier:
            for reaction in reactions:
                try:
                    products = apply_reaction(reaction, molecule)
                except Exception:  # noqa: BLE001 - a template failure is not a pathway
                    continue
                for product in products:
                    try:
                        block = inchikey_block(product)
                    except ChemError:
                        continue
                    if routes_per_block.get(block, 0) >= MAX_ROUTES_PER_PRODUCT:
                        continue
                    extended = Pathway(
                        starting_bigg_id=pathway.starting_bigg_id,
                        rxn_ids=(*pathway.rxn_ids, reaction.rxn_id),
                        intermediates=(*pathway.intermediates, product),
                        final_smiles=product,
                    )
                    routes_per_block[block] = routes_per_block.get(block, 0) + 1
                    nodes += 1
                    yield extended
                    next_frontier.append((product, extended))
                    if nodes >= node_cap:
                        return
        frontier = next_frontier
        if not frontier:
            return


def _default_seeds(release: AssetRelease) -> dict[str, str]:
    return {
        bigg_id: record["smiles"]
        for bigg_id, record in release.metabolites.items()
        if record.get("enumeration_seed")
    }


def enumeration_report(
    release: AssetRelease,
    pathways: list[Pathway],
    *,
    covered_only: bool,
) -> dict[str, Any]:
    """Summarise an enumeration run for the generation report."""
    blocks = {pathway.block for pathway in pathways}
    by_depth: dict[int, int] = {}
    for pathway in pathways:
        by_depth[pathway.depth] = by_depth.get(pathway.depth, 0) + 1
    excluded = [
        reaction.rxn_id for reaction in release.reactions.values() if not reaction.covered
    ]
    return {
        "pathways": len(pathways),
        "distinct_products": len(blocks),
        "by_depth": dict(sorted(by_depth.items())),
        "covered_only": covered_only,
        "reactions_excluded_as_uncovered": sorted(excluded) if covered_only else [],
        "seeds": sorted({pathway.starting_bigg_id for pathway in pathways}),
    }
