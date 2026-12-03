"""Independent reaction replay.

The verifier never trusts a submission's own chemistry.  It takes the starting BiGG id
and the ordered ``rxn_id`` list, applies each frozen reaction itself, and requires the
claimed ``final_smiles`` to be genuinely reachable that way.

A reaction template can match a substrate in more than one place, so replay carries the
*set* of molecules reachable at each depth (bounded, deduplicated by InChIKey first
block) and then selects the branch that ends at the claimed product.  A declared
per-step ``product_smiles`` prunes the search and is checked rather than believed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from biosynthleadenv.assets.catalog_compile import CompiledReaction, apply_reaction
from biosynthleadenv.chem.smiles import ChemError, canonical_smiles, inchikey, inchikey_block
from biosynthleadenv.verifier.types import Reason, ReplayStep

# A single template rarely yields more than a handful of distinct products; this bound
# keeps a pathological substrate from turning replay into a search.
MAX_BRANCH_PER_STEP = 24
MAX_FRONTIER = 64


@dataclass(frozen=True)
class ReplayResult:
    """Either a replayed pathway or the reason replay failed."""

    steps: tuple[ReplayStep, ...]
    reason: Reason | None
    detail: dict[str, Any]

    @property
    def ok(self) -> bool:
        return self.reason is None

    @property
    def final_product(self) -> str | None:
        return self.steps[-1].product_smiles if self.steps else None


def _match(left: str, right: str, *, stereo: bool) -> bool:
    if stereo:
        return inchikey(left) == inchikey(right)
    return inchikey_block(left) == inchikey_block(right)


def replay_pathway(
    starting_smiles: str,
    reactions: list[CompiledReaction],
    declared_products: list[str | None],
    final_smiles: str,
) -> ReplayResult:
    """Replay ``reactions`` from ``starting_smiles`` and reach ``final_smiles``.

    ``reactions`` and ``declared_products`` are positionally aligned with the submitted
    pathway.  Stereochemistry gates only where the reaction record says
    ``stereo_defined`` (plan section 8, frozen stereo policy); elsewhere comparison is by
    InChIKey first block and submitted stereocentres are diagnostics only.
    """
    try:
        start = canonical_smiles(starting_smiles)
        target = canonical_smiles(final_smiles)
    except ChemError as exc:
        return ReplayResult((), Reason.UNPARSABLE_SMILES, {"error": str(exc)})

    # Each frontier entry is (molecule, path-so-far).
    frontier: list[tuple[str, tuple[ReplayStep, ...]]] = [(start, ())]

    for index, (reaction, declared) in enumerate(zip(reactions, declared_products, strict=True)):
        next_frontier: list[tuple[str, tuple[ReplayStep, ...]]] = []
        seen: set[str] = set()
        for substrate, path in frontier:
            try:
                products = apply_reaction(reaction, substrate)
            except Exception as exc:  # noqa: BLE001 - a bad template is a graph failure
                return ReplayResult(
                    path,
                    Reason.REPLAY_DEAD_END,
                    {
                        "step": index + 1,
                        "rxn_id": reaction.rxn_id,
                        "error": str(exc)[:200],
                    },
                )
            for product in products[:MAX_BRANCH_PER_STEP]:
                if declared and not _match(product, declared, stereo=reaction.stereo_defined):
                    continue
                key = (
                    inchikey(product) if reaction.stereo_defined else inchikey_block(product)
                )
                if key in seen:
                    continue
                seen.add(key)
                next_frontier.append(
                    (
                        product,
                        (
                            *path,
                            ReplayStep(
                                index=index + 1,
                                rxn_id=reaction.rxn_id,
                                substrate_smiles=substrate,
                                product_smiles=product,
                            ),
                        ),
                    )
                )
                if len(next_frontier) >= MAX_FRONTIER:
                    break

        if not next_frontier:
            reason = Reason.STEP_PRODUCT_MISMATCH if declared else Reason.REPLAY_DEAD_END
            return ReplayResult(
                frontier[0][1] if frontier else (),
                reason,
                {
                    "step": index + 1,
                    "rxn_id": reaction.rxn_id,
                    "substrate_smiles": frontier[0][0] if frontier else None,
                    "declared_product": declared,
                    "reachable_products": list(
                        apply_reaction(reaction, frontier[0][0])[:5] if frontier else []
                    ),
                },
            )
        frontier = next_frontier

    stereo_final = any(reaction.stereo_defined for reaction in reactions[-1:])
    for molecule, path in frontier:
        if _match(molecule, target, stereo=stereo_final):
            return ReplayResult(path, None, {"stereo_compared": stereo_final})

    # Connectivity reached but stereochemistry disagreed on a stereo-gated reaction.
    if stereo_final:
        for molecule, path in frontier:
            if _match(molecule, target, stereo=False):
                return ReplayResult(
                    path,
                    Reason.STEREO_MISMATCH,
                    {
                        "claimed": target,
                        "replayed": molecule,
                        "note": "connectivity matches; this reaction is stereo-gated",
                    },
                )

    return ReplayResult(
        frontier[0][1],
        Reason.FINAL_SMILES_UNREACHABLE,
        {
            "claimed": target,
            "claimed_block": inchikey_block(target),
            "reachable": [molecule for molecule, _ in frontier[:5]],
            "reachable_blocks": [inchikey_block(m) for m, _ in frontier[:5]],
        },
    )
