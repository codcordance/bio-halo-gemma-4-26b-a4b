"""Applying a frozen catalog reaction to a substrate.

Two transform modes are supported and both are replayable from the frozen reaction
record alone:

``smirks``
    An atom-mapped RDKit reaction template.  Generalises across substrates and is used
    for group transformations (hydroxylation, methylation, decarboxylation, reduction,
    CoA ligation, glycosylation, ...).

``lookup``
    An explicit ``substrate InChIKey first block -> product SMILES`` table.  Used for
    multi-bond-forming enzymes whose chemistry a single SMARTS template cannot express
    honestly (chalcone/stilbene synthases, chalcone isomerase, Pictet-Spengler
    cyclases).  A lookup entry applies only to the substrates it names, so it can never
    silently fabricate chemistry for an unrelated molecule.

Both paths return canonical SMILES sorted lexicographically, so replay is deterministic
across processes and platforms.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache

from rdkit import Chem
from rdkit.Chem import AllChem

from biosynthleadenv.chem.smiles import ChemError, canonical_smiles, inchikey_block, mol_from_smiles

MAX_PRODUCTS = 16


class TransformError(ValueError):
    """Raised when a reaction template is invalid or cannot be applied."""


@lru_cache(maxsize=512)
def _reaction_from_smirks(smirks: str) -> AllChem.ChemicalReaction:
    try:
        reaction = AllChem.ReactionFromSmarts(smirks)
    except (ValueError, RuntimeError) as exc:
        # RDKit raises rather than returning None for text that is not a reaction at all.
        raise TransformError(f"unparsable SMIRKS: {smirks!r} ({exc})") from exc
    if reaction is None:
        raise TransformError(f"unparsable SMIRKS: {smirks!r}")
    try:
        reaction.Initialize()
    except (ValueError, RuntimeError) as exc:
        raise TransformError(f"SMIRKS failed to initialise: {smirks!r} ({exc})") from exc
    if reaction.GetNumReactantTemplates() != 1:
        raise TransformError(
            f"catalog SMIRKS must have exactly one reactant template, found "
            f"{reaction.GetNumReactantTemplates()}; co-substrates are declared as BiGG "
            "cofactor stoichiometry"
        )
    return reaction


def smirks_is_valid(smirks: str) -> bool:
    """True when ``smirks`` parses and initialises as a one-reactant template."""
    try:
        _reaction_from_smirks(smirks)
    except TransformError:
        return False
    return True


def apply_smirks(smirks: str, substrate_smiles: str) -> tuple[str, ...]:
    """Apply a one-reactant SMIRKS template, returning sorted canonical products.

    Products that fail sanitisation are dropped: an unsanitisable product is not a
    molecule and must not enter the pathway graph.
    """
    reaction = _reaction_from_smirks(smirks)
    substrate = mol_from_smiles(substrate_smiles)
    try:
        outcomes = reaction.RunReactants((substrate,), maxProducts=MAX_PRODUCTS)
    except Exception as exc:  # RDKit raises bare RuntimeError on template misuse
        raise TransformError(f"SMIRKS application failed: {exc}") from exc

    products: set[str] = set()
    for outcome in outcomes:
        if len(outcome) != 1:
            # A template that splits the substrate loses mass into an untracked
            # fragment; that is a catalog authoring error, not a pathway result.
            raise TransformError("catalog SMIRKS must produce exactly one product")
        candidate = outcome[0]
        try:
            Chem.SanitizeMol(candidate)
            products.add(canonical_smiles(Chem.MolToSmiles(candidate)))
        except (ValueError, ChemError, Chem.KekulizeException, Chem.AtomValenceException):
            continue
    return tuple(sorted(products))


def apply_lookup(table: Mapping[str, str], substrate_smiles: str) -> tuple[str, ...]:
    """Look up a curated product for ``substrate_smiles`` by InChIKey first block."""
    key = inchikey_block(substrate_smiles)
    product = table.get(key)
    if product is None:
        return ()
    return (canonical_smiles(product),)
