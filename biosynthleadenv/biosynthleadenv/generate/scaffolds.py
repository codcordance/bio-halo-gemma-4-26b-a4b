"""Scaffolds and similarity grouping, for task anchoring and split assignment."""

from __future__ import annotations

from functools import lru_cache

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from biosynthleadenv.chem.smiles import canonical_smiles
from biosynthleadenv.pharmacology.descriptors import morgan_fingerprint, tanimoto


@lru_cache(maxsize=8192)
def bemis_murcko(smiles: str) -> str:
    """Bemis-Murcko scaffold as canonical SMILES; the molecule itself if acyclic.

    The mol is re-parsed from a freshly written SMILES string rather than reused from the
    shared cache: ``MurckoDecompose`` raises ``RuntimeError: bad any cast`` on molecules
    that still carry properties from an earlier operation.
    """
    flat = canonical_smiles(smiles, keep_stereo=False)
    mol = Chem.MolFromSmiles(flat)
    if mol is None:
        return flat
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        text = Chem.MolToSmiles(scaffold)
    except (RuntimeError, ValueError):
        return flat
    return text or flat


@lru_cache(maxsize=8192)
def generic_scaffold(smiles: str) -> str:
    """Bemis-Murcko framework with atom types and bond orders erased."""
    scaffold_smiles = bemis_murcko(smiles)
    scaffold = Chem.MolFromSmiles(scaffold_smiles)
    if scaffold is None:
        return scaffold_smiles
    try:
        generic = MurckoScaffold.MakeScaffoldGeneric(scaffold)
    except Exception:  # noqa: BLE001 - some scaffolds cannot be genericised
        return scaffold_smiles
    return Chem.MolToSmiles(generic)


def group_by_scaffold(smiles_list: list[str]) -> dict[str, list[str]]:
    """Group molecules by Bemis-Murcko scaffold."""
    groups: dict[str, list[str]] = {}
    for smiles in smiles_list:
        groups.setdefault(bemis_murcko(smiles), []).append(smiles)
    return groups


def scaffolds_too_similar(left: str, right: str, *, tanimoto_max: float) -> bool:
    """True when two scaffolds are closer than the split policy allows."""
    if left == right:
        return True
    try:
        similarity = tanimoto(morgan_fingerprint(left), morgan_fingerprint(right))
    except Exception:  # noqa: BLE001 - an unparsable scaffold cannot be compared
        return False
    return similarity > tanimoto_max


def merge_similar_scaffolds(scaffolds: list[str], *, tanimoto_max: float) -> dict[str, str]:
    """Map each scaffold to a representative, merging scaffolds above the threshold.

    Split assignment must keep *similar* scaffolds together, not just identical ones, or
    a near-duplicate scaffold leaks across the boundary.  Greedy single-link clustering
    over a few hundred scaffolds, deterministic in sorted order.
    """
    representatives: list[str] = []
    mapping: dict[str, str] = {}
    for scaffold in sorted(scaffolds):
        for representative in representatives:
            if scaffolds_too_similar(scaffold, representative, tanimoto_max=tanimoto_max):
                mapping[scaffold] = representative
                break
        else:
            representatives.append(scaffold)
            mapping[scaffold] = scaffold
    return mapping
