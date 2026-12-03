"""SMILES handling: parsing, canonicalisation and identity keys.

Every identity comparison in the environment goes through this module so that the
verifier, the enumerator and the tools cannot disagree about what "the same molecule"
means.  Connectivity identity is the InChIKey *first block* (``inchikey_block``);
full-stereo identity is the complete InChIKey (``inchikey``).
"""

from __future__ import annotations

from functools import lru_cache

from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

# RDKit chatter on sanitisation failures is expected input-validation noise here:
# failures are reported as structured check results, never as log lines.
RDLogger.DisableLog("rdApp.*")

_CACHE_SIZE = 8192


class ChemError(ValueError):
    """Raised when a SMILES string cannot be parsed or sanitised."""


@lru_cache(maxsize=_CACHE_SIZE)
def mol_from_smiles(smiles: str, *, sanitize: bool = True) -> Chem.Mol:
    """Parse ``smiles`` into an RDKit mol, raising :class:`ChemError` on failure.

    The returned mol is cached and must never be mutated by callers; use
    ``Chem.Mol(mol)`` for a writable copy.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        raise ChemError("empty SMILES")
    mol = Chem.MolFromSmiles(smiles, sanitize=sanitize)
    if mol is None:
        raise ChemError(f"unparsable SMILES: {smiles!r}")
    return mol


def sanitize_ok(smiles: str) -> bool:
    """True when ``smiles`` parses and sanitises cleanly."""
    try:
        mol_from_smiles(smiles)
    except ChemError:
        return False
    return True


@lru_cache(maxsize=_CACHE_SIZE)
def canonical_smiles(smiles: str, *, keep_stereo: bool = True) -> str:
    """Canonical SMILES; with ``keep_stereo=False`` all stereochemistry is stripped."""
    mol = mol_from_smiles(smiles)
    if keep_stereo:
        return Chem.MolToSmiles(mol)
    flat = Chem.Mol(mol)
    Chem.RemoveStereochemistry(flat)
    return Chem.MolToSmiles(flat)


@lru_cache(maxsize=_CACHE_SIZE)
def inchikey(smiles: str) -> str:
    """Full InChIKey (stereo-sensitive)."""
    mol = mol_from_smiles(smiles)
    key = Chem.MolToInchiKey(mol)
    if not key:
        raise ChemError(f"InChIKey generation failed for {smiles!r}")
    return key


def inchikey_block(smiles: str) -> str:
    """First block of the InChIKey: the connectivity-only identity."""
    return inchikey(smiles).split("-")[0]


def molecular_formula(smiles: str) -> str:
    """Hill-system molecular formula, including any charge suffix."""
    return CalcMolFormula(mol_from_smiles(smiles))


def formal_charge(smiles: str) -> int:
    """Net formal charge of the molecule."""
    return Chem.GetFormalCharge(mol_from_smiles(smiles))


def heavy_atom_count(smiles: str) -> int:
    """Number of non-hydrogen atoms."""
    return mol_from_smiles(smiles).GetNumHeavyAtoms()
