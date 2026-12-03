"""Deterministic chemistry primitives shared by the verifier, generator and tools.

Only RDKit is imported here.  Nothing in this package reads the manifest, so callers
pass precision and policy in explicitly.
"""

from biosynthleadenv.chem.balance import (
    ElementCount,
    balance_delta,
    count_elements_from_formula,
    count_elements_from_smiles,
    is_balanced,
)
from biosynthleadenv.chem.smiles import (
    ChemError,
    canonical_smiles,
    formal_charge,
    inchikey,
    inchikey_block,
    mol_from_smiles,
    molecular_formula,
    sanitize_ok,
)
from biosynthleadenv.chem.transform import (
    TransformError,
    apply_lookup,
    apply_smirks,
)

__all__ = [
    "ChemError",
    "ElementCount",
    "TransformError",
    "apply_lookup",
    "apply_smirks",
    "balance_delta",
    "canonical_smiles",
    "count_elements_from_formula",
    "count_elements_from_smiles",
    "formal_charge",
    "inchikey",
    "inchikey_block",
    "is_balanced",
    "mol_from_smiles",
    "molecular_formula",
    "sanitize_ok",
]
