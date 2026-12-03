"""Molecular descriptors, fingerprints and drug-likeness.

All values are computed from the canonical SMILES with no randomness, so two processes
on two platforms produce bit-identical results.  Rounding to gate precision is the
caller's job: this module returns full precision and the verifier rounds before
comparing (plan section 8, determinism).
"""

from __future__ import annotations

import base64
from functools import lru_cache

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import QED, Crippen, Descriptors, FilterCatalog, rdFingerprintGenerator
from rdkit.Chem.rdMolDescriptors import (
    CalcFractionCSP3,
    CalcNumAromaticRings,
    CalcNumHBA,
    CalcNumHBD,
    CalcNumRings,
    CalcNumRotatableBonds,
    CalcTPSA,
)

from biosynthleadenv.chem.smiles import canonical_smiles, mol_from_smiles

FINGERPRINT_BITS = 2048
FINGERPRINT_RADIUS = 2

DESCRIPTOR_NAMES: tuple[str, ...] = (
    "mw",
    "logp",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "aromatic_rings",
    "rings",
    "fraction_csp3",
    "heavy_atoms",
    "formal_charge",
    "qed",
)

_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=FINGERPRINT_RADIUS, fpSize=FINGERPRINT_BITS
)


@lru_cache(maxsize=1)
def _pains_catalog() -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    return FilterCatalog.FilterCatalog(params)


@lru_cache(maxsize=8192)
def morgan_fingerprint(smiles: str) -> DataStructs.ExplicitBitVect:
    """ECFP4-style Morgan fingerprint as an RDKit bit vector."""
    return _GENERATOR.GetFingerprint(mol_from_smiles(smiles))


def fingerprint_to_base64(fingerprint: DataStructs.ExplicitBitVect) -> str:
    """Compact, JSON-safe encoding for storing a fingerprint in a release."""
    return base64.b64encode(DataStructs.BitVectToBinaryText(fingerprint)).decode("ascii")


def fingerprint_from_base64(payload: str) -> DataStructs.ExplicitBitVect:
    """Inverse of :func:`fingerprint_to_base64`."""
    return DataStructs.CreateFromBinaryText(base64.b64decode(payload.encode("ascii")))


def tanimoto(left: DataStructs.ExplicitBitVect, right: DataStructs.ExplicitBitVect) -> float:
    """Tanimoto similarity between two fingerprints."""
    return float(DataStructs.TanimotoSimilarity(left, right))


def bulk_tanimoto(
    query: DataStructs.ExplicitBitVect,
    references: list[DataStructs.ExplicitBitVect],
) -> np.ndarray:
    """Tanimoto similarity of ``query`` against every reference, in reference order."""
    if not references:
        return np.zeros(0, dtype=float)
    return np.asarray(DataStructs.BulkTanimotoSimilarity(query, references), dtype=float)


@lru_cache(maxsize=8192)
def descriptor_vector(smiles: str) -> tuple[float, ...]:
    """The 12 descriptors named in :data:`DESCRIPTOR_NAMES`, in that order."""
    mol = mol_from_smiles(smiles)
    return (
        float(Descriptors.MolWt(mol)),
        float(Crippen.MolLogP(mol)),
        float(CalcTPSA(mol)),
        float(CalcNumHBD(mol)),
        float(CalcNumHBA(mol)),
        float(CalcNumRotatableBonds(mol)),
        float(CalcNumAromaticRings(mol)),
        float(CalcNumRings(mol)),
        float(CalcFractionCSP3(mol)),
        float(mol.GetNumHeavyAtoms()),
        float(Chem.GetFormalCharge(mol)),
        float(QED.qed(mol)),
    )


@lru_cache(maxsize=8192)
def pains_alerts(smiles: str) -> tuple[str, ...]:
    """Names of the PAINS filters a molecule trips, sorted for determinism."""
    matches = _pains_catalog().GetMatches(mol_from_smiles(smiles))
    return tuple(sorted(match.GetDescription() for match in matches))


@lru_cache(maxsize=8192)
def druglikeness(smiles: str) -> dict[str, float | int]:
    """Raw drug-likeness properties used by check 5 and by ``score_pharmacology``."""
    mol = mol_from_smiles(smiles)
    return {
        "mw": float(Descriptors.MolWt(mol)),
        "qed": float(QED.qed(mol)),
        "logp": float(Crippen.MolLogP(mol)),
        "pains_alerts": len(pains_alerts(smiles)),
    }


def canonical_for_pharmacology(smiles: str) -> str:
    """Stereo-preserving canonical form used as the pharmacology cache key."""
    return canonical_smiles(smiles)
