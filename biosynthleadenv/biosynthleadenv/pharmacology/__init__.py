"""Rung-B substitute pharmacology.

TrustAffinity weights and the eMOSAIC index are not publicly obtainable, so affinity and
uncertainty come from ``surrogate_v1``: similarity-based affinity regression over real
ChEMBL Ki records, with a distance-based predicted-error model calibrated leave-one-out
on those same records.  The substitute is named, bounded, deterministic and documented;
every artifact it touches carries ``rung: B`` so nothing is read as comparable to
eMOSAIC or TrustAffinity output.

This package imports only RDKit, NumPy and the manifest, so the verifier stays
importable without the server, the tools or Halo.
"""

from biosynthleadenv.pharmacology.descriptors import (
    DESCRIPTOR_NAMES,
    descriptor_vector,
    druglikeness,
    morgan_fingerprint,
    pains_alerts,
    tanimoto,
)
from biosynthleadenv.pharmacology.surrogate import (
    PharmacologyError,
    Prediction,
    SurrogateOracle,
    TargetPanel,
)

__all__ = [
    "DESCRIPTOR_NAMES",
    "PharmacologyError",
    "Prediction",
    "SurrogateOracle",
    "TargetPanel",
    "descriptor_vector",
    "druglikeness",
    "morgan_fingerprint",
    "pains_alerts",
    "tanimoto",
]
