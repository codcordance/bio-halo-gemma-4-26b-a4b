"""Element and charge accounting.

Check 2 compares exact counts for **every** element present, not a C/H/N/O/P/S subset,
plus formal charge.  Organic species are counted from SMILES; BiGG cofactors are counted
from the frozen model's formula and charge strings, so both sides of a reaction are
counted by the same code path.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping

from rdkit import Chem

from biosynthleadenv.chem.smiles import ChemError, mol_from_smiles

ElementCount = Counter

_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")
_FORMULA_VALID = re.compile(r"^(?:[A-Z][a-z]?\d*)+$")


def count_elements_from_formula(formula: str) -> ElementCount:
    """Parse a flat chemical formula such as ``C21H32N7O16P3S`` into element counts.

    Charge suffixes (``-4``, ``+``) are not part of the element count and are rejected
    here: charge is carried separately so it cannot be silently conflated with atoms.
    """
    if not isinstance(formula, str) or not formula:
        raise ChemError("empty formula")
    cleaned = formula.strip()
    if not _FORMULA_VALID.match(cleaned):
        raise ChemError(f"unsupported formula syntax: {formula!r}")
    counts: ElementCount = Counter()
    for symbol, digits in _FORMULA_TOKEN.findall(cleaned):
        counts[symbol] += int(digits) if digits else 1
    return counts


def count_elements_from_smiles(smiles: str) -> ElementCount:
    """Element counts for a SMILES string, with implicit and explicit hydrogens."""
    mol = mol_from_smiles(smiles)
    counts: ElementCount = Counter()
    for atom in mol.GetAtoms():
        counts[atom.GetSymbol()] += 1
        counts["H"] += atom.GetTotalNumHs()
    return +counts  # drop any zero entries


def count_elements(mol: Chem.Mol) -> ElementCount:
    """Element counts for an already-parsed mol."""
    counts: ElementCount = Counter()
    for atom in mol.GetAtoms():
        counts[atom.GetSymbol()] += 1
        counts["H"] += atom.GetTotalNumHs()
    return +counts


def scale(counts: Mapping[str, int], factor: int) -> ElementCount:
    """Multiply an element count by an integer stoichiometric coefficient."""
    return Counter({element: n * factor for element, n in counts.items()})


def balance_delta(
    left: Mapping[str, int],
    right: Mapping[str, int],
) -> dict[str, int]:
    """Per-element ``left - right`` difference, with balanced elements omitted."""
    delta: dict[str, int] = {}
    for element in set(left) | set(right):
        difference = int(left.get(element, 0)) - int(right.get(element, 0))
        if difference:
            delta[element] = difference
    return delta


def is_balanced(left: Mapping[str, int], right: Mapping[str, int]) -> bool:
    """True when every element count matches exactly."""
    return not balance_delta(left, right)


def parse_charge_suffix(formula_with_charge: str) -> int:
    """Read the trailing charge from a formula such as ``C21H32N7O16P3S-4``."""
    match = re.search(r"([+-])(\d*)$", formula_with_charge.strip())
    if not match:
        return 0
    sign = 1 if match.group(1) == "+" else -1
    magnitude = int(match.group(2)) if match.group(2) else 1
    return sign * magnitude


def strip_charge_suffix(formula_with_charge: str) -> str:
    """Remove a trailing charge from a formula string."""
    return re.sub(r"[+-]\d*$", "", formula_with_charge.strip())
