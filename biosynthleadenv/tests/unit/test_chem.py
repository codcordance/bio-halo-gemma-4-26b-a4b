"""Chemistry primitives: identity, element accounting and transforms."""

from __future__ import annotations

import pytest

from biosynthleadenv.chem import (
    ChemError,
    TransformError,
    apply_lookup,
    apply_smirks,
    balance_delta,
    canonical_smiles,
    count_elements_from_formula,
    count_elements_from_smiles,
    formal_charge,
    inchikey,
    inchikey_block,
    is_balanced,
    molecular_formula,
    sanitize_ok,
)
from biosynthleadenv.chem.balance import parse_charge_suffix, scale, strip_charge_suffix

TYROSINE = "N[C@@H](Cc1ccc(O)cc1)C(=O)O"
NARINGENIN = "O=C1C[C@@H](c2ccc(O)cc2)Oc2cc(O)cc(O)c21"
COA = (
    "SCCNC(=O)CCNC(=O)[C@H](O)C(C)(C)COP(=O)([O-])OP(=O)([O-])OC[C@H]1O"
    "[C@@H](n2cnc3c(N)ncnc23)[C@H](O)[C@@H]1OP(=O)([O-])[O-]"
)


def test_canonicalisation_is_idempotent():
    once = canonical_smiles(TYROSINE)
    assert canonical_smiles(once) == once


def test_inchikey_matches_the_published_identity_of_tyrosine():
    # The value iML1515 itself annotates for tyr__L_c.
    assert inchikey(TYROSINE) == "OUYCCCASQSFEME-QMMMGPOBSA-N"
    assert inchikey_block(TYROSINE) == "OUYCCCASQSFEME"


def test_coa_fragment_reproduces_the_models_formula_and_charge():
    # The catalog's CoA fragment must be the same species iML1515 calls coa_c.
    assert molecular_formula(COA) == "C21H32N7O16P3S-4"
    assert formal_charge(COA) == -4
    assert inchikey(COA) == "RGJOEKWQDUBAIZ-IBOSZNHHSA-J"


def test_stereo_is_droppable_without_changing_connectivity():
    flat = canonical_smiles(NARINGENIN, keep_stereo=False)
    assert "@" not in flat
    assert inchikey_block(flat) == inchikey_block(NARINGENIN)
    assert inchikey(flat) != inchikey(NARINGENIN)


def test_unparsable_smiles_raises_and_sanitize_ok_reports_it():
    assert not sanitize_ok("not a molecule")
    assert not sanitize_ok("")
    with pytest.raises(ChemError):
        canonical_smiles("c1ccccc")


def test_element_counts_include_hydrogen_and_every_element():
    counts = count_elements_from_smiles(TYROSINE)
    assert counts == {"C": 9, "H": 11, "N": 1, "O": 3}


def test_formula_parsing_and_charge_suffixes():
    assert count_elements_from_formula("C21H32N7O16P3S") == {
        "C": 21,
        "H": 32,
        "N": 7,
        "O": 16,
        "P": 3,
        "S": 1,
    }
    assert parse_charge_suffix("C21H32N7O16P3S-4") == -4
    assert parse_charge_suffix("NH4+") == 1
    assert parse_charge_suffix("H2O") == 0
    assert strip_charge_suffix("C21H32N7O16P3S-4") == "C21H32N7O16P3S"
    with pytest.raises(ChemError):
        count_elements_from_formula("C21H32N7O16P3S-4")


def test_balance_delta_reports_only_mismatched_elements():
    left = count_elements_from_smiles(TYROSINE)
    right = count_elements_from_smiles("OC(=O)/C=C/c1ccc(O)cc1")
    delta = balance_delta(left, right)
    assert delta == {"H": 3, "N": 1}
    assert not is_balanced(left, right)
    assert is_balanced(left, left)


def test_scale_multiplies_stoichiometry():
    assert scale({"C": 2, "H": 1}, 3) == {"C": 6, "H": 3}


def test_decarboxylation_smirks_produces_tyramine():
    products = apply_smirks(
        "[NX3;H2:1]-[CX4;H1:2](-[CX3](=[OX1])-[OX2;H1])-[CX4;H2:3]-[c:4]"
        ">>[N:1]-[CH2:2]-[CH2:3]-[c:4]",
        TYROSINE,
    )
    assert products == ("NCCc1ccc(O)cc1",)


def test_smirks_products_are_sorted_and_deduplicated():
    products = apply_smirks("[O;H1:1]-[c:2][cH:3]>>[O:1]-[c:2][c:3]-O", TYROSINE)
    assert list(products) == sorted(products)
    assert len(set(products)) == len(products)


def test_invalid_smirks_is_rejected():
    with pytest.raises(TransformError):
        apply_smirks("this is not a reaction", TYROSINE)


def test_multi_reactant_smirks_is_rejected():
    with pytest.raises(TransformError):
        apply_smirks("[C:1].[C:2]>>[C:1][C:2]", TYROSINE)


def test_lookup_applies_only_to_the_substrates_it_names():
    table = {inchikey_block(TYROSINE): NARINGENIN}
    assert apply_lookup(table, TYROSINE) == (canonical_smiles(NARINGENIN),)
    assert apply_lookup(table, "CCO") == ()
