"""The asset build and the task generator, end to end.

These run the real pipelines against the cached upstream sources, so they are slow and
marked as such.  They are the tests that make the build's own validation — every catalog
reaction fires and balances, every metabolite is a protonation variant of the model's own
species — part of CI rather than a one-off.
"""

from __future__ import annotations

import json

import pytest

from biosynthleadenv.assets.build import BuildError, build_release
from biosynthleadenv.assets.catalog_compile import (
    CatalogError,
    Cofactor,
    check_balance,
    compile_catalog,
    compile_reaction,
    matches_filter,
    substitute_fragments,
)
from biosynthleadenv.assets.release import ReleaseError, load_release, verify_release
from biosynthleadenv.assets.sources import _aggregate_chembl, sources_dir
from biosynthleadenv.manifest import default_manifest
from tests.conftest import requires_release, requires_tasks

pytestmark = [requires_release]


# -------------------------------------------------------------- catalog compiling
def test_fragments_are_substituted_and_unknown_ones_are_rejected():
    assert substitute_fragments("X{A}Y", {"A": "-"}) == "X-Y"
    with pytest.raises(CatalogError):
        substitute_fragments("X{MISSING}Y", {"A": "-"})


def test_a_reaction_whose_coverage_contradicts_its_uncertainty_is_rejected():
    raw = {
        "rxn_id": "BAD",
        "enzyme_name": "x",
        "ec_number": "1.1.1.1",
        "family": "f",
        "reaction_class": "c",
        "mode": "smirks",
        "smirks": "[OX2;H1:1]-[c:2]>>[O:1](C)-[c:2]",
        "cofactors_in": {},
        "cofactors_out": {},
        "delta_g_kj_mol": -1.0,
        # A 1e5 uncertainty is not an estimate, so `covered: true` is a contradiction.
        "dg_uncertainty_kj_mol": 100000.0,
        "dg_source": "equilibrator_api",
        "covered": True,
        "stereo_defined": False,
    }
    with pytest.raises(CatalogError) as error:
        compile_reaction(raw, {})
    assert "implies covered=False" in str(error.value)


def test_a_lookup_key_that_is_not_an_inchikey_block_is_rejected():
    raw = {
        "rxn_id": "BAD2",
        "enzyme_name": "x",
        "ec_number": "1.1.1.1",
        "family": "f",
        "reaction_class": "c",
        "mode": "lookup",
        "lookup": {"not-a-key": "CCO"},
        "cofactors_in": {},
        "cofactors_out": {},
        "delta_g_kj_mol": -1.0,
        "dg_uncertainty_kj_mol": 1.0,
        "dg_source": "literature_estimate",
        "covered": True,
        "stereo_defined": False,
    }
    with pytest.raises(CatalogError):
        compile_reaction(raw, {})


def test_an_empty_catalog_is_rejected():
    with pytest.raises(CatalogError):
        compile_catalog({"fragments": {}, "reactions": []})


def test_balance_accounting_uses_the_models_own_cofactor_formulas():
    cofactors = {"nh4_c": Cofactor("nh4_c", "H4N", 1), "h_c": Cofactor("h_c", "H", 1)}
    result = check_balance(
        "BSL_TAL",
        "N[C@@H](Cc1ccc(O)cc1)C(=O)O",
        "OC(=O)/C=C/c1ccc(O)cc1",
        {"h_c": 1},
        {"nh4_c": 1},
        cofactors,
    )
    assert result.balanced, result.element_delta
    assert result.charge_delta == 0


def test_an_unknown_cofactor_is_an_error_not_a_silent_zero():
    with pytest.raises(CatalogError):
        check_balance("X", "CCO", "CCO", {"not_a_metabolite_c": 1}, {}, {})


def test_substrate_filters_gate_application(release):
    tyrosine = release.metabolite("tyr__L_c")["smiles"]
    tal = release.reaction("BSL_TAL")
    assert matches_filter(tyrosine, tal.substrate_filter)
    # Phenylalanine has no para hydroxyl, so TAL must not claim it.
    assert not matches_filter("N[C@@H](Cc1ccccc1)C(=O)O", tal.substrate_filter)
    assert matches_filter("anything", None)


def test_every_shipped_reaction_validated_at_build_time(release):
    report = release.build_report["catalog"]
    assert report["reactions"] == len(release.reactions)
    assert set(report["families"]) == {"phenylpropanoid", "polyketide", "alkaloid"}
    for row in report["detail"]:
        assert row["applications"] > 0, f"{row['rxn_id']} never fired"
        assert row["unbalanced"] == 0, f"{row['rxn_id']} has unbalanced applications"


def test_every_mapped_metabolite_is_a_protonation_variant_of_the_model_species(release):
    """The build's own invariant, re-asserted: structure and model agree or it is out."""
    from biosynthleadenv.chem.balance import (
        balance_delta,
        count_elements_from_formula,
        count_elements_from_smiles,
        strip_charge_suffix,
    )

    for bigg_id, record in release.metabolites.items():
        model_elements = count_elements_from_formula(
            strip_charge_suffix(str(record["model_formula"]))
        )
        structure_elements = count_elements_from_smiles(record["smiles"])
        delta = balance_delta(structure_elements, model_elements)
        expected = {"H": record["protonation_delta_h"]} if record["protonation_delta_h"] else {}
        assert delta == expected, bigg_id
        if record["model_inchikey"]:
            assert record["inchikey_agreement"] in {"full", "connectivity"}, bigg_id


def test_release_checksums_verify(release):
    assert verify_release(release.directory, strict=False) == []


def test_a_missing_release_explains_how_to_build_one(monkeypatch, tmp_path):
    monkeypatch.setenv("BIOSYNTHLEAD_RELEASES", str(tmp_path))
    load_release.cache_clear()
    try:
        with pytest.raises(ReleaseError) as error:
            load_release("not_built")
        assert "assets build" in str(error.value)
    finally:
        monkeypatch.delenv("BIOSYNTHLEAD_RELEASES", raising=False)
        load_release.cache_clear()


def test_chembl_aggregation_takes_the_median_per_molecule():
    rows = [
        {
            "molecule_chembl_id": "M1",
            "canonical_smiles": "CCO",
            "pchembl_value": "6.0",
            "standard_type": "Ki",
        },
        {
            "molecule_chembl_id": "M1",
            "canonical_smiles": "CCO",
            "pchembl_value": "8.0",
            "standard_type": "IC50",
        },
        {
            "molecule_chembl_id": "M2",
            "canonical_smiles": "CCC",
            "pchembl_value": "7.5",
            "standard_type": "Ki",
        },
        {"molecule_chembl_id": "M3", "canonical_smiles": None, "pchembl_value": "9"},
        {"molecule_chembl_id": "M4", "canonical_smiles": "C", "pchembl_value": "not a number"},
    ]
    records = _aggregate_chembl(rows)
    assert [r["molecule_chembl_id"] for r in records] == ["M1", "M2"]
    assert records[0]["pki"] == 7.0
    assert records[0]["measurements"] == 2
    assert records[0]["standard_types"] == ["IC50", "Ki"]


# ------------------------------------------------------------------- a real build
@pytest.mark.slow
def test_a_release_builds_from_the_cached_sources(monkeypatch, tmp_path):
    if not (sources_dir() / "iML1515.xml").is_file():
        pytest.skip("upstream sources are not cached")
    monkeypatch.setenv("BIOSYNTHLEAD_RELEASES", str(tmp_path))
    load_release.cache_clear()
    try:
        result = build_release(
            "testbuild", default_manifest(), offline=True, max_chembl_records=200
        )
        assert (result.directory / "CHECKSUMS.json").is_file()
        assert verify_release(result.directory, strict=False) == []

        report = result.report
        assert report["catalog"]["thermodynamic_coverage"]["rate"] == 1.0
        assert report["model_baseline"]["wild_type_biomass"] == pytest.approx(0.876997, abs=1e-5)
        assert report["metabolites"]["inchikey_agreement"]["full"] > 100
        assert report["pharmacology"]["calibration"]["overall"]["n"] > 1000
        assert report["versions"]["halo_git_sha"]
        assert report["versions"]["lp_solver"]["name"] == "glpk"

        rebuilt = load_release("testbuild")
        assert len(rebuilt.reactions) == len(result.report["catalog"]["detail"])
        assert rebuilt.precursors()
    finally:
        monkeypatch.delenv("BIOSYNTHLEAD_RELEASES", raising=False)
        load_release.cache_clear()


@pytest.mark.slow
def test_a_broken_catalog_fails_the_build_rather_than_shipping(monkeypatch, tmp_path):
    """The build is the catalog's gate: an unbalanced reaction must stop it."""
    if not (sources_dir() / "iML1515.xml").is_file():
        pytest.skip("upstream sources are not cached")
    import biosynthleadenv.assets.build as build_module

    original = build_module.compile_catalog

    def broken(raw_catalog):
        reactions, fragments = original(raw_catalog)
        from biosynthleadenv.assets.catalog_compile import CompiledReaction

        template = next(r for r in reactions if r.rxn_id == "BSL_PH")
        fields = {**template.__dict__, "rxn_id": "BSL_BROKEN", "cofactors_in": {}}
        reactions.append(CompiledReaction(**fields))
        return reactions, fragments

    monkeypatch.setattr(build_module, "compile_catalog", broken)
    monkeypatch.setenv("BIOSYNTHLEAD_RELEASES", str(tmp_path))
    load_release.cache_clear()
    try:
        with pytest.raises(BuildError) as error:
            build_release("brokenbuild", default_manifest(), offline=True, max_chembl_records=60)
        assert "unbalanced" in str(error.value)
        assert not (tmp_path / "brokenbuild" / "CHECKSUMS.json").is_file()
    finally:
        monkeypatch.delenv("BIOSYNTHLEAD_RELEASES", raising=False)
        load_release.cache_clear()


# --------------------------------------------------------------- the generator
@pytest.mark.slow
@requires_tasks
def test_generation_produces_tasks_with_verified_reference_solutions(environment, tmp_path):
    from biosynthleadenv.generate.driver import run_generation
    from biosynthleadenv.manifest import load_manifest
    from biosynthleadenv.manifest.loader import DEFAULT_MANIFEST_PATH

    authored = load_manifest(DEFAULT_MANIFEST_PATH)
    report = run_generation(
        environment.release,
        authored,
        out_dir=tmp_path / "tasks",
        node_cap=4000,
        max_fba_per_panel=12,
        max_tasks_per_panel=4,
        recovery_fba=8,
        write_overlays=False,
    )

    assert report["enumeration"]["pathways"] > 100
    assert report["enumeration"]["distinct_products"] > 50
    assert report["druglikeness_filter"]["products_passing"] > 0
    # The OOD measurement is published whichever way it comes out.
    assert report["ood"]["pooled"]["ood_fraction"] is not None
    assert report["ood"]["rung_decision"]["rung"] in {"A", "B", "B-prime", "C"}
    assert report["fba_verifications"]["pathways_checked"] > 0
    assert "achieved_vs_target" in report
    # Achieved sizes are reported against the targets, never padded up to them.
    for split in ("train", "val", "test"):
        row = report["achieved_vs_target"][split]
        assert row["achieved"] <= row["target"]
        assert row["underpowered"] == (row["achieved"] < row["floor"])

    written = json.loads((tmp_path / "tasks" / "GENERATION_REPORT.json").read_text())
    assert written["written"] == report["written"]


@pytest.mark.slow
@requires_tasks
def test_the_reward_scales_are_fitted_on_the_train_slice(environment):
    from biosynthleadenv.generate.reward_fit import fit_reward_scales, slice_digest

    fit = fit_reward_scales(environment.tasks("train"), environment.manifest)
    assert fit.diagnostics["fitted"] is True
    assert fit.values["fit_source"] == "train_reference_solutions"
    assert fit.values["fit_slice_sha256"]
    spread = fit.diagnostics["s_distribution"]
    # The point of fitting: `s` must not be saturated, or the reward is binary.
    assert spread["std"] > 0.5
    assert spread["p25"] < spread["median"] < spread["p75"]
    assert slice_digest([]) == slice_digest([])


@requires_tasks
def test_fitting_declines_to_invent_scales_from_too_little_data(environment):
    from biosynthleadenv.generate.reward_fit import fit_reward_scales

    fit = fit_reward_scales([], environment.manifest)
    assert fit.diagnostics["fitted"] is False
    assert "authored manifest scales are retained" in fit.diagnostics["reason"]
    assert fit.values["sel_hi"] == environment.manifest["reward"]["sel_hi"]
