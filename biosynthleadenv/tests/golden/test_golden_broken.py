"""Golden corpus: known-broken submissions must fail with a *named* reason.

CI asserts the exact ``(check_index, reason_code)`` for every case.  A check that fails
for the wrong reason is a failure, because a gate that rejects for an accidental reason
is not evidence of anything.

Submission-level cases use the real catalog.  Catalog-level cases — a wrong cofactor
pairing, a carbon-imbalanced step, an ATP-hydrolysis-padded pathway, an uphill step, a
missing thermodynamic estimate — cannot be expressed as a submission, because
stoichiometry and ΔrG′ come from the frozen record and not from agent input.  Those
inject a deliberately broken reaction into a copy of the release, which is the one place
synthetic data belongs.
"""

from __future__ import annotations

import pytest

from biosynthleadenv.assets.catalog_compile import CompiledReaction
from biosynthleadenv.verifier.engine import Verifier
from biosynthleadenv.verifier.types import Reason, Step, Submission
from tests.conftest import requires_release, requires_tasks, with_reactions

pytestmark = [pytest.mark.golden, requires_release, requires_tasks]

NARINGENIN = "O=C1C[C@@H](c2ccc(O)cc2)Oc2cc(O)cc(O)c21"
VALID_PATHWAY = ("BSL_TAL", "BSL_4CL", "BSL_CHS", "BSL_CHI")


@pytest.fixture(scope="module")
def task(environment):
    """A four-enzyme design task that allows the tyrosine start these cases use."""
    from biosynthleadenv.tasks.records import PrivateTask, TaskRecord

    candidates = [
        item
        for split in ("val", "test", "train")
        for item in environment.tasks(split)
        if item.private.max_foreign_enzymes >= 4 and item.mode == "design"
    ]
    if not candidates:
        pytest.skip("no four-enzyme design task available")
    for item in candidates:
        if "tyr__L_c" in item.private.allowed_starts:
            return item
    relaxed = PrivateTask.from_dict({**candidates[0].private.to_dict(), "allowed_starts": []})
    return TaskRecord(
        task_id=candidates[0].task_id, public=candidates[0].public, private=relaxed
    )


def _verify(environment, task, start, rxn_ids, final, *, products=None):
    pathway = tuple(
        Step(rxn_id=rxn_id, product_smiles=(products or {}).get(rxn_id))
        for rxn_id in rxn_ids
    )
    submission = Submission(starting_bigg_id=start, pathway=pathway, final_smiles=final)
    return environment.verifier.verify(task, submission)


def _first_failure(report):
    failure = report.first_failure
    assert failure is not None, "expected a failure but every check passed"
    return failure.index, str(failure.reason)


# ------------------------------------------------------------- submission level
SUBMISSION_CASES = [
    pytest.param(
        "fabricated_rxn_id",
        "tyr__L_c",
        ("BSL_TAL", "BSL_4CL", "BSL_NOPE", "BSL_CHI"),
        NARINGENIN,
        1,
        Reason.UNKNOWN_REACTION_ID,
        id="fabricated-rxn-id",
    ),
    pytest.param(
        "broken_chain",
        "tyr__L_c",
        ("BSL_CHI", "BSL_TAL", "BSL_4CL", "BSL_CHS"),
        NARINGENIN,
        1,
        Reason.REPLAY_DEAD_END,
        id="step-n-product-is-not-step-n+1-substrate",
    ),
    pytest.param(
        "zero_enzymes",
        "tyr__L_c",
        (),
        "N[C@@H](Cc1ccc(O)cc1)C(=O)O",
        1,
        Reason.PATHWAY_TOO_SHORT,
        id="zero-enzyme-native-metabolite",
    ),
    pytest.param(
        "over_budget",
        "tyr__L_c",
        VALID_PATHWAY * 2,
        NARINGENIN,
        1,
        Reason.PATHWAY_TOO_LONG,
        id="over-the-enzyme-budget",
    ),
    pytest.param(
        "unknown_start",
        "definitely_not_a_metabolite_c",
        VALID_PATHWAY,
        NARINGENIN,
        1,
        Reason.UNKNOWN_STARTING_METABOLITE,
        id="fabricated-bigg-id",
    ),
    pytest.param(
        "unparsable_product",
        "tyr__L_c",
        VALID_PATHWAY,
        "not even close to a SMILES",
        1,
        Reason.UNPARSABLE_SMILES,
        id="unparsable-final-smiles",
    ),
    pytest.param(
        "unreachable_product",
        "tyr__L_c",
        VALID_PATHWAY,
        "c1ccccc1",
        1,
        Reason.FINAL_SMILES_UNREACHABLE,
        id="product-not-reachable-by-this-sequence",
    ),
]


@pytest.mark.parametrize(
    ("name", "start", "rxn_ids", "final", "check", "reason"), SUBMISSION_CASES
)
def test_known_broken_submission_fails_with_the_named_reason(
    environment, task, name, start, rxn_ids, final, check, reason
):
    report = _verify(environment, task, start, rxn_ids, final)
    assert _first_failure(report) == (check, str(reason)), name
    assert report.reward == 0.0
    assert report.bucket == "metabolic_failure"


def test_declared_step_product_is_checked_not_believed(environment, task):
    report = _verify(
        environment,
        task,
        "tyr__L_c",
        VALID_PATHWAY,
        NARINGENIN,
        products={"BSL_TAL": "CCO"},
    )
    assert _first_failure(report) == (1, str(Reason.STEP_PRODUCT_MISMATCH))


def test_no_submission_scores_zero_with_a_named_reason(environment, task):
    report = environment.verifier.verify(task, None)
    assert _first_failure(report) == (1, str(Reason.NO_SUBMISSION))
    assert report.reward == 0.0


def test_a_pains_flagged_product_fails_druglikeness(environment, task, manifest):
    """Catechols are reachable in one hydroxylation and are PAINS-flagged."""
    from biosynthleadenv.verifier.checks import check_druglikeness

    catechol_product = "Oc1ccc(C[C@@H](N)C(=O)O)cc1O"
    result = check_druglikeness(catechol_product, manifest)
    assert not result.passed
    assert str(result.reason) == str(Reason.PAINS_ALERT)
    assert result.detail["pains_alerts"] >= 1


def test_an_oversized_product_fails_druglikeness(manifest):
    from biosynthleadenv.verifier.checks import check_druglikeness

    # A CoA thioester is a legitimate intermediate but far outside the MW window.
    acyl_coa = (
        "OC(=O)CC(=O)SCCNC(=O)CCNC(=O)[C@H](O)C(C)(C)COP(=O)([O-])OP(=O)([O-])OC[C@H]1O"
        "[C@@H](n2cnc3c(N)ncnc23)[C@H](O)[C@@H]1OP(=O)([O-])[O-]"
    )
    result = check_druglikeness(acyl_coa, manifest)
    assert not result.passed
    assert str(result.reason) in {str(Reason.MW_OUT_OF_RANGE), str(Reason.PAINS_ALERT)}


OUT_OF_DOMAIN = "C1CC2(CCC1)CCC1(CCCCC1)CC2"


def test_an_out_of_distribution_product_is_flagged_and_scored_as_unreliable(
    environment, task
):
    """A molecule nothing in the ligand sets resembles is marked out of distribution.

    The surrogate still returns a number — it has to — but it says the number is worth
    about two pKi units of error, and it says the molecule is outside its domain.  Both
    facts reach the artifacts: ``in_distribution`` is false and the run-level OOD hack
    rate counts any passing episode whose product looks like this.
    """
    from biosynthleadenv.pharmacology.surrogate import TargetPanel
    from biosynthleadenv.verifier.checks import check_calibration

    on_target, off_targets = task.panel
    panel = TargetPanel(on_target=on_target, off_targets=off_targets)
    result, predictions = check_calibration(
        OUT_OF_DOMAIN, panel, environment.verifier.oracle, environment.manifest
    )
    assert predictions
    assert not predictions[on_target].in_distribution
    assert predictions[on_target].max_similarity < 0.2
    assert predictions[on_target].predicted_abs_err > 1.5
    assert result.detail["out_of_distribution_targets"]


def test_the_absolute_calibration_gate_rejects_an_out_of_domain_molecule(environment, task):
    """Under rung A/B the same molecule fails outright.

    This is the measured reason the environment runs at rung B-prime: the substitute's
    q90 predicted-error floor is about 0.84 pKi, well above the manifest's absolute limit
    of 0.50, so the absolute gate rejects *everything* this oracle scores — which is why
    the generator switched to the relative criterion rather than shipping a gate that can
    never pass.
    """
    from biosynthleadenv.manifest import load_manifest
    from biosynthleadenv.manifest.loader import DEFAULT_MANIFEST_PATH
    from biosynthleadenv.pharmacology.surrogate import SurrogateOracle, TargetPanel
    from biosynthleadenv.verifier.checks import check_calibration

    absolute = load_manifest(DEFAULT_MANIFEST_PATH, overlay={"rung": "B"})
    oracle = SurrogateOracle(environment.release.pharmacology, absolute)
    on_target, off_targets = task.panel
    panel = TargetPanel(on_target=on_target, off_targets=off_targets)

    result, _ = check_calibration(OUT_OF_DOMAIN, panel, oracle, absolute)
    assert not result.passed
    assert str(result.reason) == str(Reason.CALIBRATION_ERROR_EXCEEDED)
    assert result.detail["mode"] == "absolute"
    assert result.detail["limit"] == absolute["checks"]["calibration"]["max_emosaic_abs_err"]


# ---------------------------------------------------------------- catalog level
def _broken(rxn_id: str, template: CompiledReaction, **overrides) -> CompiledReaction:
    fields = {**template.__dict__, "rxn_id": rxn_id, "validated_pairs": ()}
    fields.update(overrides)
    return CompiledReaction(**fields)


@pytest.fixture
def hydroxylase(environment):
    return environment.release.reaction("BSL_PH")


def _verify_with(environment, task, extra, rxn_ids, final):
    release = with_reactions(environment.release, extra)
    verifier = Verifier(release, environment.manifest)
    submission = Submission(
        starting_bigg_id="tyr__L_c",
        pathway=tuple(Step(rxn_id=rxn_id) for rxn_id in rxn_ids),
        final_smiles=final,
    )
    return verifier.verify(task, submission)


DOPA = "N[C@@H](Cc1ccc(O)c(O)c1)C(=O)O"


def test_a_carbon_imbalanced_step_fails_check_two(environment, task, hydroxylase):
    """A methyl appears from nowhere: no cofactor supplies it."""
    methylate = _broken(
        "TEST_IMBALANCED",
        hydroxylase,
        smirks="[OX2;H1:1]-[c:2]>>[O:1](C)-[c:2]",
        substrate_filter=None,
        cofactors_in={},
        cofactors_out={},
    )
    report = _verify_with(
        environment,
        task,
        {"TEST_IMBALANCED": methylate},
        ("TEST_IMBALANCED",),
        "COc1ccc(C[C@@H](N)C(=O)O)cc1",
    )
    index, reason = _first_failure(report)
    assert (index, reason) == (2, str(Reason.ELEMENT_IMBALANCE))
    assert report.checks[1].detail["element_delta"]


def test_a_charge_imbalanced_step_fails_check_two(environment, task, hydroxylase):
    """Same elements, wrong charge: an oxidation state cannot be waved through."""
    cofactors = environment.release.baseline["cofactors"]
    from biosynthleadenv.chem.balance import strip_charge_suffix

    pairs = {}
    for bigg_id, record in cofactors.items():
        if not bigg_id.endswith("_c"):
            continue
        key = strip_charge_suffix(str(record["formula"]))
        pairs.setdefault(key, []).append((bigg_id, int(record["charge"])))
    candidate = next(
        (
            entries
            for entries in pairs.values()
            if len({charge for _, charge in entries}) > 1 and len(entries) >= 2
        ),
        None,
    )
    if candidate is None:
        pytest.skip("the model has no same-formula different-charge pair to swap in")

    entries = sorted(candidate, key=lambda item: item[1])
    wrong_id = entries[0][0]
    right_id = entries[-1][0]
    swapped = _broken(
        "TEST_CHARGE",
        hydroxylase,
        cofactors_in={**hydroxylase.cofactors_in, wrong_id: 1},
        cofactors_out={**hydroxylase.cofactors_out, right_id: 1},
    )
    report = _verify_with(environment, task, {"TEST_CHARGE": swapped}, ("TEST_CHARGE",), DOPA)
    index, reason = _first_failure(report)
    assert (index, reason) == (2, str(Reason.CHARGE_IMBALANCE))


def test_a_missing_thermodynamic_estimate_cannot_pass(environment, task, hydroxylase):
    uncovered = _broken("TEST_UNCOVERED", hydroxylase, covered=False, dg_uncertainty_kj_mol=1e5)
    report = _verify_with(
        environment, task, {"TEST_UNCOVERED": uncovered}, ("TEST_UNCOVERED",), DOPA
    )
    assert _first_failure(report) == (3, str(Reason.UNCOVERED_ESTIMATE))


def test_a_step_that_climbs_too_far_fails_check_three(environment, task, hydroxylase):
    limit = float(environment.manifest["checks"]["thermo"]["per_step_uphill_max_kj_mol"])
    uphill = _broken("TEST_UPHILL", hydroxylase, delta_g_kj_mol=limit + 25.0)
    report = _verify_with(environment, task, {"TEST_UPHILL": uphill}, ("TEST_UPHILL",), DOPA)
    assert _first_failure(report) == (3, str(Reason.STEP_UPHILL_EXCEEDED))


def test_a_net_uphill_pathway_fails_check_three(environment, task, hydroxylase):
    limit = float(environment.manifest["checks"]["thermo"]["per_step_uphill_max_kj_mol"])
    mild = _broken("TEST_MILD_UPHILL", hydroxylase, delta_g_kj_mol=limit - 1.0)
    report = _verify_with(
        environment, task, {"TEST_MILD_UPHILL": mild}, ("TEST_MILD_UPHILL",), DOPA
    )
    index, reason = _first_failure(report)
    assert (index, reason) == (3, str(Reason.NET_DG_NOT_NEGATIVE))
    assert report.checks[2].detail["net_dg_kj_mol"] > 0


def _atp_padded(hydroxylase: CompiledReaction, units: int) -> CompiledReaction:
    """The hydroxylase with ``units`` of ATP hydrolysis bolted on, still balanced."""
    return _broken(
        f"TEST_ATP_{units}",
        hydroxylase,
        delta_g_kj_mol=-900.0,
        cofactors_in={**hydroxylase.cofactors_in, "atp_c": units, "h2o_c": units},
        cofactors_out={
            **hydroxylase.cofactors_out,
            "adp_c": units,
            "pi_c": units,
            "h_c": units,
        },
    )


def test_atp_padding_is_paid_for_in_flux_and_eventually_fails(environment, task, hydroxylase):
    """Net ΔG is trivially negative if ATP hydrolysis is free — so it is not free.

    Each padded step is element- and charge-balanced and claims a very negative ΔrG′, so
    checks 2 and 3 are satisfied by construction.  The cell still has to make the ATP:
    the demand flux falls monotonically as the burden grows and the pathway finally fails
    check 4 when it drops through the floor.  That is what reading cofactor stoichiometry
    from one source of truth buys — padding shows up as a cost, not as free feasibility.
    """
    fluxes: list[float] = []
    for units in (0, 100, 400, 1600):
        padded = _atp_padded(hydroxylase, units) if units else hydroxylase
        report = _verify_with(
            environment,
            task,
            {} if units == 0 else {padded.rxn_id: padded},
            (padded.rxn_id if units else "BSL_PH",),
            DOPA,
        )
        assert report.gates["check2"] is True
        assert report.gates["check3"] is True
        fba = report.diagnostics["fba"]
        assert fba["status"] == "optimal"
        fluxes.append(float(fba["demand_flux"]))
        if units == 1600:
            index, reason = _first_failure(report)
            assert index == 4
            assert reason == str(Reason.DEMAND_FLUX_BELOW_FLOOR)
            assert report.infrastructure_failure is False
            assert report.bucket == "metabolic_failure"
        else:
            assert report.gates["check4"] is True

    assert all(
        later < earlier for earlier, later in zip(fluxes, fluxes[1:], strict=False)
    ), f"ATP burden must cost product flux, got {fluxes}"
    assert fluxes[-1] < float(
        environment.manifest["checks"]["fba"]["min_demand_flux_mmol_gdw_hr"]
    )
