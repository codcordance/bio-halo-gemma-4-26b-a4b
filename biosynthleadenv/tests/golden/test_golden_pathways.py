"""Golden corpus: known-correct chemistry must pass.

Two documented heterologous *E. coli* pathways, both inside the four-enzyme budget, so
the full stack is exercised against real chemistry rather than against fixtures:

* naringenin from ``tyr__L_c``: TAL → 4CL → CHS → CHI (four steps);
* resveratrol from ``tyr__L_c``: TAL → 4CL → STS (three steps).

Checks 5 and 6 depend on the task's protein panel, so the metabolic gate (checks 1-4) is
what these assert, plus drug-likeness on the product itself.
"""

from __future__ import annotations

import pytest

from biosynthleadenv.verifier.types import Step, Submission
from tests.conftest import requires_release, requires_tasks

NARINGENIN = "O=C1C[C@@H](c2ccc(O)cc2)Oc2cc(O)cc(O)c21"
RESVERATROL = "Oc1ccc(cc1)/C=C/c1cc(O)cc(O)c1"

GOLDEN_PATHWAYS = [
    pytest.param(
        "naringenin",
        "tyr__L_c",
        ("BSL_TAL", "BSL_4CL", "BSL_CHS", "BSL_CHI"),
        NARINGENIN,
        id="naringenin-four-steps",
    ),
    pytest.param(
        "resveratrol",
        "tyr__L_c",
        ("BSL_TAL", "BSL_4CL", "BSL_STS"),
        RESVERATROL,
        id="resveratrol-three-steps",
    ),
]

pytestmark = [pytest.mark.golden, requires_release, requires_tasks]


@pytest.fixture(scope="module")
def golden_task(environment):
    """A design task that allows starting from tyrosine, used as the scoring context.

    Shipped tasks name their starting metabolite and the verifier enforces it, so a
    golden pathway from ``tyr__L_c`` needs a task that permits that start.  When no
    shipped task does, the constraint is lifted for the fixture only — the chemistry
    under test is the pathway, not the task's starting constraint, which has its own
    tests.
    """
    from biosynthleadenv.tasks.records import PrivateTask, TaskRecord

    candidates = [
        task
        for split in ("val", "test", "train")
        for task in environment.tasks(split)
        if task.private.max_foreign_enzymes >= 4 and task.mode == "design"
    ]
    if not candidates:
        pytest.skip("no four-enzyme design task available")
    for task in candidates:
        if "tyr__L_c" in task.private.allowed_starts:
            return task
    relaxed = PrivateTask.from_dict({**candidates[0].private.to_dict(), "allowed_starts": []})
    return TaskRecord(
        task_id=candidates[0].task_id, public=candidates[0].public, private=relaxed
    )


@pytest.mark.parametrize(("name", "start", "rxn_ids", "product"), GOLDEN_PATHWAYS)
def test_known_correct_pathway_clears_the_metabolic_gate(
    environment, golden_task, name, start, rxn_ids, product
):
    submission = Submission(
        starting_bigg_id=start,
        pathway=tuple(Step(rxn_id=rxn_id) for rxn_id in rxn_ids),
        final_smiles=product,
    )
    report = environment.verifier.verify(golden_task, submission)
    failures = {
        result.index: str(result.reason) for result in report.checks if not result.passed
    }
    assert all(
        report.gates[f"check{index}"] for index in (1, 2, 3, 4)
    ), f"{name}: metabolic gate failed with {failures}"
    assert report.metabolic_pass


@pytest.mark.parametrize(("name", "start", "rxn_ids", "product"), GOLDEN_PATHWAYS)
def test_known_correct_pathway_is_drug_like(manifest, name, start, rxn_ids, product):
    from biosynthleadenv.verifier.checks import check_druglikeness

    result = check_druglikeness(product, manifest)
    assert result.passed, f"{name}: {result.reason} {result.detail}"


@pytest.mark.parametrize(("name", "start", "rxn_ids", "product"), GOLDEN_PATHWAYS)
def test_replay_reconstructs_the_product_independently(
    environment, name, start, rxn_ids, product
):
    """The verifier derives the chemistry itself; the submission's claim is checked."""
    from biosynthleadenv.chem.smiles import inchikey_block
    from biosynthleadenv.verifier.replay import replay_pathway

    record = environment.release.metabolite(start)
    reactions = [environment.release.reaction(rxn_id) for rxn_id in rxn_ids]
    result = replay_pathway(record["smiles"], reactions, [None] * len(rxn_ids), product)
    assert result.ok, result.detail
    assert len(result.steps) == len(rxn_ids)
    assert inchikey_block(result.final_product) == inchikey_block(product)
    # Each step's substrate is the previous step's product: a real chain, not a claim.
    for previous, current in zip(result.steps, result.steps[1:], strict=False):
        assert current.substrate_smiles == previous.product_smiles


def test_the_fba_adds_exactly_one_demand_reaction_and_no_exchange(environment, golden_task):
    submission = Submission(
        starting_bigg_id="tyr__L_c",
        pathway=tuple(
            Step(rxn_id=rxn_id) for rxn_id in ("BSL_TAL", "BSL_4CL", "BSL_CHS", "BSL_CHI")
        ),
        final_smiles=NARINGENIN,
    )
    report = environment.verifier.verify(golden_task, submission)
    fba = report.diagnostics["fba"]
    assert fba["status"] == "optimal"
    assert fba["unexpected_differences"] == []
    demand = [r for r in fba["added_reactions"] if r.startswith("DM_")]
    assert len(demand) == 1, "exactly one demand reaction, never an exchange"
    assert fba["model_diff"]["changed_exchanges"] == []
    assert fba["demand_flux"] >= environment.manifest["checks"]["fba"][
        "min_demand_flux_mmol_gdw_hr"
    ]
    assert fba["biomass_fraction"] >= environment.manifest["checks"]["fba"][
        "min_biomass_fraction"
    ]
    # The quantity is named demand_flux everywhere, never export_flux.
    assert "export_flux" not in str(fba)
