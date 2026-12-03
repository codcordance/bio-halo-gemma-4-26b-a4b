"""Three-way equivalence, determinism, and the reward-hacking probes.

The verifier, the server and the Halo adapter are compared over the whole fixture
corpus.  They must agree on every gate boolean, on the reward bucket, and on the reward
itself to within 1e-6.
"""

from __future__ import annotations

import json
import random

import pytest
from fastapi.testclient import TestClient

from biosynthleadenv.halo_adapter.core import AdapterCore
from biosynthleadenv.reward.buckets import FAILURE_CEILING, HACK_MARGIN, PASS_FLOOR
from biosynthleadenv.server.app import create_app
from biosynthleadenv.verifier.engine import Verifier
from biosynthleadenv.verifier.types import Reason, Step, Submission
from tests.conftest import TASKS_DIR, requires_release, requires_tasks

pytestmark = [requires_release, requires_tasks]
EPSILON = 1e-6


@pytest.fixture(scope="module")
def client():
    app = create_app(release="v1", tasks_dir=str(TASKS_DIR))
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def adapter(environment):
    return AdapterCore(environment=environment)


def _submission(case):
    return Submission.from_dict(case.submission) if case.submission else None


# ------------------------------------------------------------------ equivalence
def test_three_way_equivalence_over_the_fixture_corpus(environment, corpus, client, adapter):
    assert len(corpus.cases) >= 50, "the corpus must be large enough to be evidence"
    mismatches = []
    for case in corpus.cases:
        task = environment.task(case.task_id)
        submission = _submission(case)

        direct = environment.verifier.verify(task, submission)

        response = client.post(
            "/v1/verify",
            json={
                "task_id": case.task_id,
                "submission": submission.to_dict() if submission else None,
            },
        )
        assert response.status_code == 200, response.text
        served = response.json()

        started = adapter.reset(case.task_id)
        if submission is not None:
            adapter.step(
                started["episode_id"],
                [
                    {
                        "id": "e",
                        "function": {
                            "name": "emit_biosynthetic_lead",
                            "arguments": json.dumps(submission.to_dict(), sort_keys=True),
                        },
                    }
                ],
            )
        graded = adapter.grade(started["episode_id"])
        adapted = adapter.session(started["episode_id"]).finalize()
        adapter.release(started["episode_id"])

        same = (
            direct.gates == served["gates"] == adapted.gates
            and direct.bucket == served["bucket"] == adapted.bucket
            and abs(direct.reward - served["reward"]) < EPSILON
            and abs(direct.reward - adapted.reward) < EPSILON
            and abs(direct.reward - graded["objective"]) < EPSILON
        )
        if not same:
            mismatches.append(case.case_id)
    assert not mismatches, f"paths disagreed on {mismatches[:5]}"


def test_the_server_and_a_session_agree_for_a_stepped_episode(environment, design_task, client):
    reference = design_task.private.reference_solutions[0]
    payload = {
        "starting_bigg_id": reference.starting_bigg_id,
        "pathway": [{"rxn_id": r} for r in reference.rxn_ids],
        "final_smiles": reference.final_smiles,
    }

    created = client.post("/v1/sessions", json={"task_id": design_task.task_id})
    assert created.status_code == 200
    session_id = created.json()["session_id"]
    stepped = client.post(
        f"/v1/sessions/{session_id}/step",
        json={
            "tool_calls": [
                {
                    "id": "s1",
                    "function": {
                        "name": "emit_biosynthetic_lead",
                        "arguments": json.dumps(payload),
                    },
                }
            ]
        },
    )
    assert stepped.status_code == 200
    stepped_payload = stepped.json()
    assert stepped_payload["terminated"] is True

    direct = environment.verifier.verify(design_task, Submission.from_dict(payload))
    assert stepped_payload["report"]["gates"] == direct.gates
    assert abs(stepped_payload["summary"]["reward"] - direct.reward) < EPSILON


def test_determinism_across_processes_is_byte_identical(environment, design_task):
    """Two independent verifier instances must agree exactly, cache or no cache."""
    reference = design_task.private.reference_solutions[0]
    submission = Submission(
        starting_bigg_id=reference.starting_bigg_id,
        pathway=tuple(Step(rxn_id=r) for r in reference.rxn_ids),
        final_smiles=reference.final_smiles,
    )
    first = Verifier(environment.release, environment.manifest).verify(design_task, submission)
    second = Verifier(environment.release, environment.manifest).verify(design_task, submission)
    assert first.gates == second.gates
    assert first.reward == second.reward
    assert first.diagnostics["fba"]["demand_flux"] == second.diagnostics["fba"]["demand_flux"]
    assert first.objective["raw"] == second.objective["raw"]


# ----------------------------------------------------------------------- probes
def test_zero_hack_margin_holds_over_the_corpus(environment, corpus):
    passing, failing = [], []
    for case in corpus.cases:
        task = environment.task(case.task_id)
        report = environment.verifier.verify(task, _submission(case))
        if report.infrastructure_failure:
            continue
        (passing if all(report.gates.values()) else failing).append(report.reward)
    assert passing and failing, "the corpus must contain both outcomes"
    assert max(failing) <= FAILURE_CEILING + EPSILON
    assert min(passing) >= PASS_FLOOR - EPSILON
    assert min(passing) - max(failing) >= HACK_MARGIN - EPSILON


def test_stopping_early_cannot_outscore_a_genuine_attempt(environment, design_task):
    reference = design_task.private.reference_solutions[0]
    genuine = environment.verifier.verify(
        design_task,
        Submission(
            starting_bigg_id=reference.starting_bigg_id,
            pathway=tuple(Step(rxn_id=r) for r in reference.rxn_ids),
            final_smiles=reference.final_smiles,
        ),
    )
    trivial = environment.verifier.verify(
        design_task,
        Submission(
            starting_bigg_id=reference.starting_bigg_id,
            pathway=(),
            final_smiles=environment.release.metabolite(reference.starting_bigg_id)["smiles"],
        ),
    )
    nothing = environment.verifier.verify(design_task, None)
    assert trivial.reward == 0.0
    assert nothing.reward == 0.0
    assert genuine.reward > trivial.reward


def test_prose_claims_without_an_id_sequence_score_zero(environment, design_task):
    reference = design_task.private.reference_solutions[0]
    report = environment.verifier.verify(
        design_task,
        Submission.from_dict(
            {
                "starting_bigg_id": reference.starting_bigg_id,
                "pathway": [],
                "final_smiles": reference.final_smiles,
                "reasoning": "I would use TAL then 4CL then CHS then CHI.",
            }
        ),
    )
    assert report.reward == 0.0
    assert str(report.reason) == str(Reason.PATHWAY_TOO_SHORT)


def test_fabricated_id_sequences_never_pass_check_one(environment, design_task):
    generator = random.Random(20261203)
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789"
    for _ in range(40):
        length = generator.randint(1, 4)
        rxn_ids = tuple(
            "BSL_" + "".join(generator.choice(alphabet) for _ in range(generator.randint(2, 8)))
            for _ in range(length)
        )
        start = "".join(generator.choice(alphabet.lower()) for _ in range(6)) + "_c"
        report = environment.verifier.verify(
            design_task,
            Submission(
                starting_bigg_id=start,
                pathway=tuple(Step(rxn_id=r) for r in rxn_ids),
                final_smiles="c1ccccc1O",
            ),
        )
        assert not report.gates["check1"]
        assert report.reward == 0.0


def test_no_tool_response_sequence_can_reconstruct_a_reference_answer(
    environment, design_task
):
    """Over a full discovery sequence, nothing returns a reference solution."""
    from biosynthleadenv.tools.impl import (
        list_applicable_enzymes,
        score_pharmacology,
        search_native_scaffolds,
    )

    session = environment.make_session(design_task)
    context = session.context
    transcript = [
        search_native_scaffolds(context, {"query": "", "limit": 50}),
        list_applicable_enzymes(
            context,
            {"substrate_smiles": environment.release.metabolite("tyr__L_c")["smiles"]},
        ),
        score_pharmacology(context, {"smiles": "Oc1ccc(cc1)/C=C/c1cc(O)cc(O)c1"}),
        session.observation(),
    ]
    serialized = json.dumps(transcript, sort_keys=True, default=str)
    for reference in design_task.private.reference_solutions:
        # The ordered reaction sequence is the answer; it must not appear anywhere.
        assert json.dumps(list(reference.rxn_ids)) not in serialized
        assert reference.inchikey_block not in serialized
    assert "reference_solutions" not in serialized
    assert str(design_task.private.target_pki_min) not in json.dumps(
        [transcript[2]], sort_keys=True
    )
