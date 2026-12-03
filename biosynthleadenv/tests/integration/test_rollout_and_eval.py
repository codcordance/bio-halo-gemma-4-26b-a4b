"""The stub rollout, the eval runner, resume, and the adapter's dataset interface."""

from __future__ import annotations

import json

import pytest

from biosynthleadenv.eval.artifacts import RunStore
from biosynthleadenv.eval.fingerprint import FingerprintMismatch
from biosynthleadenv.eval.runner import (
    EvalConfig,
    build_client,
    replay_reference_solution,
    run_eval,
)
from biosynthleadenv.halo_adapter.core import AdapterCore
from biosynthleadenv.halo_adapter.environment import HaloUnavailable, build_environment_class
from biosynthleadenv.inference.rollout import DEFAULT_SYSTEM_PROMPT, prompt_sha256, run_episode
from biosynthleadenv.inference.stub import StubClient
from biosynthleadenv.tasks.records import MODE_FIXED_TARGET
from tests.conftest import TASKS_DIR, requires_release, requires_tasks

pytestmark = [requires_release, requires_tasks]


# ----------------------------------------------------------------- stub rollouts
def test_the_stub_plays_a_complete_episode_with_no_gpu(environment, design_task):
    client = StubClient()
    session = environment.make_session(design_task)
    result = run_episode(session, client)
    assert result.error is None
    assert session.terminated
    assert result.summary["termination_reason"] == "submitted"
    assert 0.0 <= result.summary["reward"] <= 1.0
    assert result.summary["prompt_sha256"] == prompt_sha256(DEFAULT_SYSTEM_PROMPT)
    assert result.turns >= 4


def test_the_stub_leaves_budget_headroom(environment, design_task):
    """A minimally competent trajectory should not spend the whole budget."""
    client = StubClient()
    session = environment.make_session(design_task)
    run_episode(session, client)
    assert session.budget.calls_used <= session.budget.max_calls
    assert session.budget.remaining >= 1


def test_a_prose_first_turn_costs_the_free_retry_not_the_episode(environment, design_task):
    client = StubClient(prose_first_turn=True)
    session = environment.make_session(design_task)
    result = run_episode(session, client)
    assert session.budget.malformed_calls >= 1
    assert result.summary["termination_reason"] == "submitted"


def test_an_unknown_tool_call_is_absorbed_as_a_schema_error(environment, design_task):
    client = StubClient(emit_unknown_tool=True)
    session = environment.make_session(design_task)
    result = run_episode(session, client)
    assert any(call["error_code"] == "unknown_tool" for call in result.call_log)
    assert session.terminated


def test_the_stub_identity_probe_reports_a_model(environment):
    identity = StubClient().identity()
    assert identity["resolved_model"]
    assert identity["chat_template_ok"] is True


def test_an_inference_failure_is_not_reported_as_budget_exhaustion(environment, design_task):
    """An episode that died because the endpoint failed did not spend its budget.

    Observed live: a slow model timed out after seven clean calls and the summary still
    said ``budget_exhausted`` with five calls left.  The termination reason has to say
    what actually happened, or an artifact misattributes a serving problem to the agent.
    """
    from biosynthleadenv.inference.client import InferenceError

    class FailingClient(StubClient):
        def complete(self, messages, tools=None, *, tool_choice="auto"):
            if len(messages) > 2:  # let one real turn happen first
                raise InferenceError("timed out")
            return super().complete(messages, tools, tool_choice=tool_choice)

    client = FailingClient()
    session = environment.make_session(design_task)
    result = run_episode(session, client)

    assert result.error is not None
    assert session.budget.remaining > 0, "the budget was not actually spent"
    assert result.summary["termination_reason"] == "timeout"
    assert result.summary["inference_error"] == "timed out"
    assert result.summary["reward"] == 0.0


def test_an_episode_deadline_is_reported_as_a_timeout(environment, design_task):
    client = StubClient()
    session = environment.make_session(design_task)
    result = run_episode(session, client, deadline_s=-1.0)
    assert result.turns == 0
    assert "deadline" in (result.error or "")
    assert result.summary["termination_reason"] == "timeout"


# --------------------------------------------------------------------- eval runs
def test_eval_writes_artifacts_and_aggregates_with_the_validity_label(tmp_path, environment):
    config = EvalConfig(
        split="val",
        limit=2,
        stub=True,
        tasks_dir=str(TASKS_DIR),
        runs_root=str(tmp_path / "runs"),
    )
    summary = run_eval(config, run_id="test-run")
    assert summary["episodes"] >= 1
    assert summary["six_check_pass_at_1_label"] == "validity_metric_not_therapeutic_success"
    assert summary["rung"] == str(environment.manifest["rung"])
    assert summary["episodes_per_minute"] is not None
    assert "latency" in summary

    store = RunStore(directory=tmp_path / "runs" / "test-run", run_id="test-run")
    episodes = store.episodes()
    assert len(episodes) == summary["episodes"]
    assert (store.directory / "summary.json").is_file()
    assert (store.directory / "fingerprint.json").is_file()
    first = episodes[0]["summary"]["task_id"]
    assert store.replay_path(first).is_file()


def test_resume_skips_completed_tasks_and_keeps_the_fingerprint(tmp_path):
    root = str(tmp_path / "runs")
    first = run_eval(
        EvalConfig(split="val", limit=1, stub=True, tasks_dir=str(TASKS_DIR), runs_root=root),
        run_id="resumable",
    )
    second = run_eval(
        EvalConfig(
            split="val",
            limit=2,
            stub=True,
            tasks_dir=str(TASKS_DIR),
            runs_root=root,
            resume=True,
        ),
        run_id="resumable",
    )
    assert second["episodes"] >= first["episodes"]
    assert second["resumed"] is True
    store = RunStore(directory=tmp_path / "runs" / "resumable", run_id="resumable")
    done = store.completed_task_ids()
    assert len(done) == second["episodes"]


def test_a_changed_fingerprint_refuses_to_resume(tmp_path, environment):
    root = tmp_path / "runs"
    store = RunStore.open(
        root,
        "guarded",
        fingerprint={"release": "v1", "manifest_sha256": "aaa"},
        config={},
        resume=False,
    )
    assert store.directory.is_dir()
    with pytest.raises(FingerprintMismatch) as error:
        RunStore.open(
            root,
            "guarded",
            fingerprint={"release": "v1", "manifest_sha256": "bbb"},
            config={},
            resume=True,
        )
    assert "manifest_sha256" in str(error.value)


def test_replaying_a_reference_solution_is_the_zero_score_triage_step(environment, design_task):
    result = replay_reference_solution(environment, design_task.task_id)
    assert result["passes"] is True
    assert "environment is sound" in result["interpretation"]


def test_build_client_falls_back_to_the_stub_without_an_endpoint():
    assert isinstance(build_client(EvalConfig()), StubClient)
    assert isinstance(build_client(EvalConfig(stub=True, endpoint="http://x/v1")), StubClient)


# ------------------------------------------------------------------- the adapter
def test_the_adapter_dataset_interface_carries_no_private_data(environment):
    core = AdapterCore(environment=environment, split="val")
    rows = core.dataset_rows()
    assert rows
    serialized = json.dumps(rows, sort_keys=True)
    assert "reference_solutions" not in serialized
    for row in rows:
        assert set(row) == {"task_id", "prompt", "answer", "context"}
        # `answer` is the task id, so a trainer expecting the field gets one without any
        # hidden reference answer crossing the interface.
        assert row["answer"] == row["task_id"]


def test_the_adapter_reports_terminal_reward_only(environment, design_task):
    core = AdapterCore(environment=environment)
    started = core.reset(design_task.task_id)
    episode = started["episode_id"]
    mid = core.step(
        episode,
        [
            {
                "id": "a",
                "function": {
                    "name": "search_native_scaffolds",
                    "arguments": json.dumps({"query": "tyr"}),
                },
            }
        ],
    )
    assert mid["reward"] == 0.0
    assert mid["done"] is False

    reference = design_task.private.reference_solutions[0]
    final = core.step(
        episode,
        [
            {
                "id": "b",
                "function": {
                    "name": "emit_biosynthetic_lead",
                    "arguments": json.dumps(
                        {
                            "starting_bigg_id": reference.starting_bigg_id,
                            "pathway": [{"rxn_id": r} for r in reference.rxn_ids],
                            "final_smiles": reference.final_smiles,
                        }
                    ),
                },
            }
        ],
    )
    assert final["done"] is True
    assert final["reward"] == 0.0, "reward arrives through the grade, not the step"

    graded = core.grade(episode)
    assert 0.0 <= graded["objective"] <= 1.0
    assert set(graded["shaping"]) == {
        "metabolic_gate",
        "pharmacology_gate",
        "therapeutic_success",
    }
    metrics = graded["metrics"]
    assert metrics["check1"] == 1.0
    assert core.release(episode) is not None
    assert core.release(episode) is None


def test_the_halo_class_is_only_built_on_demand():
    """Importing the adapter must never require Halo; asking for the class may."""
    try:
        build_environment_class()
    except HaloUnavailable as error:
        assert "not importable" in str(error)
        assert "AdapterCore" in str(error)
    else:  # pragma: no cover - only on a machine with Halo installed
        pytest.skip("Halo is installed here, so the unavailable path cannot be exercised")


# -------------------------------------------------------------- fixed-target mode
def test_fixed_target_mode_disables_pharmacology_and_demands_an_exact_match(environment):
    tasks = [t for t in environment.tasks("fixed_target") if t.private.reference_solutions]
    if not tasks:
        pytest.skip("no fixed-target tasks generated")
    task = tasks[0]
    assert task.mode == MODE_FIXED_TARGET
    assert task.public.target_molecule_smiles

    from biosynthleadenv.verifier.types import Step, Submission

    reference = task.private.reference_solutions[0]
    report = environment.verifier.verify(
        task,
        Submission(
            starting_bigg_id=reference.starting_bigg_id,
            pathway=tuple(Step(rxn_id=r) for r in reference.rxn_ids),
            final_smiles=reference.final_smiles,
        ),
    )
    assert report.gates["check1"] is True
    skipped = [result for result in report.checks if result.skipped and result.index >= 5]
    assert len(skipped) == 2, "checks 5 and 6 are disabled in this mode"
    assert report.therapeutic_success is False
    assert "undefined without the pharmacology oracle" in (
        report.diagnostics.get("therapeutic_success_note", "")
    )


def test_fixed_target_mode_rejects_a_different_molecule(environment):
    """A valid pathway that makes the wrong molecule fails on the match, not by luck."""
    tasks = [
        t
        for t in environment.tasks("fixed_target")
        if t.private.reference_solutions and len(t.private.reference_solutions[0].rxn_ids) >= 2
    ]
    if not tasks:
        pytest.skip("no fixed-target task with a multi-step reference solution")
    task = tasks[0]

    from biosynthleadenv.verifier.replay import replay_pathway
    from biosynthleadenv.verifier.types import Reason, Step, Submission

    reference = task.private.reference_solutions[0]
    shortened = reference.rxn_ids[:-1]
    reactions = [environment.release.reaction(rxn_id) for rxn_id in shortened]
    start_smiles = environment.release.metabolite(reference.starting_bigg_id)["smiles"]

    # Replay the truncated pathway to learn what it actually makes, then submit that: the
    # chemistry is sound, the molecule is simply not the one the task asked for.
    walked = replay_pathway(start_smiles, reactions, [None] * len(shortened), start_smiles)
    intermediate = (
        walked.steps[-1].product_smiles if walked.steps else None
    )
    if intermediate is None:
        pytest.skip("could not replay a shorter pathway for this task")

    report = environment.verifier.verify(
        task,
        Submission(
            starting_bigg_id=reference.starting_bigg_id,
            pathway=tuple(Step(rxn_id=rxn_id) for rxn_id in shortened),
            final_smiles=intermediate,
        ),
    )
    assert not report.gates["check1"]
    assert str(report.reason) == str(Reason.TARGET_MOLECULE_MISMATCH)
    assert report.checks[0].detail["required_target_block"] == reference.inchikey_block


def test_a_task_enforces_its_own_starting_metabolite(environment, design_task):
    """The start is part of the brief, and the verifier reads it from the task record."""
    from biosynthleadenv.verifier.types import Reason, Step, Submission

    assert design_task.private.allowed_starts
    assert list(design_task.public.starting_candidates) == list(
        design_task.private.allowed_starts
    )
    other = next(
        bigg_id
        for bigg_id, record in sorted(environment.release.metabolites.items())
        if record["compartment"] == "c"
        and bigg_id not in design_task.private.allowed_starts
        and record.get("enumeration_seed")
    )
    reference = design_task.private.reference_solutions[0]
    report = environment.verifier.verify(
        design_task,
        Submission(
            starting_bigg_id=other,
            pathway=tuple(Step(rxn_id=rxn_id) for rxn_id in reference.rxn_ids),
            final_smiles=reference.final_smiles,
        ),
    )
    assert str(report.reason) == str(Reason.STARTING_METABOLITE_NOT_ALLOWED)
    assert report.reward == 0.0


def test_the_pharmacology_tool_is_disabled_in_fixed_target_mode(environment):
    tasks = [t for t in environment.tasks("fixed_target") if t.private.reference_solutions]
    if not tasks:
        pytest.skip("no fixed-target tasks generated")
    from biosynthleadenv.tools.impl import score_pharmacology

    session = environment.make_session(tasks[0])
    response = score_pharmacology(session.context, {"smiles": "CCO"})
    assert response["disabled"] is True
