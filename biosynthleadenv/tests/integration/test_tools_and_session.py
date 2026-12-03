"""Tools and the session protocol, against the real release."""

from __future__ import annotations

import json

import pytest

from biosynthleadenv.session.protocol import (
    ERROR_AFTER_TERMINATION,
    ERROR_BUDGET_EXHAUSTED,
    ERROR_TOOL_REQUIRED,
    ERROR_UNKNOWN_TOOL,
    ToolCall,
)
from biosynthleadenv.tools.impl import (
    ToolError,
    check_pathway_physics,
    list_applicable_enzymes,
    score_pharmacology,
    search_native_scaffolds,
)
from biosynthleadenv.tools.schemas import TOOLS, openai_tools, tool_names
from tests.conftest import requires_release, requires_tasks

pytestmark = [requires_release, requires_tasks]


@pytest.fixture
def session(environment, design_task):
    return environment.make_session(design_task)


@pytest.fixture
def context(session):
    return session.context


def _call(name: str, arguments: dict) -> ToolCall:
    return ToolCall.from_openai(
        {"id": f"c_{name}", "function": {"name": name, "arguments": json.dumps(arguments)}}
    )


# ------------------------------------------------------------------------ schemas
def test_the_tool_table_is_advertised_once_and_is_valid_json_schema():
    tools = openai_tools()
    assert len(tools) == len(TOOLS) == 5
    for tool in tools:
        function = tool["function"]
        assert function["parameters"]["type"] == "object"
        assert set(function["parameters"]["required"]) <= set(
            function["parameters"]["properties"]
        )
    assert "emit_biosynthetic_lead" in tool_names()


def test_the_terminal_tool_is_the_only_terminal_one():
    terminal = [spec.name for spec in TOOLS if spec.terminal]
    assert terminal == ["emit_biosynthetic_lead"]


# -------------------------------------------------------------------------- tools
def test_search_native_scaffolds_finds_a_starting_point(context):
    response = search_native_scaffolds(context, {"query": "tyrosine", "limit": 5})
    assert response["results"]
    first = response["results"][0]
    assert {"bigg_id", "name", "smiles", "mw", "native_flux_capacity"} <= set(first)


def test_search_respects_the_molecular_weight_window(context):
    response = search_native_scaffolds(
        context, {"query": "", "min_mw": 100.0, "max_mw": 200.0, "limit": 20}
    )
    assert all(100.0 <= row["mw"] <= 200.0 for row in response["results"])


def test_search_rejects_a_missing_query(context):
    with pytest.raises(ToolError):
        search_native_scaffolds(context, {})


def test_list_applicable_enzymes_returns_real_catalog_chemistry(context, environment):
    tyrosine = environment.release.metabolite("tyr__L_c")["smiles"]
    response = list_applicable_enzymes(context, {"substrate_smiles": tyrosine})
    assert response["results"]
    ids = {row["rxn_id"] for row in response["results"]}
    assert "BSL_TAL" in ids
    row = next(row for row in response["results"] if row["rxn_id"] == "BSL_TAL")
    assert row["cofactors_out_bigg"] == {"nh4_c": 1}
    assert row["delta_g_kj_mol"] < 0
    assert row["thermodynamic_estimate_covered"] is True
    assert row["product_smiles"]


def test_list_applicable_enzymes_honours_the_class_filter(context, environment):
    tyrosine = environment.release.metabolite("tyr__L_c")["smiles"]
    response = list_applicable_enzymes(
        context, {"substrate_smiles": tyrosine, "reaction_class_filter": "ammonia_lyase"}
    )
    assert response["results"]
    assert {row["reaction_class"] for row in response["results"]} == {"ammonia_lyase"}


def test_list_applicable_enzymes_rejects_a_bad_substrate(context):
    with pytest.raises(ToolError):
        list_applicable_enzymes(context, {"substrate_smiles": "not a molecule"})


def test_score_pharmacology_returns_only_quantized_values(context):
    response = score_pharmacology(context, {"smiles": "Oc1ccc(cc1)/C=C/c1cc(O)cc(O)c1"})
    assert response["on_target"]["pki_q"] % 0.5 == 0
    assert set(response["on_target"]["emosaic"]) == {"in_distribution", "band"}
    assert response["selectivity_margin_q"] % 0.5 == 0
    assert response["rung"] == str(context.manifest["rung"])
    # No continuous uncertainty anywhere in the payload.
    assert "predicted_abs_err" not in json.dumps(response)


def test_repeated_pharmacology_calls_cannot_locate_a_boundary(context):
    """Neighbouring molecules shape to the same value; the surface is a grid."""
    first = score_pharmacology(context, {"smiles": "Oc1ccc(cc1)/C=C/c1cc(O)cc(O)c1"})
    again = score_pharmacology(context, {"smiles": "Oc1ccc(cc1)/C=C/c1cc(O)cc(O)c1"})
    assert first["on_target"]["pki_q"] == again["on_target"]["pki_q"]
    assert first["on_target"]["emosaic"] == again["on_target"]["emosaic"]


def test_check_pathway_physics_reports_the_whole_cell_result(context):
    response = check_pathway_physics(
        context,
        {
            "starting_bigg_id": "tyr__L_c",
            "steps": [{"rxn_id": r} for r in ("BSL_TAL", "BSL_4CL", "BSL_CHS", "BSL_CHI")],
        },
    )
    assert response["stoichiometry_valid"] is True
    assert response["lp_status"] == "optimal"
    assert response["net_dg_kj_mol"] < 0
    assert response["demand_flux"] > 0
    assert response["detail"]["final_product_formula"] == "C15H12O5"


def test_check_pathway_physics_reports_a_dead_end_without_raising(context):
    response = check_pathway_physics(
        context, {"starting_bigg_id": "tyr__L_c", "steps": [{"rxn_id": "BSL_CHI"}]}
    )
    assert response["stoichiometry_valid"] is False
    assert response["lp_status"] == "not_run"
    assert "dead end" in response["detail"]["error"]


def test_check_pathway_physics_rejects_an_unknown_reaction(context):
    response = check_pathway_physics(
        context, {"starting_bigg_id": "tyr__L_c", "steps": [{"rxn_id": "NOPE"}]}
    )
    assert "unknown rxn_id" in response["detail"]["error"]


# ------------------------------------------------------------------- the protocol
def test_turn_zero_observation_contains_the_brief_and_the_tools(session):
    observation = session.observation()
    assert set(observation) >= {"task", "tools", "budget", "release"}
    assert len(observation["tools"]) == 5
    assert "reference_solutions" not in json.dumps(observation)


def test_a_prose_only_turn_costs_nothing_once_then_costs_budget(session):
    first = session.handle_turn([], assistant_text="let me think")
    assert first.results[0].error_code == ERROR_TOOL_REQUIRED
    assert first.results[0].counted_against_budget is False
    assert session.budget.calls_used == 0
    assert session.budget.malformed_calls == 1

    second = session.handle_turn([], assistant_text="still thinking")
    assert second.results[0].counted_against_budget is True
    assert session.budget.calls_used == 1


def test_an_unknown_tool_is_a_schema_error(session):
    outcome = session.handle_turn([_call("inspect_private_task", {})])
    assert outcome.results[0].error_code == ERROR_UNKNOWN_TOOL
    assert not outcome.results[0].ok


def test_a_missing_required_argument_is_a_schema_error(session):
    outcome = session.handle_turn([_call("score_pharmacology", {})])
    assert not outcome.results[0].ok
    assert "missing required argument" in outcome.results[0].content["message"]


def test_parallel_calls_run_in_emitted_order_and_truncate_at_the_budget(
    environment, design_task
):
    session = environment.make_session(design_task)
    many = [_call("search_native_scaffolds", {"query": "tyr"}) for _ in range(20)]
    outcome = session.handle_turn(many)
    assert len(outcome.results) == 20
    executed = [result for result in outcome.results if result.ok]
    truncated = [
        result for result in outcome.results if result.error_code == ERROR_BUDGET_EXHAUSTED
    ]
    assert len(executed) == session.budget.max_calls
    assert len(truncated) == 20 - session.budget.max_calls
    assert session.budget.exhausted


def test_budget_exhaustion_without_a_submission_terminates_at_zero(environment, design_task):
    session = environment.make_session(design_task)
    session.handle_turn([_call("search_native_scaffolds", {"query": "tyr"}) for _ in range(20)])
    assert session.terminated
    report = session.finalize()
    assert report.reward == 0.0
    assert session.budget.termination_reason == "budget_exhausted"
    assert session.summary()["termination_reason"] == "budget_exhausted"


def test_calls_after_the_terminal_submission_are_rejected(environment, design_task):
    session = environment.make_session(design_task)
    reference = design_task.private.reference_solutions[0]
    submit = _call(
        "emit_biosynthetic_lead",
        {
            "starting_bigg_id": reference.starting_bigg_id,
            "pathway": [{"rxn_id": r} for r in reference.rxn_ids],
            "final_smiles": reference.final_smiles,
        },
    )
    first = session.handle_turn([submit])
    assert first.terminated
    assert first.results[0].terminal

    again = session.handle_turn([_call("search_native_scaffolds", {"query": "tyr"})])
    assert again.results[0].error_code == ERROR_AFTER_TERMINATION
    assert again.results[0].counted_against_budget is False


def test_a_call_emitted_after_the_submission_in_the_same_turn_is_rejected(
    environment, design_task
):
    session = environment.make_session(design_task)
    reference = design_task.private.reference_solutions[0]
    submit = _call(
        "emit_biosynthetic_lead",
        {
            "starting_bigg_id": reference.starting_bigg_id,
            "pathway": [{"rxn_id": r} for r in reference.rxn_ids],
            "final_smiles": reference.final_smiles,
        },
    )
    outcome = session.handle_turn([submit, _call("score_pharmacology", {"smiles": "CCO"})])
    assert outcome.results[0].terminal
    assert outcome.results[1].error_code == ERROR_AFTER_TERMINATION


def test_sessions_are_isolated(environment, design_task):
    first = environment.make_session(design_task)
    second = environment.make_session(design_task)
    first.handle_turn([_call("search_native_scaffolds", {"query": "tyr"})])
    assert first.budget.calls_used == 1
    assert second.budget.calls_used == 0
    assert first.session_id != second.session_id
    assert first.transcript is not second.transcript
