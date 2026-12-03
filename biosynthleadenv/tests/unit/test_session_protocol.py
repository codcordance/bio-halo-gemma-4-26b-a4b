"""Budget accounting and tool-call parsing, in isolation from the chemistry."""

from __future__ import annotations

import json

import pytest

from biosynthleadenv.manifest import default_manifest
from biosynthleadenv.session.budget import (
    TERMINATION_BUDGET_EXHAUSTED,
    TERMINATION_SUBMITTED,
    Budget,
)
from biosynthleadenv.session.protocol import (
    ERROR_SCHEMA,
    CallResult,
    ToolCall,
    prose_only_call,
    schema_error,
)


@pytest.fixture(scope="module")
def manifest():
    return default_manifest()


def test_budget_starts_from_the_manifest(manifest):
    budget = Budget.from_manifest(manifest)
    assert budget.max_calls == manifest["session"]["max_tool_calls"]
    assert budget.free_malformed_retries == manifest["session"]["free_malformed_retries"]
    assert budget.remaining == budget.max_calls
    assert not budget.exhausted


def test_spending_is_immutable_and_clamped(manifest):
    budget = Budget.from_manifest(manifest)
    spent = budget.spend()
    assert budget.calls_used == 0, "the original must not be mutated"
    assert spent.calls_used == 1
    exhausted = spent.spend(999)
    assert exhausted.calls_used == exhausted.max_calls
    assert exhausted.exhausted
    assert exhausted.remaining == 0


def test_the_first_malformed_call_is_free_and_later_ones_are_not(manifest):
    budget = Budget.from_manifest(manifest)
    budget, free = budget.record_malformed()
    assert free is True
    assert budget.calls_used == 0
    assert budget.malformed_calls == 1

    budget, free = budget.record_malformed()
    assert free is False
    assert budget.calls_used == 1
    assert budget.malformed_calls == 2
    # Malformed counts are tracked separately from budget consumption.
    assert budget.malformed_calls != budget.calls_used


def test_termination_is_sticky(manifest):
    budget = Budget.from_manifest(manifest).terminate(TERMINATION_SUBMITTED)
    assert budget.terminated
    again = budget.terminate(TERMINATION_BUDGET_EXHAUSTED)
    assert again.termination_reason == TERMINATION_SUBMITTED


def test_tool_call_parses_openai_shape():
    call = ToolCall.from_openai(
        {
            "id": "call_7",
            "function": {"name": "score_pharmacology", "arguments": json.dumps({"smiles": "CCO"})},
        }
    )
    assert call.call_id == "call_7"
    assert call.name == "score_pharmacology"
    assert call.arguments == {"smiles": "CCO"}


def test_tool_call_tolerates_malformed_argument_json():
    call = ToolCall.from_openai({"id": "x", "function": {"name": "t", "arguments": "{not json"}})
    assert call.arguments == {}
    assert call.raw_arguments == "{not json"


def test_tool_call_accepts_dict_arguments_and_missing_id():
    call = ToolCall.from_openai({"function": {"name": "t", "arguments": {"a": 1}}}, index=3)
    assert call.arguments == {"a": 1}
    assert call.call_id == "call_3"


def test_tool_call_handles_non_object_arguments():
    call = ToolCall.from_openai({"id": "y", "function": {"name": "t", "arguments": "[1,2]"}})
    assert call.arguments == {}


def test_schema_error_is_serialisable_as_a_tool_message():
    error = schema_error(prose_only_call(), "no tool call", counted=True)
    assert error.error_code
    message = error.to_message()
    assert message["role"] == "tool"
    assert json.loads(message["content"])["message"] == "no tool call"


def test_call_result_round_trips():
    result = CallResult(
        call_id="1", name="t", ok=False, content={"error": ERROR_SCHEMA}, error_code=ERROR_SCHEMA
    )
    payload = result.to_dict()
    assert payload["ok"] is False
    assert payload["error_code"] == ERROR_SCHEMA
