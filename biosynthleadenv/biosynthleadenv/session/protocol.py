"""The turn protocol: how one assistant turn's tool calls are executed.

Rules, all of them enforced here rather than trusted to the model:

* Parallel calls in one turn run **sequentially in emitted order** up to the remaining
  budget; calls beyond it are truncated with a budget-exhausted error.
* Any call emitted after ``emit_biosynthetic_lead`` in the same turn is rejected.
* A turn with zero tool calls is treated as a malformed call: eligible for the free
  retry, and after that it consumes budget and returns a tool-required error.
* Every advertised call gets a result, including rejected ones.
* Budget exhausted without a valid submission terminates cleanly at 0.00.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

ERROR_SCHEMA = "schema_error"
ERROR_TOOL_REQUIRED = "tool_required"
ERROR_BUDGET_EXHAUSTED = "budget_exhausted"
ERROR_AFTER_TERMINATION = "after_termination"
ERROR_UNKNOWN_TOOL = "unknown_tool"
ERROR_HANDLER_FAILED = "handler_failed"


@dataclass(frozen=True)
class ToolCall:
    """One tool call as emitted by the model."""

    call_id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str | None = None

    @classmethod
    def from_openai(cls, payload: dict[str, Any], index: int = 0) -> ToolCall:
        """Parse an OpenAI-style tool call, tolerating malformed JSON arguments."""
        function = payload.get("function") or {}
        raw = function.get("arguments")
        arguments: dict[str, Any] = {}
        if isinstance(raw, dict):
            arguments = raw
            raw_text = json.dumps(raw, sort_keys=True)
        else:
            raw_text = raw if isinstance(raw, str) else None
            if raw_text:
                try:
                    parsed = json.loads(raw_text)
                    arguments = parsed if isinstance(parsed, dict) else {}
                except json.JSONDecodeError:
                    arguments = {}
        return cls(
            call_id=str(payload.get("id") or f"call_{index}"),
            name=str(function.get("name") or ""),
            arguments=arguments,
            raw_arguments=raw_text,
        )


@dataclass(frozen=True)
class CallResult:
    """The outcome of one tool call, always returned to the model."""

    call_id: str
    name: str
    ok: bool
    content: dict[str, Any]
    error_code: str | None = None
    counted_against_budget: bool = True
    terminal: bool = False

    def to_message(self) -> dict[str, Any]:
        """The tool-role message to append to the transcript."""
        return {
            "role": "tool",
            "tool_call_id": self.call_id,
            "name": self.name,
            "content": json.dumps(self.content, sort_keys=True),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "name": self.name,
            "ok": self.ok,
            "error_code": self.error_code,
            "counted_against_budget": self.counted_against_budget,
            "terminal": self.terminal,
            "content": self.content,
        }


@dataclass
class TurnOutcome:
    """Everything one assistant turn produced."""

    results: list[CallResult] = field(default_factory=list)
    terminated: bool = False
    submission_payload: dict[str, Any] | None = None

    def messages(self) -> list[dict[str, Any]]:
        return [result.to_message() for result in self.results]


def schema_error(
    call: ToolCall,
    message: str,
    *,
    counted: bool,
    code: str = ERROR_SCHEMA,
) -> CallResult:
    """A structured schema error — never an exception into the rollout loop."""
    return CallResult(
        call_id=call.call_id,
        name=call.name or "<unnamed>",
        ok=False,
        error_code=code,
        counted_against_budget=counted,
        content={
            "error": code,
            "message": message,
            "counted_against_budget": counted,
        },
    )


def prose_only_call(index: int = 0) -> ToolCall:
    """A synthetic call standing in for a turn that emitted no tool calls."""
    return ToolCall(call_id=f"prose_{index}", name="<none>", arguments={})
