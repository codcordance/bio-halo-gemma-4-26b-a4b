"""Driving one episode against an inference endpoint.

The default prompt below is part of the environment: it is hashed into every artifact as
``prompt_sha256`` so a reported score always says which scaffold produced it.  Changing
it changes the hash, which is how "the smoke set was re-run under a new prompt" becomes
visible rather than implicit.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from biosynthleadenv.inference.client import Completion, InferenceError
from biosynthleadenv.session.budget import TERMINATION_ERROR, TERMINATION_TIMEOUT
from biosynthleadenv.session.protocol import ToolCall
from biosynthleadenv.session.session import Session

DEFAULT_SYSTEM_PROMPT = """You are a metabolic engineer designing a selective drug lead \
together with the Escherichia coli pathway that produces it.

Work only through the tools. Every turn must contain at least one tool call; a turn of \
prose alone is counted as a malformed call and costs you budget.

How to work:
1. `search_native_scaffolds` to pick a native cytosolic starting metabolite.
2. `list_applicable_enzymes` on the current molecule to see which catalog reactions \
apply, what cofactors they need and how favourable they are. Repeat as you extend the \
pathway, one enzyme at a time.
3. `score_pharmacology` on a candidate product to see quantized potency, selectivity \
and drug-likeness. Values are deliberately coarse; repeated calls will not reveal more.
4. `check_pathway_physics` to test stoichiometry, thermodynamics and whether the cell \
stays viable, before you commit.
5. `emit_biosynthetic_lead` to submit. This ends the episode.

Constraints that are verified, not negotiated: the pathway must use only catalog \
reaction ids, start from a real BiGG metabolite, stay within the enzyme budget, balance \
every element and charge, be thermodynamically feasible, keep biomass above the floor \
while carrying flux to the product, and the product must be drug-like and confidently \
predicted. You have a fixed number of tool calls including the submission, so spend them \
deliberately."""

USER_PROMPT_HEADER = (
    "Here is the task, the tool list and your remaining budget as JSON. Begin."
)


class CompletionClient(Protocol):
    """What a rollout needs from an inference client."""

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        tool_choice: str = "auto",
    ) -> Completion: ...

    def resolve_model(self, *, hint: str | None = None) -> str: ...


def prompt_sha256(system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
    """Hash of the default prompt scaffold, recorded in every artifact."""
    return hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()


@dataclass
class EpisodeResult:
    """One episode's outcome, transcript and accounting."""

    summary: dict[str, Any]
    transcript: list[dict[str, Any]]
    call_log: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    turns: int = 0
    model: str = ""
    prompt_sha256: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "turns": self.turns,
            "model": self.model,
            "prompt_sha256": self.prompt_sha256,
            "usage": self.usage,
            "error": self.error,
            "call_log": self.call_log,
            "transcript": self.transcript,
        }


def run_episode(
    session: Session,
    client: CompletionClient,
    *,
    max_turns: int | None = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    deadline_s: float | None = None,
) -> EpisodeResult:
    """Drive one episode to termination."""
    observation = session.observation()
    tools = observation["tools"]
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": json.dumps(
                {"instructions": USER_PROMPT_HEADER, **observation}, sort_keys=True
            ),
        },
    ]

    # One turn per call plus headroom for malformed turns that cost no budget.
    turn_cap = max_turns or (session.budget.max_calls + session.budget.free_malformed_retries + 2)
    usage_total: dict[str, Any] = {}
    started = time.time()
    turns = 0
    error: str | None = None
    model = ""

    try:
        model = client.resolve_model()
    except InferenceError as exc:
        error = str(exc)

    timed_out = False
    while not error and not session.terminated and turns < turn_cap:
        if deadline_s is not None and time.time() - started > deadline_s:
            error = f"episode deadline of {deadline_s}s exceeded"
            timed_out = True
            break
        turns += 1
        try:
            completion = client.complete(messages, tools)
        except InferenceError as exc:
            error = str(exc)
            break

        _accumulate(usage_total, completion.usage)
        calls = [
            ToolCall.from_openai(payload, index)
            for index, payload in enumerate(completion.tool_calls)
        ]
        messages.append(_assistant_message(completion))
        outcome = session.handle_turn(calls, assistant_text=completion.content)
        messages.extend(outcome.messages())

    # An episode that ended because inference failed did not spend its budget, and the
    # artifact must not claim it did: the termination reason is what actually happened.
    if error and not session.terminated:
        session.budget = session.budget.terminate(
            TERMINATION_TIMEOUT if timed_out or "timed out" in error else TERMINATION_ERROR
        )

    summary = session.summary()
    summary["turns"] = turns
    summary["model"] = model
    summary["prompt_sha256"] = prompt_sha256(system_prompt)
    if error:
        summary["inference_error"] = error

    return EpisodeResult(
        summary=summary,
        transcript=session.transcript,
        call_log=session.call_log,
        usage=usage_total,
        turns=turns,
        model=model,
        prompt_sha256=prompt_sha256(system_prompt),
        error=error,
    )


def _assistant_message(completion: Completion) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": completion.content or ""}
    if completion.tool_calls:
        message["tool_calls"] = completion.tool_calls
    return message


def _accumulate(total: dict[str, Any], usage: dict[str, Any]) -> None:
    for key, value in (usage or {}).items():
        if isinstance(value, (int, float)):
            total[key] = total.get(key, 0) + value
