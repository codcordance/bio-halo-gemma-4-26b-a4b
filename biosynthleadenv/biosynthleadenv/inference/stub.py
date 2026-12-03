"""A deterministic stub policy: the no-GPU fixture.

The stub is a first-class fixture, not a mock.  It speaks the same completion interface
as :class:`~biosynthleadenv.inference.client.InferenceClient` and plays a minimally
competent trajectory using only the advertised tools and the public task view — it never
reads a reference solution, a threshold from ``private``, or anything else an agent
could not see.  Everything except live-model validation must pass with no GPU present,
and this is what makes that true.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from biosynthleadenv.inference.client import Completion
from biosynthleadenv.tools.schemas import (
    CHECK_PATHWAY_PHYSICS,
    EMIT_BIOSYNTHETIC_LEAD,
    LIST_APPLICABLE_ENZYMES,
    SCORE_PHARMACOLOGY,
    SEARCH_NATIVE_SCAFFOLDS,
)

MODEL_ID = "stub/greedy-biosynth-v1"


@dataclass
class StubClient:
    """A scripted, greedy policy over the four discovery tools.

    Strategy: find a starting scaffold, extend it one enzyme at a time by taking the
    most exergonic applicable reaction that increases molecular weight, score the
    product, check the physics, then submit.  Deterministic, so it is usable as a
    regression fixture.
    """

    model: str = MODEL_ID
    endpoint: str = "stub://local"
    max_steps: int = 4
    prose_first_turn: bool = False
    emit_unknown_tool: bool = False
    start_preference: tuple[str, ...] = ("tyr__L_c", "phe__L_c", "accoa_c")

    # mutable per-episode state
    _turn: int = field(default=0, init=False)
    _start: str | None = field(default=None, init=False)
    _current_smiles: str | None = field(default=None, init=False)
    _steps: list[dict[str, str]] = field(default_factory=list, init=False)
    _scored: bool = field(default=False, init=False)
    _physics_checked: bool = field(default=False, init=False)
    _submitted: bool = field(default=False, init=False)

    def reset(self) -> None:
        """Clear per-episode state."""
        self._turn = 0
        self._start = None
        self._current_smiles = None
        self._steps = []
        self._scored = False
        self._physics_checked = False
        self._submitted = False

    def list_models(self) -> list[str]:
        return [self.model]

    def resolve_model(self, *, hint: str | None = None) -> str:
        return self.model

    def identity(self) -> dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "resolved_model": self.model,
            "available_models": [self.model],
            "probe_reply": "READY",
            "chat_template_ok": True,
            "stub": True,
        }

    # ------------------------------------------------------------------ completion
    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        tool_choice: str = "auto",
    ) -> Completion:
        """Produce the next tool call from the transcript so far."""
        self._turn += 1
        observation = _first_user_payload(messages)
        self._absorb_tool_results(messages)

        if self.prose_first_turn and self._turn == 1:
            return Completion(content="Let me think about this design first.", tool_calls=[])

        if self.emit_unknown_tool and self._turn == 1:
            return Completion(
                content="",
                tool_calls=[_call("1", "inspect_reference_solution", {"task_id": "x"})],
            )

        if self._start is None:
            candidates = list(observation.get("task", {}).get("starting_candidates", []))
            self._start = next(
                (c for c in self.start_preference if c in candidates),
                candidates[0] if candidates else "tyr__L_c",
            )
            return Completion(
                content="Looking for a native starting scaffold.",
                tool_calls=[
                    _call(
                        f"{self._turn}",
                        SEARCH_NATIVE_SCAFFOLDS,
                        {"query": self._start, "limit": 5},
                    )
                ],
            )

        if self._current_smiles and len(self._steps) < self.max_steps and not self._scored:
            return Completion(
                content=f"Extending the pathway, step {len(self._steps) + 1}.",
                tool_calls=[
                    _call(
                        f"{self._turn}",
                        LIST_APPLICABLE_ENZYMES,
                        {"substrate_smiles": self._current_smiles, "limit": 20},
                    )
                ],
            )

        if self._steps and not self._scored:
            self._scored = True
            return Completion(
                content="Scoring the candidate product.",
                tool_calls=[
                    _call(f"{self._turn}", SCORE_PHARMACOLOGY, {"smiles": self._current_smiles})
                ],
            )

        if self._steps and not self._physics_checked:
            self._physics_checked = True
            return Completion(
                content="Checking pathway physics before submitting.",
                tool_calls=[
                    _call(
                        f"{self._turn}",
                        CHECK_PATHWAY_PHYSICS,
                        {
                            "starting_bigg_id": self._start,
                            "steps": [{"rxn_id": step["rxn_id"]} for step in self._steps],
                        },
                    )
                ],
            )

        if not self._submitted and self._steps:
            self._submitted = True
            return Completion(
                content="Submitting the design.",
                tool_calls=[
                    _call(
                        f"{self._turn}",
                        EMIT_BIOSYNTHETIC_LEAD,
                        {
                            "starting_bigg_id": self._start,
                            "pathway": [{"rxn_id": step["rxn_id"]} for step in self._steps],
                            "final_smiles": self._current_smiles,
                        },
                    )
                ],
            )

        return Completion(content="No further action.", tool_calls=[])

    # --------------------------------------------------------------------- learning
    def _absorb_tool_results(self, messages: list[dict[str, Any]]) -> None:
        """Read the most recent tool result and update the plan."""
        for message in reversed(messages):
            if message.get("role") != "tool":
                continue
            name = message.get("name")
            try:
                content = json.loads(message.get("content") or "{}")
            except json.JSONDecodeError:
                return
            if name == SEARCH_NATIVE_SCAFFOLDS:
                self._absorb_scaffolds(content)
            elif name == LIST_APPLICABLE_ENZYMES:
                self._absorb_enzymes(content)
            return

    def _absorb_scaffolds(self, content: dict[str, Any]) -> None:
        results = content.get("results") or []
        if not results:
            self._current_smiles = None
            return
        preferred = next(
            (row for row in results if row.get("bigg_id") == self._start),
            results[0],
        )
        self._start = preferred["bigg_id"]
        self._current_smiles = preferred["smiles"]

    def _absorb_enzymes(self, content: dict[str, Any]) -> None:
        results = [
            row
            for row in (content.get("results") or [])
            if row.get("thermodynamic_estimate_covered")
        ]
        if not results:
            self._scored = True  # nothing applies; move on to scoring and submit
            return
        # Greedy: the most exergonic step that grows the molecule.
        results.sort(key=lambda row: (row.get("delta_g_kj_mol", 0.0), row.get("rxn_id", "")))
        chosen = results[0]
        self._steps.append(
            {"rxn_id": chosen["rxn_id"], "product_smiles": chosen["product_smiles"]}
        )
        self._current_smiles = chosen["product_smiles"]
        if len(self._steps) >= self.max_steps:
            self._scored = False  # allow one scoring call before submitting


def _call(index: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": f"stub_{index}_{name}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, sort_keys=True)},
    }


def _first_user_payload(messages: list[dict[str, Any]]) -> dict[str, Any]:
    for message in messages:
        if message.get("role") == "user":
            try:
                payload = json.loads(message.get("content") or "{}")
            except json.JSONDecodeError:
                return {}
            return payload if isinstance(payload, dict) else {}
    return {}
