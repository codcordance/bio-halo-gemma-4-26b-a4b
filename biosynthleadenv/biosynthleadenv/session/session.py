"""One episode: isolated state, budget accounting, tool dispatch and termination.

A session owns its own :class:`ToolContext`, budget and transcript.  Two sessions share
the release and the verifier (both read-only) but nothing mutable, which is what makes
concurrent episodes safe and session isolation testable.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from biosynthleadenv.assets.release import AssetRelease
from biosynthleadenv.session.budget import (
    TERMINATION_BUDGET_EXHAUSTED,
    TERMINATION_SUBMITTED,
    Budget,
)
from biosynthleadenv.session.protocol import (
    ERROR_AFTER_TERMINATION,
    ERROR_BUDGET_EXHAUSTED,
    ERROR_HANDLER_FAILED,
    ERROR_TOOL_REQUIRED,
    ERROR_UNKNOWN_TOOL,
    CallResult,
    ToolCall,
    TurnOutcome,
    prose_only_call,
    schema_error,
)
from biosynthleadenv.tasks.records import TaskRecord, public_view
from biosynthleadenv.tools.impl import HANDLERS, ToolContext, ToolError
from biosynthleadenv.tools.schemas import TERMINAL_TOOL, TOOLS_BY_NAME, openai_tools
from biosynthleadenv.verifier.engine import Verifier
from biosynthleadenv.verifier.types import Submission, VerifierReport


@dataclass
class Session:
    """A single episode against a single task."""

    task: TaskRecord
    release: AssetRelease
    manifest: Any
    verifier: Verifier
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    budget: Budget = field(init=False)
    transcript: list[dict[str, Any]] = field(default_factory=list)
    call_log: list[dict[str, Any]] = field(default_factory=list)
    report: VerifierReport | None = None
    started_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        self.budget = Budget.from_manifest(self.manifest)
        self.context = ToolContext(
            release=self.release,
            manifest=self.manifest,
            task=self.task,
            verifier=self.verifier,
        )

    # ------------------------------------------------------------------ observation
    def observation(self) -> dict[str, Any]:
        """The Turn-0 payload: the public task view plus the advertised tools."""
        return {
            "task": public_view(self.task),
            "tools": openai_tools(),
            "budget": self.budget.to_dict(),
            "catalog_size": len(self.release.reactions),
            "release": self.release.release,
        }

    @property
    def terminated(self) -> bool:
        return self.budget.terminated

    # --------------------------------------------------------------------- stepping
    def handle_turn(
        self,
        tool_calls: list[ToolCall],
        *,
        assistant_text: str | None = None,
    ) -> TurnOutcome:
        """Execute one assistant turn's calls, sequentially in emitted order."""
        outcome = TurnOutcome()
        if assistant_text is not None or tool_calls:
            self.transcript.append(
                {
                    "role": "assistant",
                    "content": assistant_text or "",
                    "tool_calls": [
                        {"id": call.call_id, "name": call.name, "arguments": call.arguments}
                        for call in tool_calls
                    ],
                }
            )

        if self.terminated:
            for call in tool_calls:
                outcome.results.append(
                    schema_error(
                        call,
                        "the episode has already terminated; no further calls are accepted",
                        counted=False,
                        code=ERROR_AFTER_TERMINATION,
                    )
                )
            outcome.terminated = True
            self._log(outcome)
            return outcome

        if not tool_calls:
            outcome.results.append(self._handle_prose_only())
            self._check_exhaustion(outcome)
            self._log(outcome)
            return outcome

        seen_terminal = False
        for index, call in enumerate(tool_calls):
            if seen_terminal:
                outcome.results.append(
                    schema_error(
                        call,
                        "a call was emitted after emit_biosynthetic_lead; the episode had "
                        "already ended",
                        counted=False,
                        code=ERROR_AFTER_TERMINATION,
                    )
                )
                continue
            if self.budget.exhausted:
                outcome.results.append(
                    schema_error(
                        call,
                        f"budget exhausted: {self.budget.max_calls} calls were available",
                        counted=False,
                        code=ERROR_BUDGET_EXHAUSTED,
                    )
                )
                continue

            result = self._dispatch(call, index)
            outcome.results.append(result)
            if result.terminal:
                seen_terminal = True
                outcome.terminated = True
                outcome.submission_payload = call.arguments

        self._check_exhaustion(outcome)
        self._log(outcome)
        return outcome

    def _handle_prose_only(self) -> CallResult:
        """A turn with no tool calls counts as malformed."""
        self.budget, was_free = self.budget.record_malformed()
        call = prose_only_call(self.budget.malformed_calls)
        message = (
            "this environment is driven by tool calls; a turn with no tool call is "
            "treated as a malformed call"
        )
        if was_free:
            message += " (free retry: no budget consumed)"
        return schema_error(call, message, counted=not was_free, code=ERROR_TOOL_REQUIRED)

    def _dispatch(self, call: ToolCall, index: int) -> CallResult:
        """Validate and run one call."""
        spec = TOOLS_BY_NAME.get(call.name)
        if spec is None:
            self.budget, was_free = self.budget.record_malformed()
            return schema_error(
                call,
                f"unknown tool {call.name!r}; available tools: "
                + ", ".join(sorted(TOOLS_BY_NAME)),
                counted=not was_free,
                code=ERROR_UNKNOWN_TOOL,
            )

        missing = [name for name in spec.required_names() if name not in call.arguments]
        if missing:
            self.budget, was_free = self.budget.record_malformed()
            return schema_error(
                call,
                f"{call.name} is missing required argument(s): {', '.join(missing)}",
                counted=not was_free,
            )

        if call.name == TERMINAL_TOOL:
            return self._submit(call)

        handler = HANDLERS.get(call.name)
        if handler is None:  # pragma: no cover - table and schema are built together
            self.budget, was_free = self.budget.record_malformed()
            return schema_error(
                call, f"no handler for {call.name}", counted=not was_free, code=ERROR_UNKNOWN_TOOL
            )

        self.budget = self.budget.spend()
        try:
            content = handler(self.context, call.arguments)
        except ToolError as exc:
            return schema_error(call, str(exc), counted=True)
        except Exception as exc:  # noqa: BLE001 - a handler crash must not kill the episode
            return CallResult(
                call_id=call.call_id,
                name=call.name,
                ok=False,
                error_code=ERROR_HANDLER_FAILED,
                content={
                    "error": ERROR_HANDLER_FAILED,
                    "message": f"{type(exc).__name__}: {exc}"[:300],
                },
            )
        content.setdefault("budget_remaining", self.budget.remaining)
        return CallResult(call_id=call.call_id, name=call.name, ok=True, content=content)

    def _submit(self, call: ToolCall) -> CallResult:
        """Run the terminal submission: verify, score, terminate."""
        self.budget = self.budget.spend()
        try:
            submission = Submission.from_dict(call.arguments)
        except ValueError as exc:
            return schema_error(call, f"malformed submission: {exc}", counted=True)

        self.report = self.verifier.verify(self.task, submission)
        self.budget = self.budget.terminate(TERMINATION_SUBMITTED)
        return CallResult(
            call_id=call.call_id,
            name=call.name,
            ok=True,
            terminal=True,
            content={
                "accepted": True,
                "reward": self.report.reward,
                "bucket": self.report.bucket,
                "gates": self.report.gates,
                "first_failure": (
                    self.report.first_failure.to_dict() if self.report.first_failure else None
                ),
                "therapeutic_success": self.report.therapeutic_success,
                "note": "episode terminated; no further calls are accepted",
            },
        )

    def _check_exhaustion(self, outcome: TurnOutcome) -> None:
        """Budget exhausted without a valid submission ends the episode at 0.00."""
        if self.terminated or not self.budget.exhausted:
            return
        self.budget = self.budget.terminate(TERMINATION_BUDGET_EXHAUSTED)
        outcome.terminated = True
        if self.report is None:
            self.report = self.verifier.verify(self.task, None)

    def finalize(self) -> VerifierReport:
        """Score an episode that ended without a submission."""
        if self.report is None:
            self.budget = self.budget.terminate(
                self.budget.termination_reason or TERMINATION_BUDGET_EXHAUSTED
            )
            self.report = self.verifier.verify(self.task, None)
        return self.report

    def _log(self, outcome: TurnOutcome) -> None:
        for result in outcome.results:
            self.call_log.append(result.to_dict())
        self.transcript.extend(outcome.messages())

    # ----------------------------------------------------------------------- summary
    def summary(self) -> dict[str, Any]:
        """Per-episode record: reward, gates, call accounting, termination reason."""
        report = self.finalize()
        return {
            "session_id": self.session_id,
            "task_id": self.task.task_id,
            "split": self.task.private.split,
            "reward": report.reward,
            "bucket": report.bucket,
            "gates": report.gates,
            "objective": report.objective,
            "therapeutic_success": report.therapeutic_success,
            "infrastructure_failure": report.infrastructure_failure,
            "reason": str(report.reason) if report.reason else None,
            "calls_used": self.budget.calls_used,
            "malformed_calls": self.budget.malformed_calls,
            "budget_remaining": self.budget.remaining,
            "termination_reason": self.budget.termination_reason,
            "underpowered_split": self.task.private.underpowered,
            "rung": report.rung,
            "release": report.release,
            "wall_clock_s": round(time.time() - self.started_at, 3),
            "timings_ms": report.timings_ms,
            "pass_at_1_label": "validity_metric_not_therapeutic_success",
        }
