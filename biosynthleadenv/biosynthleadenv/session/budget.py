"""Budget accounting.

The verifier owns the step budget: it is read from the frozen task record, is never
agent-settable, and is never read back from agent input.  A malformed call consumes
budget, except that the first ``session.free_malformed_retries`` per episode return a
schema error without decrementing.  Malformed counts are tracked separately from budget
consumption so an artifact can tell "spent its calls" from "could not form a call".
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

TERMINATION_SUBMITTED = "submitted"
TERMINATION_BUDGET_EXHAUSTED = "budget_exhausted"
TERMINATION_TIMEOUT = "timeout"
TERMINATION_ERROR = "error"


@dataclass(frozen=True)
class Budget:
    """Immutable budget state; every transition returns a new instance."""

    max_calls: int
    free_malformed_retries: int
    calls_used: int = 0
    malformed_calls: int = 0
    free_retries_used: int = 0
    terminated: bool = False
    termination_reason: str | None = None

    @classmethod
    def from_manifest(cls, manifest: Any) -> Budget:
        settings = manifest["session"]
        return cls(
            max_calls=int(settings["max_tool_calls"]),
            free_malformed_retries=int(settings["free_malformed_retries"]),
        )

    @property
    def remaining(self) -> int:
        return max(0, self.max_calls - self.calls_used)

    @property
    def exhausted(self) -> bool:
        return self.remaining <= 0

    def spend(self, count: int = 1) -> Budget:
        """Consume ``count`` calls."""
        return replace(self, calls_used=min(self.max_calls, self.calls_used + count))

    def record_malformed(self) -> tuple[Budget, bool]:
        """Record a malformed call.  Returns ``(new_budget, was_free)``."""
        if self.free_retries_used < self.free_malformed_retries:
            return (
                replace(
                    self,
                    malformed_calls=self.malformed_calls + 1,
                    free_retries_used=self.free_retries_used + 1,
                ),
                True,
            )
        return (
            replace(
                self,
                malformed_calls=self.malformed_calls + 1,
                calls_used=min(self.max_calls, self.calls_used + 1),
            ),
            False,
        )

    def terminate(self, reason: str) -> Budget:
        """Mark the episode terminated."""
        if self.terminated:
            return self
        return replace(self, terminated=True, termination_reason=reason)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_calls": self.max_calls,
            "calls_used": self.calls_used,
            "remaining": self.remaining,
            "malformed_calls": self.malformed_calls,
            "free_retries_used": self.free_retries_used,
            "free_malformed_retries": self.free_malformed_retries,
            "terminated": self.terminated,
            "termination_reason": self.termination_reason,
        }
