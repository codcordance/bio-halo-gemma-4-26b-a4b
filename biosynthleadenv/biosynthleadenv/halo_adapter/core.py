"""The adapter core: everything the Halo integration does, with no Halo import.

The Halo environment subclass is a thin shim over this object.  Keeping the logic here
means the third equivalence path can be tested on a machine with no Halo installed, and
that the adapter cannot drift from the server: both drive the same
:class:`~biosynthleadenv.session.session.Session` and the same verifier.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from biosynthleadenv.env import Environment
from biosynthleadenv.session.protocol import ToolCall
from biosynthleadenv.session.session import Session
from biosynthleadenv.tasks.records import TaskRecord
from biosynthleadenv.tools.schemas import TOOLS, ToolSpec

# Halo grades an episode in [0, 1]; the environment's own reward is already bounded in
# [0, 1] by construction, so the mapping is the identity.  Recorded explicitly so a
# future reward-range change cannot silently rescale Halo's objective.
GRADE_RANGE = (0.0, 1.0)


@dataclass
class AdapterCore:
    """Session bookkeeping and tool dispatch for the Halo integration."""

    environment: Environment
    split: str = "val"
    sessions: dict[str, Session] = field(default_factory=dict)

    # ------------------------------------------------------------------- lifecycle
    def reset(self, task_id: str, *, episode_id: str | None = None) -> dict[str, Any]:
        """Start an episode and return the Turn-0 observation.

        The task id is looked up across every split: which file a task lives in is an
        implementation detail, and Halo hands over an id, not a location.  ``split`` is
        used only for the dataset listing.
        """
        task = self.environment.task(task_id)
        session = self.environment.make_session(task)
        key = episode_id or session.session_id
        self.sessions[key] = session
        return {
            "episode_id": key,
            "task_id": task.task_id,
            "observation": session.observation(),
        }

    def session(self, episode_id: str) -> Session:
        session = self.sessions.get(episode_id)
        if session is None:
            raise KeyError(f"unknown episode {episode_id!r}")
        return session

    def release(self, episode_id: str) -> dict[str, Any] | None:
        """Free an episode's resources and return its summary."""
        session = self.sessions.pop(episode_id, None)
        if session is None:
            return None
        return session.summary()

    # ------------------------------------------------------------------- stepping
    def step(
        self,
        episode_id: str,
        tool_calls: list[dict[str, Any]],
        *,
        assistant_text: str | None = None,
    ) -> dict[str, Any]:
        """Execute one assistant turn.  Returns a Halo-shaped step outcome."""
        session = self.session(episode_id)
        calls = [
            ToolCall.from_openai(payload, index) for index, payload in enumerate(tool_calls)
        ]
        outcome = session.handle_turn(calls, assistant_text=assistant_text)
        done = outcome.terminated or session.terminated
        payload: dict[str, Any] = {
            "messages": outcome.messages(),
            "results": [result.to_dict() for result in outcome.results],
            # Terminal-only reward: no auxiliary tool or reasoning rewards anywhere.
            "reward": 0.0,
            "done": done,
            "truncated": False,
            "info": {
                "budget": session.budget.to_dict(),
                "task_id": session.task.task_id,
            },
        }
        if done:
            report = session.finalize()
            payload["info"]["summary"] = session.summary()
            payload["info"]["gates"] = report.gates
            payload["info"]["invalid"] = report.infrastructure_failure
            if report.infrastructure_failure:
                payload["info"]["invalid_reason"] = str(report.reason)
        return payload

    def grade(self, episode_id: str) -> dict[str, Any]:
        """The episode grade plus the shaping terms Halo logs."""
        session = self.session(episode_id)
        report = session.finalize()
        objective = float(report.reward)
        low, high = GRADE_RANGE
        if not low <= objective <= high:  # pragma: no cover - reward is bounded by design
            raise ValueError(f"reward {objective} outside the gradeable range {GRADE_RANGE}")
        return {
            "objective": objective,
            "shaping": self.shaping(session),
            "metrics": self.metrics(session),
            "invalid": report.infrastructure_failure,
            "invalid_reason": (
                str(report.reason) if report.infrastructure_failure and report.reason else None
            ),
        }

    # -------------------------------------------------------------------- logging
    @staticmethod
    def shaping(session: Session) -> dict[str, float]:
        """Episode-level shaping terms.

        These are *logging* components, not reward: the environment's reward source is
        terminal only.  They are declared so Halo can surface them as ``reward/<name>``
        without them entering the objective.
        """
        report = session.finalize()
        return {
            "metabolic_gate": 1.0 if report.metabolic_pass else 0.0,
            "pharmacology_gate": 1.0 if report.pharmacology_pass else 0.0,
            "therapeutic_success": 1.0 if report.therapeutic_success else 0.0,
        }

    @staticmethod
    def metrics(session: Session) -> dict[str, float]:
        """Per-rollout metrics for Halo's logger."""
        report = session.finalize()
        objective = report.objective
        raw = objective.get("raw") or {}
        metrics = {
            "reward": float(report.reward),
            "calls_used": float(session.budget.calls_used),
            "malformed_calls": float(session.budget.malformed_calls),
            "budget_remaining": float(session.budget.remaining),
            "six_check_pass": 1.0 if all(report.gates.values()) else 0.0,
            "therapeutic_success": 1.0 if report.therapeutic_success else 0.0,
        }
        for index in range(1, 7):
            metrics[f"check{index}"] = 1.0 if report.gates.get(f"check{index}") else 0.0
        if raw.get("demand_flux") is not None:
            metrics["demand_flux"] = float(raw["demand_flux"])
        if raw.get("selectivity_margin") is not None:
            metrics["selectivity_margin"] = float(raw["selectivity_margin"])
        return metrics

    # ---------------------------------------------------------------------- tools
    @staticmethod
    def tool_specs() -> tuple[ToolSpec, ...]:
        """The same tool table the server advertises."""
        return TOOLS

    def task_ids(self) -> list[str]:
        """Task ids in the adapter's split, for Halo's dataset interface."""
        return [task.task_id for task in self.environment.tasks(self.split)]

    def dataset_rows(self) -> list[dict[str, Any]]:
        """Rows for Halo's dataset interface: ids and public context only.

        No hidden reference answer is required at the interface, and none is provided:
        ``answer`` carries the task id so a trainer that wants a non-empty answer field
        gets one without any private data crossing the boundary.
        """
        rows: list[dict[str, Any]] = []
        for task in self.environment.tasks(self.split):
            rows.append(
                {
                    "task_id": task.task_id,
                    "prompt": task.public.objective,
                    "answer": task.task_id,
                    "context": task.public.to_dict(),
                }
            )
        return rows

    def public_context(self, task: TaskRecord) -> dict[str, Any]:
        """The public view, routed through the one projection that exists."""
        from biosynthleadenv.tasks.records import public_view

        return public_view(task)
