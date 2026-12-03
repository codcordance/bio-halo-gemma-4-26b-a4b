"""The Halo environment subclass.

Written against Halo's **actual source** at the pinned revision, read directly rather
than taken from the documentation (plan section 2.2 is explicit about not designing
against the docs alone).  Doing that changed the design materially; the differences from
the documented sketch are recorded in ``CONTRACT.md`` and summarised here:

* The right base class is ``NativeToolUseEnvironment``, not ``EnvironmentBase``.  It
  already implements ``_step_single``, reading the turn's ``tool_calls`` from the **step
  context** and dispatching them to the registered handlers.  An environment that
  overrides ``_step_single`` to parse tool calls out of ``action`` would never see them:
  ``action`` is the assistant's **text**.
* A handler is called as ``tool.execute(**arguments)`` — the tool's own arguments as
  keyword arguments, with no episode identifier.  It reaches its episode through
  ``active_trajectory()``, a context variable the protocol binds around the call.
* ``_init_trajectory`` is a *static* method and merges ``extra_info`` into
  ``trajectory.info``; there is no separate ``extra_info`` attribute.
* Halo stamps its own integer ``trajectory.info["episode_id"]`` *after* ``_reset_single``
  returns, so this adapter keeps its session handle under a private key.
* ``_release_episode`` receives that **integer** episode id, not a trajectory.
* An episode ends from inside a tool by setting ``info[COMPLETED_KEY]`` and
  ``info["final_response"]`` — which is exactly what a terminal submission should do.
* ``EnvironmentBase.__init__`` raises ``TypeError`` on any unbound keyword, so this
  subclass consumes its own three and forwards the rest untouched.

Halo is **not** a dependency of this package.  The subclass is built inside
:func:`build_environment_class`, so importing this module never needs Halo; all of the
behaviour lives in :class:`~biosynthleadenv.halo_adapter.core.AdapterCore`, which is
importable and tested without it.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from biosynthleadenv.env import Environment
from biosynthleadenv.halo_adapter.core import AdapterCore
from biosynthleadenv.inference.rollout import DEFAULT_SYSTEM_PROMPT
from biosynthleadenv.tools.schemas import TERMINAL_TOOL

ENVIRONMENT_NAME = "biosynthlead"

# Twelve tool calls plus headroom for the free malformed retry and a nudged turn.
DEFAULT_MAX_TURNS = 16

# Halo owns ``info["episode_id"]`` (an int it assigns after reset), so the session handle
# lives under its own key.
SESSION_INFO_KEY = "biosynthlead_session"
TASK_INFO_KEY = "biosynthlead_task_id"
OBSERVATION_INFO_KEY = "biosynthlead_observation"

FINAL_RESPONSE_KEY = "final_response"
FALLBACK_COMPLETED_KEY = "completed"
FALLBACK_INVALID_KEY = "episode_invalid"
FALLBACK_INVALID_REASON_KEY = "episode_invalid_reason"


class HaloUnavailable(RuntimeError):
    """Raised when Halo is required but not importable."""


def _import_halo() -> dict[str, Any]:
    """Import the Halo symbols the adapter needs, or explain what is missing."""
    try:
        from halo.environments.episodes.episode_scoring import EpisodeGrade
        from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
        from halo.environments.tools.definitions import (
            NativeTool,
            NativeToolRegistry,
            ToolParameter,
        )
    except ImportError as exc:  # pragma: no cover - exercised only without Halo
        raise HaloUnavailable(
            "Halo is not importable, so the Halo environment class cannot be built. "
            "Install the pinned Halo revision (see halo_adapter/CONTRACT.md) or use the "
            "environment server, which needs no Halo. The adapter's logic is in "
            "biosynthleadenv.halo_adapter.core.AdapterCore and is testable without it. "
            f"Underlying import error: {exc}"
        ) from exc

    symbols: dict[str, Any] = {
        "EpisodeGrade": EpisodeGrade,
        "NativeToolUseEnvironment": NativeToolUseEnvironment,
        "NativeTool": NativeTool,
        "NativeToolRegistry": NativeToolRegistry,
        "ToolParameter": ToolParameter,
        "COMPLETED_KEY": FALLBACK_COMPLETED_KEY,
        "EPISODE_INVALID_KEY": FALLBACK_INVALID_KEY,
        "EPISODE_INVALID_REASON_KEY": FALLBACK_INVALID_REASON_KEY,
    }
    try:  # the canonical home of the info keys; fall back to their literal values
        from halo.environments.episodes.episode_keys import (
            COMPLETED_KEY,
            EPISODE_INVALID_KEY,
            EPISODE_INVALID_REASON_KEY,
        )

        symbols.update(
            COMPLETED_KEY=COMPLETED_KEY,
            EPISODE_INVALID_KEY=EPISODE_INVALID_KEY,
            EPISODE_INVALID_REASON_KEY=EPISODE_INVALID_REASON_KEY,
        )
    except ImportError:  # pragma: no cover - only if Halo moves the keys
        pass
    return symbols


def build_tool_registry(core: AdapterCore, symbols: dict[str, Any]) -> Any:
    """Advertise the shared tool table through Halo's native-tool registry."""
    registry = symbols["NativeToolRegistry"]()
    for spec in core.tool_specs():
        registry.register(
            symbols["NativeTool"](
                name=spec.name,
                description=spec.description,
                parameters=[
                    symbols["ToolParameter"](
                        name=parameter.name,
                        type=parameter.type,
                        description=parameter.description,
                        required=parameter.required,
                    )
                    for parameter in spec.parameters
                ],
                handler=_make_handler(core, spec.name, symbols),
            )
        )
    return registry


def _make_handler(core: AdapterCore, tool_name: str, symbols: dict[str, Any]):
    """A Halo tool handler bound to one tool name.

    Halo calls this with the tool's own arguments as keyword arguments and binds the
    active trajectory in a context variable, which is how the handler finds its session.
    The return value is stringified by Halo, so the structured result is JSON.
    """
    environment_class = symbols["NativeToolUseEnvironment"]
    completed_key = symbols["COMPLETED_KEY"]

    def handler(**arguments: Any) -> str:
        trajectory = environment_class.active_trajectory()
        session_key = (
            trajectory.info.get(SESSION_INFO_KEY) if trajectory is not None else None
        )
        if not session_key:
            return json.dumps(
                {
                    "error": "no_active_episode",
                    "message": (
                        "this tool was called outside an episode binding, so there is no "
                        "session to score against"
                    ),
                }
            )

        outcome = core.step(
            session_key,
            [
                {
                    "id": f"{session_key}:{tool_name}",
                    "function": {"name": tool_name, "arguments": arguments},
                }
            ],
        )
        results = outcome["results"]
        content = results[0]["content"] if results else {"error": "no_result"}

        # A terminal submission ends the episode from inside the tool, which is how a
        # native-tool environment signals completion.
        if outcome["done"] and trajectory is not None:
            trajectory.info[completed_key] = True
            trajectory.info[FINAL_RESPONSE_KEY] = json.dumps(content, sort_keys=True)
            if outcome["info"].get("invalid"):
                trajectory.info[symbols["EPISODE_INVALID_KEY"]] = True
                trajectory.info[symbols["EPISODE_INVALID_REASON_KEY"]] = str(
                    outcome["info"].get("invalid_reason") or "infrastructure_failure"
                )
        return json.dumps(content, sort_keys=True, default=str)

    handler.__name__ = f"handle_{tool_name}"
    return handler


@lru_cache(maxsize=1)
def build_environment_class() -> type:
    """Define and return the Halo environment subclass."""
    symbols = _import_halo()
    base = symbols["NativeToolUseEnvironment"]
    episode_grade = symbols["EpisodeGrade"]

    class BioSynthLeadEnvironment(base):  # type: ignore[misc, valid-type]
        """BioSynthLeadEnv as a Halo native-tool-use environment.

        Terminal reward only: the protocol's own ``_step_single`` prices tool calls, and
        the whole task score arrives through ``_grade_episode``.  ``_compute_reward`` is
        deliberately not defined — Halo refuses a class that defines it.
        """

        DEFAULT_MAX_TURNS = DEFAULT_MAX_TURNS
        requires_answer = False
        SHAPING_COMPONENTS = ("metabolic_gate", "pharmacology_gate", "therapeutic_success")

        LENGTH_CUTOFF_NUDGE = (
            "Your previous turn was cut off. Emit one tool call with complete arguments."
        )
        EMPTY_TURN_NUDGE = (
            "Your previous turn contained no tool call. Every turn must call a tool; "
            "a turn of prose is counted as a malformed call."
        )
        TOOLLESS_LENGTH_CUTOFF_NUDGE = LENGTH_CUTOFF_NUDGE
        TOOLLESS_EMPTY_TURN_NUDGE = (
            "Your previous turn was empty. Answer with the design you have reached."
        )

        def __init__(
            self,
            *,
            release: str = "v1",
            tasks_dir: str = "tasks",
            split: str = "val",
            **kwargs: Any,
        ):
            core = AdapterCore(
                environment=Environment.load(release=release, tasks_dir=tasks_dir),
                split=split,
            )
            registry = build_tool_registry(core, symbols)
            kwargs.setdefault("system_prompt", DEFAULT_SYSTEM_PROMPT)
            # The environment's own budget is twelve calls across the episode; Halo's cap
            # is per turn, and the session truncates anything past its own budget anyway.
            kwargs.setdefault("max_tool_calls_per_turn", 5)
            super().__init__(tool_registry=registry, **kwargs)
            self._core = core
            self._sessions_by_episode: dict[int, str] = {}

        # ------------------------------------------------------------ properties
        @property
        def core(self) -> AdapterCore:
            """The shared adapter core — the same object the tests drive."""
            return self._core

        def verify_backend(self) -> None:
            """Launch-time check: assets, tasks and the oracle must all be present."""
            environment = self._core.environment
            if not environment.available_splits():
                raise RuntimeError(
                    f"no task splits found under {environment.tasks_dir}; run "
                    "`biosynthlead tasks generate` before training or evaluating"
                )
            # Touching the oracle forces the release's pharmacology payload to load, so a
            # broken release fails at launch rather than mid-rollout.
            if not environment.verifier.oracle.target_ids:
                raise RuntimeError("the release's pharmacology panel is empty")

        # ------------------------------------------------------------- lifecycle
        def _reset_single(self, prompt: Any, context: Any = None) -> Any:
            trajectory = super()._reset_single(prompt, context)
            task_id = _task_id_from(prompt, context)
            started = self._core.reset(task_id)
            trajectory.info[SESSION_INFO_KEY] = started["episode_id"]
            trajectory.info[TASK_INFO_KEY] = task_id
            trajectory.info[OBSERVATION_INFO_KEY] = started["observation"]
            trajectory.info["release"] = self._core.environment.release.release
            trajectory.info["rung"] = str(self._core.environment.manifest["rung"])
            return trajectory

        # `_step_single` is deliberately NOT overridden: NativeToolUseEnvironment reads
        # the turn's tool calls from the step context and dispatches them to the handlers
        # registered above, which is where this environment's work happens.

        def _grade_episode(self, trajectory: Any, context: Any = None) -> Any:
            session_key = self._remember(trajectory)
            if not session_key:
                return episode_grade(0.0)
            try:
                graded = self._core.grade(session_key)
            except KeyError:
                return episode_grade(0.0)
            if graded["invalid"]:
                trajectory.info[symbols["EPISODE_INVALID_KEY"]] = True
                trajectory.info[symbols["EPISODE_INVALID_REASON_KEY"]] = str(
                    graded["invalid_reason"] or "infrastructure_failure"
                )
            return episode_grade(float(graded["objective"]))

        def _episode_shaping(self, trajectory: Any) -> dict[str, float]:
            shaping = dict(super()._episode_shaping(trajectory) or {})
            session_key = self._remember(trajectory)
            if session_key:
                try:
                    shaping.update(self._core.shaping(self._core.session(session_key)))
                except KeyError:
                    pass
            return shaping

        def rollout_metrics(self, trajectory: Any) -> dict[str, float]:
            metrics = dict(super().rollout_metrics(trajectory) or {})
            session_key = self._remember(trajectory)
            if session_key:
                try:
                    metrics.update(self._core.metrics(self._core.session(session_key)))
                except KeyError:
                    pass
            return metrics

        def _release_episode(self, episode_id: int) -> None:
            """Halo passes the integer episode id, not the trajectory."""
            session_key = self._sessions_by_episode.pop(episode_id, None)
            if session_key is None:
                trajectory = getattr(self, "_trajectories", {}).get(episode_id)
                session_key = (
                    trajectory.info.get(SESSION_INFO_KEY) if trajectory is not None else None
                )
            if session_key:
                self._core.release(session_key)

        # ----------------------------------------------------------------- misc
        def _remember(self, trajectory: Any) -> str | None:
            """Map Halo's integer episode id onto this adapter's session handle."""
            info = getattr(trajectory, "info", None)
            if not isinstance(info, dict):
                return None
            session_key = info.get(SESSION_INFO_KEY)
            episode_id = info.get("episode_id")
            if session_key and isinstance(episode_id, int):
                self._sessions_by_episode[episode_id] = session_key
            return session_key

    return BioSynthLeadEnvironment


def make_environment(**kwargs: Any) -> Any:
    """Instantiate the Halo environment."""
    return build_environment_class()(**kwargs)


# ----------------------------------------------------------------------- helpers
def _task_id_from(prompt: Any, context: Any) -> str:
    """Find the task id in Halo's dataset row."""
    if isinstance(context, dict):
        for key in ("task_id", "answer", "id"):
            if context.get(key):
                return str(context[key])
    if isinstance(prompt, dict) and prompt.get("task_id"):
        return str(prompt["task_id"])
    if isinstance(prompt, str) and prompt.strip():
        return prompt.strip()
    raise ValueError(
        "cannot determine the task id for this episode; Halo's dataset rows must carry "
        "'task_id' (or 'answer') in the context"
    )


TERMINAL_TOOL_NAME = TERMINAL_TOOL
