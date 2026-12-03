"""The Halo subclass, exercised against a stand-in built from Halo's real source.

Halo cannot be imported in this environment, so these tests inject a module tree whose
signatures are copied from Halo's own source at the pinned SHA — ``NativeToolUseEnvironment``
with its ``tool_registry`` constructor, the *static* ``_init_trajectory`` that merges
``extra_info`` into ``trajectory.info``, ``_step_single(trajectory, action: str, context)``
reading ``context["tool_calls"]``, handlers called as ``execute(**arguments)`` with the
trajectory bound in a context variable, ``_release_episode(episode_id: int)``, and the
``completed`` / ``episode_invalid`` info keys.

Reading the source is what the plan requires ("do not design against the documentation
alone"), and it changed the adapter: the documented sketch would have parsed tool calls
out of ``action``, which is the assistant's text and never contains them.  What these
tests cannot do is run inside a real Halo process; that remains the open item in
``CONTRACT.md``.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import sys
import types
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import pytest

from tests.conftest import TASKS_DIR, requires_release, requires_tasks

pytestmark = [requires_release, requires_tasks]

COMPLETED_KEY = "completed"
CONTEXT_KEY = "context"
EPISODE_INVALID_KEY = "episode_invalid"
EPISODE_INVALID_REASON_KEY = "episode_invalid_reason"

_ACTIVE: contextvars.ContextVar[Any] = contextvars.ContextVar("active_trajectory", default=None)


# ----------------------------------------------- the stand-in, copied from the source
@dataclass
class FakeTrajectory:
    messages: list[dict[str, Any]] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)
    truncated: bool = False

    def add_message(self, message: dict[str, Any]) -> None:
        self.messages.append(message)


class FakeStepOutcome(NamedTuple):
    trajectory: Any
    reward: float
    done: bool
    truncated: bool
    info: dict[str, Any]


@dataclass
class FakeEpisodeGrade:
    objective: float


@dataclass
class FakeToolParameter:
    name: str
    type: str | None
    description: str
    required: bool = True


@dataclass
class FakeNativeTool:
    name: str
    description: str
    parameters: list[FakeToolParameter] = field(default_factory=list)
    handler: Any = None

    def execute(self, **kwargs: Any) -> str:
        return self.handler(**kwargs)


class FakeNativeToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, FakeNativeTool] = {}

    def register(self, tool: FakeNativeTool) -> FakeNativeToolRegistry:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool {tool.name}")
        self._tools[tool.name] = tool
        return self

    def get(self, name: str) -> FakeNativeTool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def to_openai_tools(self) -> list[dict[str, Any]]:
        return [{"type": "function", "function": {"name": name}} for name in self.names()]


class FakeEnvironmentBase:
    """The parts of ``EnvironmentBase`` the adapter touches."""

    DEFAULT_MAX_TURNS: int = 10
    requires_answer: bool = False
    SHAPING_COMPONENTS: tuple[str, ...] = ()

    def __init__(self, max_turns: int | None = None, requires_answer: bool | None = None, **kwargs):
        # Halo raises on any unbound keyword, because the registry forwards the whole
        # env_config and an unknown key is a typo.
        if kwargs:
            raise TypeError(f"unbound keyword arguments: {sorted(kwargs)}")
        self.max_turns = self.DEFAULT_MAX_TURNS if max_turns is None else max_turns
        if requires_answer is not None:
            self.requires_answer = requires_answer
        self._trajectories: dict[int, FakeTrajectory] = {}
        self._next_episode_id = 0

    @staticmethod
    def _init_trajectory(prompt, context=None, system_prompt=None, extra_info=None):
        trajectory = FakeTrajectory()
        context = context or {}
        if system_prompt:
            trajectory.add_message({"role": "system", "content": system_prompt})
        if isinstance(prompt, str):
            trajectory.add_message({"role": "user", "content": prompt})
        trajectory.info.update({CONTEXT_KEY: context, COMPLETED_KEY: False})
        if extra_info:
            trajectory.info.update(extra_info)
        return trajectory

    def _episode_shaping(self, trajectory) -> dict[str, float]:
        return {}

    def rollout_metrics(self, trajectory) -> dict[str, float]:
        return {}

    def _release_episode(self, episode_id: int) -> None:
        """Optional hook; subclasses override."""

    # --- the driver, reduced to what a test needs ---
    def reset(self, prompts, contexts):
        trajectories = []
        for prompt, context in zip(prompts, contexts, strict=True):
            trajectory = self._reset_single(prompt, context)
            episode_id = self._next_episode_id
            self._next_episode_id += 1
            # Halo stamps its own integer id *after* _reset_single returns.
            trajectory.info["episode_id"] = episode_id
            self._trajectories[episode_id] = trajectory
            trajectories.append(trajectory)
        return trajectories, None

    def cleanup(self) -> None:
        for episode_id in list(self._trajectories):
            self._release_episode(episode_id)
        self._trajectories.clear()


class FakeNativeToolUseEnvironment(FakeEnvironmentBase):
    """``NativeToolUseEnvironment``: it owns ``_step_single`` and the handler dispatch."""

    def __init__(
        self,
        tool_registry: FakeNativeToolRegistry,
        system_prompt: str | None = None,
        max_tool_calls_per_turn: int = 5,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.registry = tool_registry
        self.system_prompt = system_prompt
        self.max_tool_calls_per_turn = max_tool_calls_per_turn

    def get_tools_schema(self) -> list[dict[str, Any]]:
        return self.registry.to_openai_tools()

    def _reset_single(self, prompt, context=None):
        return self._init_trajectory(prompt, context, system_prompt=self.system_prompt)

    @staticmethod
    def active_trajectory():
        return _ACTIVE.get()

    @contextlib.contextmanager
    def _episode_binding(self, trajectory):
        token = _ACTIVE.set(trajectory)
        try:
            yield
        finally:
            _ACTIVE.reset(token)

    def _step_single(self, trajectory, action: str, context=None):
        """Reads the turn's tool calls from the **step context**, not from ``action``."""
        ctx = context or {}
        calls = ctx.get("tool_calls", [])
        results: list[str] = []
        with self._episode_binding(trajectory):
            for call in calls[: self.max_tool_calls_per_turn]:
                function = call.get("function", {})
                tool = self.registry.get(function.get("name"))
                arguments = function.get("arguments") or {}
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                results.append(
                    tool.execute(**arguments) if tool else json.dumps({"error": "unknown_tool"})
                )
        done = bool(trajectory.info.get(COMPLETED_KEY))
        return FakeStepOutcome(
            trajectory=trajectory,
            reward=0.0,
            done=done,
            truncated=False,
            info={"results": results, "step_tool_calls": len(results)},
        )

    def step(self, trajectories, actions, contexts):
        return [
            self._step_single(t, a, c)
            for t, a, c in zip(trajectories, actions, contexts, strict=True)
        ]


REGISTERED: dict[str, Any] = {}


def fake_register_environment(name: str, factory: Any) -> None:
    REGISTERED[name] = factory


def _install_fake_halo() -> list[str]:
    added: list[str] = []

    def module(name: str, **attributes: Any) -> None:
        created = types.ModuleType(name)
        for key, value in attributes.items():
            setattr(created, key, value)
        sys.modules[name] = created
        added.append(name)

    module("halo")
    module("halo.environments")
    module("halo.environments.environment_base", EnvironmentBase=FakeEnvironmentBase)
    module("halo.environments.episodes")
    module(
        "halo.environments.episodes.episode_keys",
        COMPLETED_KEY=COMPLETED_KEY,
        CONTEXT_KEY=CONTEXT_KEY,
        EPISODE_INVALID_KEY=EPISODE_INVALID_KEY,
        EPISODE_INVALID_REASON_KEY=EPISODE_INVALID_REASON_KEY,
    )
    module("halo.environments.episodes.episode_scoring", EpisodeGrade=FakeEpisodeGrade)
    module("halo.environments.episodes.messages", StepOutcome=FakeStepOutcome)
    module("halo.environments.protocols")
    module(
        "halo.environments.protocols.native_tool_use",
        NativeToolUseEnvironment=FakeNativeToolUseEnvironment,
    )
    module("halo.environments.registry", register_environment=fake_register_environment)
    module("halo.environments.tools")
    module(
        "halo.environments.tools.definitions",
        NativeTool=FakeNativeTool,
        NativeToolRegistry=FakeNativeToolRegistry,
        ToolParameter=FakeToolParameter,
    )
    return added


@pytest.fixture
def halo_stub(monkeypatch):
    from biosynthleadenv.halo_adapter import environment as environment_module
    from biosynthleadenv.halo_adapter import registration as registration_module

    added = _install_fake_halo()
    environment_module.build_environment_class.cache_clear()
    monkeypatch.setattr(registration_module, "_registered", False, raising=False)
    REGISTERED.clear()
    try:
        yield environment_module
    finally:
        for name in reversed(added):
            sys.modules.pop(name, None)
        environment_module.build_environment_class.cache_clear()
        REGISTERED.clear()


@pytest.fixture
def halo_environment(halo_stub):
    return halo_stub.make_environment(release="v1", tasks_dir=str(TASKS_DIR), split="val")


def _submit_call(reference) -> dict[str, Any]:
    return {
        "id": "t1",
        "function": {
            "name": "emit_biosynthetic_lead",
            "arguments": {
                "starting_bigg_id": reference.starting_bigg_id,
                "pathway": [{"rxn_id": r} for r in reference.rxn_ids],
                "final_smiles": reference.final_smiles,
            },
        },
    }


# ------------------------------------------------------------------------- tests
def test_the_subclass_declares_the_contract_attributes(halo_environment):
    assert halo_environment.requires_answer is False
    assert halo_environment.DEFAULT_MAX_TURNS >= 12
    assert set(halo_environment.SHAPING_COMPONENTS) == {
        "metabolic_gate",
        "pharmacology_gate",
        "therapeutic_success",
    }
    # Halo refuses a class that defines `_compute_reward`.
    assert not hasattr(halo_environment, "_compute_reward")
    # The protocol owns _step_single; overriding it would never see the tool calls.
    assert "_step_single" not in type(halo_environment).__dict__


def test_an_unbound_constructor_keyword_is_refused(halo_stub):
    with pytest.raises(TypeError):
        halo_stub.make_environment(
            release="v1", tasks_dir=str(TASKS_DIR), split="val", not_a_knob=1
        )


def test_verify_backend_passes_when_tasks_and_assets_are_present(halo_environment):
    halo_environment.verify_backend()


def test_the_tool_registry_advertises_the_shared_table(halo_environment):
    from biosynthleadenv.tools.schemas import tool_names

    assert set(halo_environment.registry.names()) == set(tool_names())
    search = halo_environment.registry.get("search_native_scaffolds")
    assert [p.name for p in search.parameters] == ["query", "min_mw", "max_mw", "limit"]
    assert search.parameters[0].required is True
    assert search.parameters[0].type == "string"


def test_reset_binds_a_session_without_colliding_with_halos_episode_id(
    halo_environment, design_task
):
    trajectories, _ = halo_environment.reset(
        [design_task.public.objective], [{"task_id": design_task.task_id}]
    )
    info = trajectories[0].info
    assert info["biosynthlead_task_id"] == design_task.task_id
    assert info["biosynthlead_observation"]["task"]["task_id"] == design_task.task_id
    # Halo owns `episode_id`; the adapter's handle lives under its own key.
    assert isinstance(info["episode_id"], int)
    assert info["biosynthlead_session"] != info["episode_id"]
    assert info[COMPLETED_KEY] is False


def test_a_tool_call_runs_through_the_protocols_dispatch(halo_environment, design_task):
    trajectories, _ = halo_environment.reset(
        [design_task.public.objective], [{"task_id": design_task.task_id}]
    )
    outcome = halo_environment.step(
        trajectories,
        ["looking for a scaffold"],
        [
            {
                "tool_calls": [
                    {
                        "id": "a",
                        "function": {
                            "name": "search_native_scaffolds",
                            "arguments": {"query": "tyr", "limit": 3},
                        },
                    }
                ]
            }
        ],
    )[0]
    assert outcome.done is False
    assert outcome.reward == 0.0
    payload = json.loads(outcome.info["results"][0])
    assert payload["results"]
    assert payload["budget_remaining"] == 11


def test_a_terminal_submission_completes_the_episode_and_grades_it(
    halo_environment, design_task
):
    trajectories, _ = halo_environment.reset(
        [design_task.public.objective], [{"task_id": design_task.task_id}]
    )
    trajectory = trajectories[0]
    reference = design_task.private.reference_solutions[0]

    outcome = halo_environment.step(
        [trajectory], ["submitting"], [{"tool_calls": [_submit_call(reference)]}]
    )[0]
    # The episode ends from inside the tool, which is how a native-tool env completes.
    assert trajectory.info[COMPLETED_KEY] is True
    assert outcome.done is True
    assert outcome.reward == 0.0, "reward arrives through the grade, not the step"
    assert json.loads(trajectory.info["final_response"])["accepted"] is True

    grade = halo_environment._grade_episode(trajectory)
    assert isinstance(grade, FakeEpisodeGrade)
    assert 0.0 < grade.objective <= 1.0

    shaping = halo_environment._episode_shaping(trajectory)
    assert shaping["metabolic_gate"] == 1.0
    metrics = halo_environment.rollout_metrics(trajectory)
    assert metrics["reward"] == pytest.approx(grade.objective)
    assert metrics["check1"] == 1.0


def test_cleanup_releases_by_integer_episode_id(halo_environment, design_task):
    trajectories, _ = halo_environment.reset(
        [design_task.public.objective], [{"task_id": design_task.task_id}]
    )
    trajectory = trajectories[0]
    session_key = trajectory.info["biosynthlead_session"]
    # Grading is what teaches the adapter the integer id, as it would in a real rollout.
    halo_environment._grade_episode(trajectory)
    assert session_key in halo_environment.core.sessions

    halo_environment.cleanup()
    assert session_key not in halo_environment.core.sessions


def test_a_handler_called_outside_an_episode_says_so_rather_than_crashing(halo_environment):
    handler = halo_environment.registry.get("search_native_scaffolds").handler
    payload = json.loads(handler(query="tyr"))
    assert payload["error"] == "no_active_episode"


def test_a_grade_without_a_session_is_zero_rather_than_an_exception(halo_environment):
    orphan = FakeTrajectory(info={"biosynthlead_session": "nope"})
    assert halo_environment._grade_episode(orphan).objective == 0.0
    assert halo_environment._episode_shaping(orphan) == {}
    assert halo_environment.rollout_metrics(orphan) == {}


def test_a_missing_task_id_is_refused_with_an_explanation(halo_environment):
    with pytest.raises(ValueError) as error:
        halo_environment._reset_single(None, None)
    assert "task_id" in str(error.value)


def test_the_task_id_can_arrive_as_the_answer_field(halo_environment, design_task):
    trajectory = halo_environment._reset_single("prompt", {"answer": design_task.task_id})
    assert trajectory.info["biosynthlead_task_id"] == design_task.task_id


def test_registration_exposes_a_factory_that_forwards_the_whole_config(halo_stub):
    from biosynthleadenv.halo_adapter.registration import environment_factory, register

    name = register(force=True)
    assert name in REGISTERED
    built = REGISTERED[name]({"release": "v1", "tasks_dir": str(TASKS_DIR), "split": "val"})
    assert built.core.task_ids()

    with pytest.raises(TypeError):
        environment_factory({"not_a_parameter": 1})


def test_the_eval_shim_reports_its_registration_state():
    from biosynthleadenv.halo_adapter.eval_shim import main, registration_status

    status = registration_status()
    assert status["environment_name"] == "biosynthlead"
    assert status["eval_entry_point"].endswith("eval_env")
    if not status["registered"]:
        assert main([]) == 2
