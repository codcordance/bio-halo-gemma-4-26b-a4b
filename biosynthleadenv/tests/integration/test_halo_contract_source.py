"""The Halo contract, checked against Halo's **real source** by static parse.

Why this file exists
--------------------
`test_halo_adapter.py` drives the adapter through a *stand-in* whose signatures were
copied from Halo's source by hand.  That proves the adapter is self-consistent; it cannot
prove the stand-in still matches Halo.  If upstream renames a parameter, the stand-in and
the adapter would agree with each other and both be wrong.

So these tests read the genuine `environment_base.py`, `native_tool_use.py` and
`episode_scoring.py` and assert — with :mod:`ast`, never by importing — each fact the
adapter's design depends on.  Every one of the six corrections in
``halo_adapter/CONTRACT.md`` is pinned here, so a contract drift fails a test instead of
silently producing an environment that no longer works.

Parsing is deliberate: Halo is third-party code downloaded in-session, and importing it
would execute its module-level code.  ``ast.parse`` reads it as text.  **This is not a
substitute for running the adapter inside a real Halo process** — that remains the single
open item — but it removes the "did I transcribe the source correctly?" class of risk
entirely.

Point the tests at a checkout to run them::

    git clone https://github.com/whitecircle/halo
    BIOSYNTHLEAD_HALO_SOURCE=$PWD/halo pytest tests/integration/test_halo_contract_source.py

Without that they skip, except the last group, which checks *our* module and always runs.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

import pytest

PINNED_SHA = "1b236cecf20b8fa344f87911bf5f3092aafd2013"

ADAPTER_SOURCE = (
    Path(__file__).resolve().parents[2] / "biosynthleadenv" / "halo_adapter" / "environment.py"
)


# --------------------------------------------------------------------- locating the source
def _halo_root() -> Path | None:
    """A Halo checkout, from the environment variable or a few conventional places."""
    candidates = []
    configured = os.environ.get("BIOSYNTHLEAD_HALO_SOURCE")
    if configured:
        candidates.append(Path(configured))
    here = Path(__file__).resolve().parents[2]
    candidates += [here.parent / "halo", here / "halo", here / ".halo-source"]
    for candidate in candidates:
        if (candidate / "halo" / "environments" / "environment_base.py").is_file():
            return candidate
    return None


HALO_ROOT = _halo_root()

requires_halo_source = pytest.mark.skipif(
    HALO_ROOT is None,
    reason=(
        "no Halo checkout found; set BIOSYNTHLEAD_HALO_SOURCE to one "
        f"(contract was recorded at {PINNED_SHA})"
    ),
)


# ------------------------------------------------------------------------- tiny ast helpers
def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _class(tree: ast.Module, name: str) -> ast.ClassDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"class {name} not found")


def _methods(cls: ast.ClassDef) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    return {
        node.name: node
        for node in cls.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _annotation(fn: ast.FunctionDef | ast.AsyncFunctionDef, param: str) -> str | None:
    for arg in [*fn.args.args, *fn.args.kwonlyargs]:
        if arg.arg == param:
            return ast.unparse(arg.annotation) if arg.annotation else None
    raise AssertionError(f"{fn.name} has no parameter {param!r}")


def _param_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    return [a.arg for a in [*fn.args.args, *fn.args.kwonlyargs]]


def _env_base() -> ast.Module:
    assert HALO_ROOT is not None
    return _parse(HALO_ROOT / "halo" / "environments" / "environment_base.py")


def _native_tool_use() -> ast.Module:
    assert HALO_ROOT is not None
    return _parse(
        HALO_ROOT / "halo" / "environments" / "protocols" / "native_tool_use.py"
    )


# ========================================================= correction 1 and 2: _step_single
@requires_halo_source
def test_step_single_receives_text_not_tool_calls():
    """``action`` is the assistant's text, so tool calls cannot be parsed out of it.

    The first version of the adapter overrode ``_step_single`` and looked for tool calls
    in ``action``.  It would never have found one, and no tool would ever have run.
    """
    step = _methods(_class(_env_base(), "EnvironmentBase"))["_step_single"]
    assert _annotation(step, "action") == "str"
    assert _param_names(step) == ["self", "trajectory", "action", "context"]


@requires_halo_source
def test_the_protocol_already_implements_step_single_so_the_adapter_must_not():
    """``NativeToolUseEnvironment`` dispatches tool calls itself; overriding it breaks that."""
    assert "_step_single" in _methods(_class(_native_tool_use(), "NativeToolUseEnvironment"))


# ============================================ correction 3: handlers find their own episode
@requires_halo_source
def test_the_protocol_exposes_active_trajectory_for_handlers():
    """Handlers get the episode from a context variable, not a ``record_id`` keyword."""
    assert "active_trajectory" in _methods(
        _class(_native_tool_use(), "NativeToolUseEnvironment")
    )
    assert "_episode_binding" in _methods(
        _class(_native_tool_use(), "NativeToolUseEnvironment")
    )


# ====================================================== correction 4: _init_trajectory
@requires_halo_source
def test_init_trajectory_is_static_and_takes_a_system_prompt_and_extra_info():
    init = _methods(_class(_env_base(), "EnvironmentBase"))["_init_trajectory"]
    assert [ast.unparse(d) for d in init.decorator_list] == ["staticmethod"]
    assert _param_names(init) == ["prompt", "context", "system_prompt", "extra_info"]
    assert "self" not in _param_names(init)


# ================================================== correction 5: Halo owns "episode_id"
@requires_halo_source
def test_halo_assigns_its_own_integer_episode_id():
    """``_register_episode`` stamps the id *after* ``_reset_single`` returns.

    So the adapter cannot keep its own handle under ``info["episode_id"]``; it uses
    ``info["biosynthlead_session"]`` instead.
    """
    register = _methods(_class(_env_base(), "EnvironmentBase"))["_register_episode"]
    assert _annotation(register, "episode_id") == "int"
    assert "episode_id" in _param_names(register)


# ===================================================== correction 6: _release_episode
@requires_halo_source
def test_release_episode_receives_an_integer_id_not_a_trajectory():
    release = _methods(_class(_env_base(), "EnvironmentBase"))["_release_episode"]
    assert _annotation(release, "episode_id") == "int"
    assert _param_names(release) == ["self", "episode_id"]


# =============================================== the constructor the adapter forwards to
@requires_halo_source
def test_the_protocol_constructor_takes_the_keywords_the_adapter_passes():
    init = _methods(_class(_native_tool_use(), "NativeToolUseEnvironment"))["__init__"]
    names = _param_names(init)
    for expected in ("tool_registry", "system_prompt", "max_tool_calls_per_turn"):
        assert expected in names, expected


# ============================== the subtlety that makes the adapter's shaping names legal
@requires_halo_source
def test_shaping_components_are_unioned_across_the_mro():
    """The adapter declares its own ``SHAPING_COMPONENTS`` and must not hide the base's.

    ``NativeToolUseEnvironment`` declares ``("tool_shaping",)``, and the protocol emits a
    component by that name.  That is only safe because the declared set is collected over
    ``cls.__mro__`` rather than read off the leaf class — this test pins that, because if
    it ever became a leaf-class read, the adapter's override would make the protocol's own
    shaping component undeclared and construction would fail.
    """
    assert HALO_ROOT is not None
    scoring = HALO_ROOT / "halo" / "environments" / "episodes" / "episode_scoring.py"
    tree = _parse(scoring)
    mixin = _class(tree, "EpisodeScoringMixin")

    collectors = [
        node
        for node in ast.walk(mixin)
        if isinstance(node, ast.GeneratorExp | ast.ListComp | ast.SetComp)
        and "__mro__" in ast.unparse(node)
        and "SHAPING_COMPONENTS" in ast.unparse(node)
    ]
    assert collectors, "declared shaping names are no longer collected over the MRO"

    protocol = _class(_native_tool_use(), "NativeToolUseEnvironment")
    declared = [
        ast.literal_eval(node.value)
        for node in protocol.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "SHAPING_COMPONENTS" for t in node.targets)
    ]
    assert declared == [("tool_shaping",)]


# ================================ the construction-time guards, and that we satisfy them
@requires_halo_source
def test_defining_compute_reward_is_refused_so_our_absence_of_it_is_load_bearing():
    """`episode_scoring.py` raises on ``hasattr(type(self), "_compute_reward")``.

    Note it tests the *type*, so even inheriting one would trip it.  Paired with
    :func:`test_the_adapter_defines_no_compute_reward`, this makes the omission a checked
    requirement rather than a stylistic choice.
    """
    assert HALO_ROOT is not None
    scoring = (
        HALO_ROOT / "halo" / "environments" / "episodes" / "episode_scoring.py"
    ).read_text(encoding="utf-8")
    tree = ast.parse(scoring)
    guards = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and "_compute_reward" in ast.unparse(node.test)
        and any(
            isinstance(stmt, ast.Raise) and "TypeError" in ast.unparse(stmt)
            for stmt in node.body
        )
    ]
    assert guards, "Halo no longer refuses a class that defines _compute_reward"


@requires_halo_source
def test_unbound_constructor_options_are_refused():
    """``EnvironmentBase.__init__`` raises ``TypeError`` on leftover ``**kwargs``."""
    init = _methods(_class(_env_base(), "EnvironmentBase"))["__init__"]
    guards = [
        node
        for node in ast.walk(init)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "kwargs"
        and any(
            isinstance(stmt, ast.Raise) and "TypeError" in ast.unparse(stmt)
            for stmt in node.body
        )
    ]
    assert guards, "EnvironmentBase no longer rejects unbound environment options"


def test_the_adapter_consumes_its_own_options_and_forwards_none_of_them():
    """Because of the guard above, `release`/`tasks_dir`/`split` must not reach ``super()``.

    Always runs: this is a property of *our* source.
    """
    init = _methods(_adapter_class())["__init__"]
    own = {"release", "tasks_dir", "split"}
    assert own <= set(a.arg for a in init.args.kwonlyargs), "must be keyword-only own options"

    super_calls = [
        node
        for node in ast.walk(init)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "__init__"
        and "super()" in ast.unparse(node.func.value)
    ]
    assert super_calls, "the adapter must call super().__init__"
    for call in super_calls:
        forwarded = {kw.arg for kw in call.keywords if kw.arg}
        assert not (own & forwarded), f"forwarded own options to super(): {own & forwarded}"


@requires_halo_source
def test_our_shaping_names_are_legal_under_the_real_naming_rules():
    """`EpisodeGrade` rejects a shaping name that is empty, contains ``/`` or is reserved.

    The reserved words are read out of Halo's own source rather than hardcoded here, so
    renaming one upstream fails this test instead of passing it silently.
    """
    assert HALO_ROOT is not None
    scoring = _parse(HALO_ROOT / "halo" / "environments" / "episodes" / "episode_scoring.py")
    terms = _parse(HALO_ROOT / "halo" / "rewards" / "terms.py")

    reserved = set()
    for tree in (scoring, terms):
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in {
                        "_TURN_SHAPING_COMPONENT",
                        "OBJECTIVE_TERM_NAME",
                    }:
                        reserved.add(node.value.value)
    assert reserved == {"objective", "turn_shaping"}, reserved

    declared: tuple[str, ...] = ()
    for node in _adapter_class().body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "SHAPING_COMPONENTS" for t in node.targets
        ):
            declared = ast.literal_eval(node.value)
    assert declared, "the adapter declares no shaping components"
    for name in declared:
        assert isinstance(name, str) and name, name
        assert "/" not in name, name
        assert name not in reserved, name


@requires_halo_source
def test_episode_grade_bounds_the_objective_to_the_unit_interval():
    """`EpisodeGrade.objective` is validated ``ge=0, le=1``, which our reward respects.

    The environment's reward is 0.0 on failure and ``0.50 + 0.50*sigmoid(s)`` on a pass,
    so it lies in [0, 1) — inside the bound, with the identity mapping the adapter uses.
    """
    assert HALO_ROOT is not None
    scoring = _parse(HALO_ROOT / "halo" / "environments" / "episodes" / "episode_scoring.py")
    grade = _class(scoring, "EpisodeGrade")
    fields = [
        node.target.id
        for node in grade.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    ]
    assert fields[:2] == ["objective", "shaping"], fields

    post_init = _methods(grade)["__post_init__"]
    bound_calls = [
        ast.unparse(node)
        for node in ast.walk(post_init)
        if isinstance(node, ast.Call) and "require_finite" in ast.unparse(node.func)
    ]
    assert any("ge=0" in call and "le=1" in call for call in bound_calls), bound_calls


# ========================================= our side of the contract; always runs, no clone
def _adapter_class() -> ast.ClassDef:
    """The adapter's subclass, which is built inside a function so Halo stays optional."""
    return _class(_parse(ADAPTER_SOURCE), "BioSynthLeadEnvironment")


def test_the_adapter_does_not_override_step_single():
    """The whole point of correction 1: let the protocol dispatch the tool calls."""
    assert "_step_single" not in _methods(_adapter_class())


def test_the_adapter_defines_no_compute_reward():
    """A class defining ``_compute_reward`` is refused at construction."""
    assert "_compute_reward" not in _methods(_adapter_class())


def test_the_adapter_implements_the_hooks_it_is_supposed_to():
    methods = _methods(_adapter_class())
    for expected in ("_reset_single", "_grade_episode", "_release_episode"):
        assert expected in methods, expected


def test_the_adapters_release_episode_matches_the_base_signature():
    release = _methods(_adapter_class())["_release_episode"]
    assert _param_names(release) == ["self", "episode_id"]
    assert _annotation(release, "episode_id") == "int"
