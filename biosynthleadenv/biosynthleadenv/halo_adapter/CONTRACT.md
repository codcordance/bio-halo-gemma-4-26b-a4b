# The Halo contract this adapter was written against

Plan section 2.2 requires pinning one Halo revision and inspecting **both** contracts —
custom-environment registration and the evaluation path — and recording which interface
was observed at which SHA.  Here it is.

## Pinned revisions

| What | Value |
| :--- | :--- |
| Repository | `https://github.com/whitecircle/halo` (public) |
| `main` SHA | `1b236cecf20b8fa344f87911bf5f3092aafd2013` |
| `competition` SHA | `2e91de0e3aab1387d608845ecc3ec119c7924775` |
| Observed on | 2026-12-02 |
| Source read | `agent-docs/training-methods/async-grpo/environments/custom.md` on `main`, plus `AGENTS.md` on `competition` |

**Halo is not installed in this environment**, but its source *was* read directly: the
repository is public, so `halo/environments/` was sparse-cloned and inspected at the SHA
above.  That mattered — the documented sketch and the real interface differ in ways that
would have left the adapter non-functional (see **Corrections** below).  The adapter is
written against the source and structured so Halo's absence is explicit rather than
hidden:

- All behaviour lives in `core.py` (`AdapterCore`) and imports nothing from Halo.  The
  three-way equivalence test drives that object, so the adapter's scoring is tested here.
- `environment.py` builds the `EnvironmentBase` subclass **inside a function**, so
  importing the package never fails without Halo; asking for the class raises
  `HaloUnavailable` with the install instruction.
- `registration.py` auto-registers on import when Halo is present and reports `False`
  when it is not.

The cloned source was read, never executed: downloaded code is untrusted, and importing
Halo would run its module-level code. The test stand-in's signatures are copied from that
source instead.

## Corrections the source forced on the adapter

Each of these was wrong in the version written from the documentation alone, and each is
now fixed and covered by `tests/integration/test_halo_adapter.py`.

| What the docs implied | What the source says | Consequence |
| :--- | :--- | :--- |
| Subclass `EnvironmentBase` and implement `_step_single` | `NativeToolUseEnvironment` (`protocols/native_tool_use.py:42`) **already implements** `_step_single`, reading the turn's calls from `ctx["tool_calls"]` and dispatching them to the registry | An environment that overrides `_step_single` to parse tool calls out of `action` never sees them: `action` is the assistant's **text** (`environment_base.py:235`, `action: str`) |
| Handlers are called as `handler(record_id=...)` | `tool.execute(**bound)` — the tool's own arguments as keywords, no id; the episode arrives via `active_trajectory()`, a context variable bound in `_episode_binding` | A handler keyed on `record_id` would get a `TypeError` on every call |
| `_init_trajectory(prompt, context, extra_info=...)` on the instance, with an `extra_info` attribute | A **static** method taking `(prompt, context, system_prompt, extra_info)` that merges `extra_info` into `trajectory.**info**` | Reading `trajectory.extra_info` finds nothing |
| The adapter may keep its handle in `info["episode_id"]` | Halo assigns its own **integer** `info["episode_id"]` in `_register_episode`, *after* `_reset_single` returns | The adapter's handle was silently overwritten; it now lives under `biosynthlead_session` |
| `_release_episode(trajectory)` | `_release_episode(self, episode_id: int)` (`environment_base.py:364`) | The release hook was unpacking an int as a trajectory |
| Episodes end by returning `done` from `_step_single` | A tool ends one by setting `info[COMPLETED_KEY]` and `info["final_response"]`; `_final_answer` reads exactly that | The terminal submission now completes the episode from inside the handler, which is the protocol's own mechanism |

### These are now machine-checked, not just transcribed

`tests/integration/test_halo_contract_source.py` `ast.parse`s the genuine
`environment_base.py`, `native_tool_use.py` and `episode_scoring.py` and asserts each row
of the table above.  Parsing is not executing, so it needs no permission to run, and it
closes the one risk a hand-written stand-in cannot: that the stand-in and the adapter agree
with each other while both disagree with Halo.

```bash
git clone https://github.com/whitecircle/halo
BIOSYNTHLEAD_HALO_SOURCE=$PWD/halo pytest tests/integration/test_halo_contract_source.py
# 17 passed  (12 skip without a checkout; the 5 that check this package always run)
```

It confirmed all six corrections at the pinned SHA and turned up a **seventh** detail that
reading alone had missed:

| What I assumed | What the source says | Why the adapter survives it |
| :--- | :--- | :--- |
| The subclass may declare its own `SHAPING_COMPONENTS` freely | `NativeToolUseEnvironment` itself declares `("tool_shaping",)` (`native_tool_use.py:43`), and this adapter **overrides** that name | Declared names are collected over `cls.__mro__` (`episode_scoring.py:130`), not read off the leaf class, so `tool_shaping` stays declared and the protocol's own shaping component is still legal. Had it been a leaf-class read, construction would have failed. A test now pins the MRO union. |

Two further details the source settles: `EnvironmentBase.__init__` raises `TypeError` on
any unbound keyword (so the subclass consumes `release`/`tasks_dir`/`split` itself and
forwards nothing else), and `max_tool_calls_per_turn` defaults to **5** — a per-turn cap
that sits underneath this environment's own twelve-call episode budget.

**Open item, stated plainly:** the subclass has not been executed against a real Halo
process.  Per the plan's Day-6 slip rule ("Halo adapter blocked by contract mismatch →
ship the server plus two-way equivalence, mark the adapter as the single open item"), the
server plus the adapter-core equivalence path is what is validated here.

### Why it is still open, after the disk was freed (2026-12-03)

The first time this was attempted, two things blocked it: the volume had 288 MB free, and
the permission layer refused to run the cloned source.  On 2026-12-03 the disk constraint
disappeared (83 GB free), so the attempt was made again on a narrower plan than a full
install, which is impossible here regardless — `bitsandbytes` (CUDA-only build),
`causal-conv1d` and `flash-linear-attention` have no macOS wheels.

The narrower plan was sound, and worth recording because it is what a future session
should retry.  Tracing the import graph at the pinned SHA shows the two modules that
matter carry **no heavy dependencies**:

- `environment_base.py` imports only stdlib plus `halo.config_validation`,
  `halo.environments.*`, `halo.inference.response` and `halo.rewards.*`.
- `native_tool_use.py` adds only `halo.rewards.graders.matching`.

Neither pulls `torch`.  So `pip install --no-deps -e halo/`, followed by the handful of
light third-party packages the chain actually touches, should make
`NativeToolUseEnvironment` importable on CPU-only macOS.  `registry.py` is the one module
that needs more (`ray.cloudpickle`, plus the coding/SWE task environments), and `ray` does
publish arm64 macOS wheels.

That install was **refused by Claude Code's permission layer** —
`[Undermining Oversight]` — because it installs and executes third-party code that was
downloaded in-session.  The refusal is about the act of running the clone, so no
alternative mechanism gets around it: importing Halo's real classes is the whole point of
the exercise.  Reading the source is permitted and was done; executing it needs a decision
that is the user's, not mine.

### To close this item

You elected to run this step yourself (2026-12-03).  Here is the whole of it.

The dependency list below is **not** guesswork: it is every third-party import in the
transitive closure of `environment_base.py` + `native_tool_use.py`, found by grepping that
module set at the pinned SHA.  Halo declares 33 dependencies; this path needs three, and
`pydantic` is already a dependency of this project.

```bash
# Halo pins Python >=3.12,<3.13
python3.12 -m venv /tmp/halovenv
/tmp/halovenv/bin/pip install --no-deps -e /path/to/halo      # --no-deps is the point:
/tmp/halovenv/bin/pip install openai pydantic jinja2          # bitsandbytes/causal-conv1d/
/tmp/halovenv/bin/pip install -e /path/to/halo-hack-bio       # flash-linear-attention are
                                                              # CUDA-only, and unreachable
                                                              # from this import path anyway
/tmp/halovenv/bin/python - <<'PY'
from biosynthleadenv.halo_adapter.environment import build_environment_class, make_environment

cls = build_environment_class()           # resolves the real NativeToolUseEnvironment
print("class:", cls, cls.__mro__[1])

env = make_environment(release="v1", tasks_dir="tasks", split="val")
print("constructed:", type(env).__name__)
# Halo unions these over the MRO, so "tool_shaping" must appear alongside ours
print("shaping declared:", sorted({n for k in type(env).__mro__
                                   for n in getattr(k, "SHAPING_COMPONENTS", ())}))
env.verify_backend()
print("verify_backend: ok")
PY
```

**`make_environment(...)` is the step that matters**, not `build_environment_class()`.
Merely building the class resolves the base and proves the import graph; *constructing* an
instance is what runs `EnvironmentBase.__init__` and so fires both guards — the leftover
`**kwargs` `TypeError` and the `_compute_reward` `TypeError`.  If construction and
`verify_backend()` both return, the runtime residue of this open item is closed.

Two notes:

- Do **not** start with `registration.register()`.  It imports
  `halo.environments.registry`, which pulls `ray.cloudpickle` plus the built-in
  CodeContests/SWE/QA task environments and their own dependency tails.  Registration is
  needed for the training path, not to prove the subclass works; add `ray` and retry it
  afterwards if you want that too.
- Run the static contract tests first — they cost nothing and tell you immediately whether
  the checkout you have still matches the adapter:

  ```bash
  BIOSYNTHLEAD_HALO_SOURCE=/path/to/halo \
      pytest tests/integration/test_halo_contract_source.py
  ```

**What the static tests already cover, and what they cannot.**  Pinned: every signature,
parameter name and annotation in the table above; which methods exist on which class; the
MRO union of `SHAPING_COMPONENTS`; the existence of both construction-time guards
(`_compute_reward` and leftover `**kwargs`, `environment_base.py:99`,
`episode_scoring.py:113`); the shaping-name rules with the reserved words read from source;
and `EpisodeGrade`'s `ge=0, le=1` bound on `objective`.  Pinned on *this* package's side:
no `_step_single` override, no `_compute_reward`, the required hooks present,
`_release_episode(self, episode_id: int)`, and that `release`/`tasks_dir`/`split` are
keyword-only and never forwarded to `super().__init__`.

Not coverable without executing Halo: that `__init__` actually completes, that the factory
pickles into a Ray actor, and that a real `EpisodeGrade` traverses the reward pipeline.
That is the whole residue of this open item — much smaller than it was, but not empty.

## Registration contract (training path), as the source defines it

```python
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.registry import register_environment

class BioSynthLeadEnvironment(NativeToolUseEnvironment):
    DEFAULT_MAX_TURNS = 16
    requires_answer = False
    SHAPING_COMPONENTS = ("metabolic_gate", "pharmacology_gate", "therapeutic_success")

    def __init__(self, *, release="v1", tasks_dir="tasks", split="val", **kwargs):
        super().__init__(tool_registry=..., system_prompt=..., **kwargs)

    def _reset_single(self, prompt, context=None): ...      # -> super() + bind a session
    #  _step_single is NOT overridden: the protocol dispatches to the handlers
    def _grade_episode(self, trajectory, context=None): ... # -> EpisodeGrade(float)
    def _release_episode(self, episode_id: int): ...        # int, not a trajectory

register_environment("biosynthlead", lambda env_config: BioSynthLeadEnvironment(**env_config))
```

Observed rules the adapter obeys:

- `_step_single` returns `StepOutcome(trajectory=..., reward=..., done=..., truncated=..., info=...)`.
- `_grade_episode` returns `EpisodeGrade(<float>)`; the objective is the task grade in
  [0, 1].  The environment's reward is already bounded in (0, 1], so the mapping is the
  identity and `GRADE_RANGE` records that.
- **Reward source is terminal only.**  `_step_single` always returns `reward=0.0`.
- A class that defines `_compute_reward` is **refused at construction**, so the adapter
  does not define one.
- Episode-level shaping names must be declared in `SHAPING_COMPONENTS`; `objective` and
  `turn_shaping` are reserved.  Protocol-level shaping goes in
  `_episode_shaping(trajectory) -> dict`.
- Invalid episodes set `trajectory.info[EPISODE_INVALID_KEY] = True` with the cause under
  `EPISODE_INVALID_REASON_KEY` and grade 0.  The adapter marks infrastructure failures
  this way, which keeps them separate from scientific failure.
- Tools come from `halo/environments/tools/definitions`: `NativeTool(name, description,
  parameters=[ToolParameter(...)], handler=...)`, collected with
  `NativeToolRegistry().register(...)`.  Handlers are called as `handler(record_id=...)`.
  A refused call does not count against the tool budget; a handler that raises charges
  `tool_error_penalty`.  The adapter therefore never raises out of a handler — malformed
  calls come back as structured errors and the environment's own budget accounting
  decides what they cost.
- `verify_backend` is a launch-time check; the adapter asserts that task splits exist and
  that the oracle loads.
- `rollout_metrics(trajectory) -> dict[str, float]` is used for logging.
- `_release_episode` frees per-episode resources and is called by `cleanup` after every
  episode; the adapter drops its session there.

## Evaluation path (differs from training)

- The eval scripts build the environment **in their own process**, not in Ray actors, so
  a module the eval wrapper imports is enough.  `biosynthleadenv/halo_adapter/eval_shim.py`
  is that module.
- Observed command shape:

  ```
  python scripts/environments/inference/eval_env.py \
      --env_type biosynthlead --dataset <hf-id-or-dir> --split test \
      --base_url http://localhost:8000/v1 --model <served-model> \
      --num_examples 20 --save_trajectories /tmp/biosynthlead.jsonl
  ```

- `--env_type` resolves through the same factory registry, which is why the shim
  registers on import.
- For the Ray training path, the trainer sends the factory it finds to each actor; an
  actor's own registry holds only built-ins.  The documented fix is a wrapper script that
  imports the registering module and then calls `with_distributed_teardown(main)()` with
  `main` from `scripts.training.grpo.environmental`, launched under `torchrun`.
  Alternatively `DistributedAsyncEnvironmentalGRPOTrainer(..., environment_cls=...,
  environment_kwargs=...)` sends the class itself.
- The trainer refuses a dataset without `answer` when `requires_answer = True`.  This
  environment sets `requires_answer = False` and still provides `answer` (the task id) in
  `AdapterCore.dataset_rows`, so either expectation is satisfied without any private data
  crossing the interface.

## What passes through the dataset interface

Task identifiers and the **public** task context only — `AdapterCore.dataset_rows()`
routes every row through `public_view`, the single projection from a task to an
observation.  No hidden reference answer is required at the interface and none is
provided.
