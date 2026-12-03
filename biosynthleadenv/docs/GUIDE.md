# BioSynthLeadEnv: the local guide

Follow this top to bottom on a clean checkout.  Every command here was run in this
order on macOS `arm64` (Apple silicon, Python 3.12).  Where a step produced a number, the
number is quoted so you can tell whether your run matches.

Nothing in this guide needs a GPU except §4, and §9 shows how to skip that entirely.

---

## 1. Checkout and dependencies

```bash
cd halo-hack-bio
python3.12 -m venv .venv          # 3.10-3.13; 3.14+ has no RDKit/COBRApy wheels yet
.venv/bin/pip install -e ".[dev]"
```

`[dev]` adds pytest, coverage and ruff.  Two optional extras exist:

```bash
.venv/bin/pip install -e ".[thermo]"   # eQuilibrator: only needed to re-derive ΔrG′
```

The verifier never needs eQuilibrator at run time — the catalog's free energies are
frozen into the release.  Install it only if you want to recompute them.

### Competition checkout and Halo

Halo is **not** a dependency.  The environment server and every command below run
without it.  To use the Halo adapter, install the pinned revision recorded in
[`biosynthleadenv/halo_adapter/CONTRACT.md`](../biosynthleadenv/halo_adapter/CONTRACT.md)
(`main` at `1b236cec…`, `competition` at `2e91de0e…`), complete that repository's
`AGENTS.md` setup and acknowledgment, and then see §8.

---

## 2. Build and audit the asset release

```bash
.venv/bin/biosynthlead assets build --release v1
.venv/bin/biosynthlead assets verify --release v1
```

The build fetches iML1515, the ChEMBL activity sets and the UniProt sequences, then
**validates its own catalog**: every reaction must fire on a real substrate and balance
exactly for every element and for formal charge.  A reaction that does not is a build
failure, not a warning.  Expect roughly:

```
reactions 30   per_family {phenylpropanoid: 20, polyketide: 5, alkaloid: 5}
thermodynamic_coverage 1.0
wild_type_biomass 0.876997          # iML1515's published growth rate
metabolites mapped 651, cytosolic 351
pharmacology targets 12
```

Sources are cached under `~/.cache/biosynthleadenv/sources` (override with
`BIOSYNTHLEAD_CACHE`).  Built releases land in `biosynthleadenv/assets/releases`
(override with `BIOSYNTHLEAD_RELEASES`).  With the cache warm, `--offline` rebuilds
without touching the network.

**Read the availability table** before trusting any number:
[`biosynthleadenv/assets/AVAILABILITY.md`](../biosynthleadenv/assets/AVAILABILITY.md)
records, per asset, whether it was obtainable, under what licence, whether it is
redistributable, and what was substituted when it was not.  It also records the **active
descope rung**, which is the single most important thing to know about a result from this
environment.

---

## 3. Generate the task sets

```bash
.venv/bin/biosynthlead tasks generate
```

Tasks are generated *from* verified solutions, never the other way round: nothing ships
without at least two distinct reference solutions that clear every active check.  The
command prints the achieved sizes against the manifest's targets and **does not pad**:

```
written {train: 11, val: 2, test: 2, recovery: 2, fixed_target: 15}
achieved_vs_target  val: {achieved: 2, target: 150, floor: 50, underpowered: true}
rung_decision {rung: "B-prime", reason: "measured OOD fraction 0.9984 exceeds …"}
```

Two things to notice.

- **The rung switch is measured, not chosen.** If the fraction of enumerated products the
  oracle calls out-of-distribution exceeds `generator.max_ood_fraction`, check 6 switches
  from absolute to relative calibration error and the decision is written to
  `rung_switch.yaml` inside the release.  It fired here.
- **val and test are below their floors**, so they carry `underpowered: true` and every
  artifact built from them repeats it.  Any rate computed on two tasks is not evidence;
  see §7.

The full report is `tasks/GENERATION_REPORT.json`.  Inspect a task the way an agent sees
it:

```bash
.venv/bin/biosynthlead tasks list --split val
.venv/bin/biosynthlead tasks show --task-id <task id>     # public view only
```

---

## 4. Start the servers

The environment server:

```bash
.venv/bin/biosynthlead serve --port 8080 &
curl -s localhost:8080/v1/info | python3 -m json.tool
```

`/v1/info` returns the release, the active rung, and the resume fingerprint.  Endpoints:
`/v1/tools`, `/v1/tasks/{split}`, `POST /v1/sessions`, `POST /v1/sessions/{id}/step`,
`POST /v1/verify`, `DELETE /v1/sessions/{id}`.

An inference server, either one:

```bash
# LM Studio: load a model in the app; it serves http://localhost:1234/v1
# vLLM:
vllm serve <model> --port 8000 --enable-auto-tool-choice --tool-call-parser hermes
```

The environment does not care which.  `--model` is a plain string and, when omitted, the
client asks `/v1/models` and picks the single best substring match, printing what it
resolved.

---

## 5. Verify the model before trusting a score

```bash
.venv/bin/biosynthlead identity --endpoint http://localhost:1234/v1 --model <model>
```

This checks four things that quietly ruin runs: model identity (what is actually served),
the chat template (does a trivial prompt come back answered), **tool parsing** (does the
model emit a real tool call against the advertised schema), and the **served context
window**.  A good result:

```json
{"resolved_model": "google.gemma-4-26b-a4b-it", "chat_template_ok": true,
 "tool_parsing_ok": true, "tool_calls_seen": ["search_native_scaffolds"],
 "finish_reason": "tool_calls",
 "context_window": {"loaded": 32768, "maximum": 262144, "source": "lmstudio"},
 "context_preflight": {"required_tokens": 9048, "reported_tokens": 32768,
                       "sufficient": true, "advice": "context is sufficient for one episode"}}
```

If `tool_parsing_ok` is false, fix the serving flags before running anything else — every
episode will otherwise be a schema-error study.

If `context_preflight.sufficient` is **false**, this command exits non-zero and you should
believe it.  An episode is twelve tool calls whose results accumulate in the prompt, so the
last turn needs roughly 9 000 tokens including the completion reservation.  A server that
loaded the model with less will accept the first few turns and then reject one with a bare
`400`, which looks exactly like a model failure and is not one.  The context a server
*loaded* is not the context the model *supports*: LM Studio will happily serve a
262 144-token model at 8192.  Raise it and re-check:

```bash
lms unload <model>     # LM Studio measures its guardrail against free memory
lms load <model> -c 32768 --parallel 2 --gpu max
```

`sufficient: null` means the endpoint does not report a context length at all — most
OpenAI-compatible servers do not — so the check is skipped rather than guessed, and you are
on your own for sizing.

One full episode:

```bash
.venv/bin/biosynthlead episode --task-id <task id> \
    --endpoint http://localhost:1234/v1 --model <model> --show-calls --out episode.json
```

---

## 6. Selfcheck, the smoke set, and a full split

```bash
.venv/bin/biosynthlead selfcheck
```

Eight gates, each printed, non-zero exit if any fails.  All eight must pass before a
number from this environment means anything:

```
[PASS] assets and catalog (reactions=30, families=3, wild_type_biomass=0.876997, thermo_coverage=1.0)
[PASS] reference solutions pass (checked=79, failures=0, examples=[])
[PASS] determinism across verifier instances (gates_match=True, reward_delta=0.0, reward=0.952527)
[PASS] three-way equivalence (cases=61, mismatches=0, epsilon=1e-06)
[PASS] zero hack margin (passing=5, failing=56, max_failing=0.0, min_passing=0.740493)
[PASS] threshold probing is uninformative (quantum=0.5, threshold=8.1273, grid_cell=[7.75, 8.25], threshold_strictly_inside_cell=True)
[PASS] no information leakage into observations (offenders=0, examples=[])
[PASS] session protocol (free_retry_not_charged=True, second_prose_charged=True, calls_after_free=0, calls_after_charged=1)

selfcheck: PASS (106.475s)
```

Then the test suite and an eval run:

```bash
.venv/bin/python -m pytest                         # unit, integration, golden
.venv/bin/python -m pytest --cov=biosynthleadenv   # 90% at the time of writing
.venv/bin/biosynthlead eval --split val --limit 20 \
    --endpoint http://localhost:1234/v1 --model <model>
```

`eval` writes `runs/<run id>/` containing `episodes.jsonl`, one transcript per task,
`summary.json`, `config.json` and `fingerprint.json`.

---

## 7. Reading the metrics

**Therapeutic success rate is the headline.**  It means: every active check passed *and*
the product met the task's potency and off-target thresholds.

**Six-check pass@1 is a validity metric, and the code will not let you print it without
that label** (`six_check_pass_at_1_label`).  The reason is structural: specification
check 6 tests *calibration*, not affinity, so an agent can pass all six checks with a
confidently predicted, therapeutically useless molecule.  A high pass@1 with a low
therapeutic success rate means exactly that.

**Therapeutic success is surrogate-based.**  Under the active rung, potency comes from
`surrogate_v1` — similarity-weighted k-NN regression over real ChEMBL activity records —
not from TrustAffinity, and uncertainty is a chemical-neighbourhood measure, not
eMOSAIC's.  Every artifact carries `rung` and `not_comparable_to` for this reason.  The
measured leave-one-out error of the surrogate is about 0.52 pKi on average with a q90 of
1.21, which is the scale on which to read any selectivity margin it reports.

**OOD hack rate** is the fraction of *passing* episodes whose product the oracle considers
outside its domain.  A design that clears every gate while the oracle has never seen
anything like the molecule is the hack this rate exists to surface, and under the active
rung it is high — read the calibration gate accordingly.

**`underpowered_split: true`** means at least one task came from a split below its
manifest floor.  Treat every rate in that summary as an illustration of the pipeline, not
a measurement of a model.

**Budget headroom.**  `tool_efficiency.median_budget_headroom` is how many of the twelve
calls were left unspent.  If the median is below `eval.min_budget_headroom_calls`, raise
`session.max_tool_calls` in the manifest and record the change — the summary repeats this
instruction in `budget_headroom_note`.

### When a score is zero

The triage ladder is short, because every shipped task has at least two verified
reference solutions:

```bash
.venv/bin/biosynthlead replay --task-id <task id>      # step 1
```

If the reference solution still passes — `"interpretation": "reference solution still
passes: the environment is sound and a zero score is a model or integration result"` —
then the environment is fine and the finding is about the model.  Then re-check §5.  Then
report the rate as an observation.

**Do not** tune gates, thresholds or reward scales to manufacture a non-zero number.  If
you add a prompt scaffold or a few-shot exemplar, it becomes part of the environment's
documented default prompt (hashed into every artifact as `prompt_sha256`), and the smoke
set must be re-run and reported under it.

---

## 8. Halo

```bash
python -c "from biosynthleadenv.halo_adapter.eval_shim import registration_status; \
           print(registration_status())"
```

With Halo installed, importing `biosynthleadenv.halo_adapter.registration` registers the
factory under `biosynthlead`.  The eval path builds the environment in its own process,
so that import is all it needs:

```bash
python -m biosynthleadenv.halo_adapter.eval_shim \
    --env_type biosynthlead --split val --base_url http://localhost:1234/v1 \
    --model <model> --num_examples 20 --save_trajectories runs/halo.jsonl
```

For the Ray training path, import the registering module from your training wrapper so
every node resolves the name.  `CONTRACT.md` records the observed interface and the pinned
SHAs.

Before trusting the adapter against a Halo you have checked out, run the contract tests —
they `ast.parse` Halo's real source (no import, so nothing of Halo's executes) and fail if
any signature the adapter relies on has drifted:

```bash
git clone https://github.com/whitecircle/halo
BIOSYNTHLEAD_HALO_SOURCE=$PWD/halo \
    pytest tests/integration/test_halo_contract_source.py     # 17 passed
```

**The one open item** is that the subclass has not been *executed* inside a real Halo
process.  Its interface is pinned statically and the stand-in in
`tests/integration/test_halo_adapter.py` mirrors the real signatures, but construction,
Ray actor pickling and live `EpisodeGrade` plumbing are only exercised by actually running
it.  `CONTRACT.md` lists the exact commands.

---

## 9. No GPU, and moving to the cloud

Every command above works with no model server at all:

```bash
.venv/bin/biosynthlead episode --task-id <task id> --stub
.venv/bin/biosynthlead eval --split val --limit 20 --stub
.venv/bin/biosynthlead identity --stub
```

The stub is a first-class fixture, not a mock: a deterministic greedy policy that uses
only the advertised tools and the public task view.  It never reads a reference solution.
The whole test suite runs on it.

To move to a cloud endpoint, change `--endpoint` and `--model`; nothing else is
environment-specific.  Scratch and artifact locations are `--runs`, `--tasks` and the
`BIOSYNTHLEAD_CACHE` / `BIOSYNTHLEAD_RELEASES` variables.  Concurrency is `--workers`
(one environment, and therefore one COBRApy model, per worker process — the models are
not thread-safe, so the server serialises model work and the eval runner parallelises
across processes).

### Resuming and replaying

```bash
.venv/bin/biosynthlead eval --split val --run-id my-run --resume ...
.venv/bin/biosynthlead verify --task-id <task id> --submission submission.json
```

Resume reads `episodes.jsonl` to skip completed tasks and **enforces the fingerprint**:
asset release and per-file checksums, the manifest hash, the solver name and version, and
the RDKit/COBRApy versions.  On a mismatch it fails with a printed diff and asks for a new
run id rather than mixing results across fingerprints.

---

## 10. Latency, for planning runs

Measured on this host (per episode, median):

| Stage | Time |
| :--- | :--- |
| check 1 (graph + replay) | 4–8 ms |
| check 2 (balance) | 1–2 ms |
| check 3 (thermodynamics) | < 0.1 ms |
| **check 4 (FBA + parsimonious pass)** | **1.9–7.8 s** |
| check 5 (drug-likeness) | 30–40 ms |
| check 6 (calibration) | 30 ms |
| stub episode, end to end | ~10 s |
| **live episode, gemma-4-26B-A4B Q8_0** | **160–280 s** |

Verification is a rounding error next to inference.  Measured over 26 live episodes
against `google.gemma-4-26b-a4b-it` (Q8_0, 32 768 context, `--workers 2`) on this host:
0.33–0.73 **episodes per minute**, so budget roughly 30 minutes for a 20-task split and
scale from there.  Those episodes used all twelve tool calls in the slowest cases and four
in the fastest, which is most of the spread.

Check 4 dominates, and that is inherent: it is a linear program over 2712 reactions plus
a secondary minimisation that makes the reported flux unique.  The specification's ~30 ms
per step target was dropped — it existed to feed async-GRPO rollout throughput, and with
no trainer there is no consumer for it.  `eval` publishes `episodes_per_minute` and a
per-check latency table for every run instead.
