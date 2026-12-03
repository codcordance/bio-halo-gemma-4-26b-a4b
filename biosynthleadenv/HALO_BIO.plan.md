# BioSynthLeadEnv: a RetroEnv-style verifiable environment for biosynthetic lead design

## Summary

Build **BioSynthLeadEnv**: an installable, servable, model-agnostic reinforcement-learning environment in which an agent co-designs a selective drug lead and the *E. coli* enzymatic pathway that produces it, verified deterministically on CPU. The environment follows RetroEnv's discipline — server-driven tool use, a standalone verifier, frozen checksummed assets, replayable artifacts — and registers with Halo so Halo can drive rollouts and evaluations against it.

**Deliverable: the environment.** When this plan is executed, the result is a package that installs, serves, advertises its tools, scores submissions identically across three call paths, ships frozen task sets with verified reference solutions, and has been driven end to end by `google/gemma-4-26b-a4b-it` through Halo.

**Definition of done** — all of the following pass on a clean checkout:

```bash
pip install -e ".[dev]"
biosynthlead assets build --release v1 && biosynthlead assets verify --release v1
pytest                                     # unit + integration, ≥80% coverage
biosynthlead selfcheck                     # six checks, determinism, equivalence, probes
biosynthlead serve --port 8080 &           # environment server
biosynthlead episode --task-id <val task> --endpoint http://localhost:8000/v1   # one full episode, scored
biosynthlead eval --split val --limit 20 --endpoint http://localhost:8000/v1    # 20-task smoke, artifacts written
```

The environment is the product. Scientific findings produced by running models against it are outputs of the environment, not deliverables of this plan.

### Explicitly out of scope

| Out of scope | Why |
| :--- | :--- |
| RL training runs | No trainer, no checkpoints, no GRPO. The environment is built to be trained against; training is a separate effort. |
| Ungated-vs-dual-gated ablation, OOD-hack-rate headline result | Both require trained checkpoints. |
| Competition submission, report, or writeup | Not an environment artifact. |
| Benchmark *findings* (BioSynthLead-Bench results, LIT-PCBA, transfer evals, MCTS baseline, Vina correlation study) | The environment ships the task sets, the eval runner, and the fixed-target mode that make these runnable. Running them and reporting numbers is downstream work. |
| Multi-model bake-off | The environment must be model-agnostic. One real model validates the integration; a stub endpoint validates everything else. |

Model references are `google/gemma-4-26b-a4b-it` throughout. No other model is named, required, or special-cased anywhere in the code.

**Window:** Dec 2–10, 2026. Dec 2–4 and Dec 7–10 are the seven working days; **Dec 5–6 is a weekend and is unscheduled slack**, not planned capacity.

---

## 1. Frozen design decisions

These are decided here so that implementation requires no further design. Every numeric value lives in the release manifest (§6), never in code.

| Decision | Choice |
| :--- | :--- |
| Deliverable | The environment. No training, no benchmark findings, no report. |
| Validation model | `google/gemma-4-26b-a4b-it`, used once to prove the integration works. |
| Solvability | Guaranteed by construction: tasks are *generated from* verified reference solutions (§7). No task ships without ≥2 distinct passing solutions. |
| Reward shape | Bucketed with a bounded continuous top tier. Margin of 0.40 above the highest failure tier, by construction (§9). |
| `s` normalization | All terms normalized to [0,1] before weighting; scales fit on a train-only calibration slice of reference solutions (§9). |
| Episode reward source | Terminal only. No auxiliary tool or reasoning rewards. |
| Step budget authority | The verifier, read from the frozen task record. Never agent-settable, never agent-visible as a tunable. |
| All gate thresholds | Verifier-authoritative from the frozen task record. Echoed in the agent's Turn-0 payload as information only; the verifier never reads them back from agent input. |
| Pharmacology response shaping | Quantized (§10). Raw values are verifier diagnostics, never agent-visible. |
| Malformed calls | Consume budget, with one free retry per episode. |
| Missing assets | Hard failure of production validation. Synthetic fixtures are confined to tests. |
| Dual-gate availability | Resolved by the descope ladder on Day 1 and recorded in the manifest (§2). |

---

## 2. Step 0: blocking prerequisites (Day 1, before implementation)

1. **Competition checkout setup and acknowledgment** per its [AGENTS.md](https://github.com/whitecircle/halo/blob/competition/AGENTS.md). No implementation code lands in that checkout until this is done.

2. **Pin one Halo revision and inspect both contracts.** Record `halo_git_sha` in the manifest. Read the actual source for *both*:
   - the custom-environment registration contract (documented for [async-GRPO environments](https://raw.githubusercontent.com/whitecircle/halo/main/agent-docs/training-methods/async-grpo/environments/custom.md)), and
   - the **evaluation** path, which may differ from the training-environment path.

   The adapter must satisfy whichever interface Halo's evaluation machinery actually calls. If the two differ, implement the registration contract and add a thin eval shim; record which interface was observed, at which SHA. Do not design against the documentation alone.

3. **Asset availability spike.** Resolve every dependency before the server exists and record results in `biosynthleadenv/assets/AVAILABILITY.md`:

   | Asset | Obtainable? | License | Redistributable? | Fallback |
   | :--- | :--- | :--- | :--- | :--- |
   | iML1515 + BiGG→SMILES | | | | |
   | RetroRules 2026 / Rhea reaction catalog | | | | |
   | eQuilibrator ΔrG′ | | | | |
   | TrustAffinity weights | | | | |
   | eMOSAIC index + calibration data | | | | |
   | ESMFold 650M embeddings | | | | |
   | ChEMBL/BindingDB pKi records (protein-pair seeds) | | | | |
   | AutoDock Vina + prepared receptors (optional) | | | | |

   **Redistributability is a required column.** Any asset that cannot be redistributed as a derived frozen release ships as a *build recipe plus SHA256 checksums* only: `assets build` fetches from the primary source and verifies against the checksum. Record the per-asset decision.

4. **Execute the descope ladder** and write the active rung into the manifest:
   - **Rung A — full dual gate.** All six checks.
   - **Rung B — substitute uncertainty estimator.** If TrustAffinity or eMOSAIC assets are unobtainable: name the substitute, state its limitations, and set `manifest.rung = "B"` so every artifact is self-labelling as not comparable to eMOSAIC results.
   - **Rung B′ — recalibrated OOD gate.** If eMOSAIC *is* obtainable but declares de-novo products out-of-distribution at a rate above `generator.max_ood_fraction` (measured on Day 4, §7.4), switch check 6 from absolute to relative calibration error and record the switch. This is the likely failure, not asset absence.
   - **Rung C — metabolic only.** Checks 1–4; `score_pharmacology` and checks 5–6 disabled; the environment ships in fixed-target mode only and declares the dual-gate thesis untested.

5. **Dependency check on both hosts.** Confirm COBRApy, RDKit, eQuilibrator and the LP solver have working macOS `arm64` wheels. If they do not, the macOS half of the schedule moves to the Linux host on **Day 1**, not Day 6.

6. **Serving hardware check.** Record the Linux host's GPU/VRAM, the serving precision for `google/gemma-4-26b-a4b-it` (BF16 vs. FP8), and the vLLM tool-call parser flags, so Day 6 bring-up does not stall on VRAM or parser mismatch.

---

## 3. Schedule (seven working days)

| Day | Date | Work |
| :--- | :--- | :--- |
| 1 | Wed Dec 2 | Step 0 gates. Repo skeleton, manifest schema, CI with coverage gate. |
| 2 | Thu Dec 3 | Asset release: host model, BiGG→SMILES, atom-balance-validated enzyme catalog, thermodynamic records + **coverage measurement**. Verifier tests-first for checks 1–4. |
| 3 | Fri Dec 4 | Checks 1–4 green. Export policy and stereo policy implemented and **measured**. Determinism tests passing. Pathway enumerator producing candidate solutions. |
| — | Dec 5–6 | *Weekend. Unscheduled slack.* |
| 4 | Mon Dec 7 | Pharmacology wired or rung descent. Checks 5–6. **eMOSAIC in-distribution rate measured.** Task generator assembles train/val/test/golden/recovery sets with reference solutions. Reward scales fit on train slice; **manifest frozen**. |
| 5 | Tue Dec 8 | Tools, session protocol, environment server. Fixture corpus generator (≥200 submissions). Hack-probe suite. Two-way equivalence (direct vs. server). |
| 6 | Wed Dec 9 | Halo adapter and registration. **Three-way equivalence.** vLLM bring-up for `google/gemma-4-26b-a4b-it`: model identity, chat template, tool parsing, one full episode, 20-task smoke, budget headroom measured. |
| 7 | Thu Dec 10 | Clean-environment reproduction on both hosts. Guide validated end to end by following it verbatim. Packaging, `selfcheck`, release manifest finalized. |

**Slip triggers with pre-committed responses** (no renegotiation required):

- **Enzyme catalog not atom-balance-validated by EOD Day 2** → cut the catalog to 50–100 reactions covering three scaffold families (phenylpropanoid, polyketide, alkaloid), publish the reduction in the manifest, and continue. A small fully-validated catalog is strictly better than a large unvalidated one.
- **Pharmacology assets unavailable at Day 4 start** → descend to Rung B or C immediately; do not spend Day 4 searching.
- **Halo adapter blocked by contract mismatch on Day 6** → ship the server plus two-way equivalence, mark the adapter as the single open item, and keep the Day 7 reproduction gate. The server is the environment; the adapter is integration.
- **Any day slips past Day 6** → Day 7 work is non-negotiable; the Vina hooks and fixed-target transfer loaders are the only droppable items.

---

## 4. Host split

- **macOS (local):** asset build and audit, verifier and all CPU tests, reward tests, enumerator, task generation, hack probes, environment server, Halo adapter unit/integration tests against a **stub inference endpoint**, documentation.
- **NVIDIA Linux:** vLLM serving, model identity / chat template / tool-parse verification, the live-model episode and 20-task smoke, Ray-actor registration check, clean-environment reproduction.

Nothing in the critical path may assume a single host. The stub endpoint is a first-class fixture: everything except live-model validation must pass with no GPU present.

---

## 5. Repository layout

The three-way equivalence test requires the verifier to be importable with no server or Halo in the dependency graph, so this layout is a correctness prerequisite.

```
biosynthleadenv/
  manifest/        # release manifest schema, loader, validation; no other module defines constants
  assets/          # build recipes, checksums, provenance, AVAILABILITY.md, release loader
  verifier/        # standalone: the six checks. No server, Halo, or tool imports.
    checks/        # check1_graph.py … check6_calibration.py
    replay.py      # independent reaction replay (connectivity, elements, charge)
    model_diff.py  # episode-vs-baseline COBRApy model diff
  reward/          # gates, normalized s, bounded reward; pure functions only
  generate/        # pathway enumerator, task assembly, split assignment, fixture corpus
  tools/           # the four discovery tools + terminal submission; response shaping
  session/         # protocol, budget accounting, termination, isolation
  server/          # RetroEnv-style environment server
  halo_adapter/    # native-tool environment registration + eval shim
  eval/            # suite runner, aggregation, artifact writing
  cli/             # biosynthlead entrypoints
tests/
  unit/ integration/ fixtures/ golden/
docs/
  GUIDE.md         # the validated local guide
```

Governing rules apply: tests first (RED → GREEN → refactor), ≥80% coverage, files 200–400 lines typical and 800 maximum, functions under 50 lines, no mutation of loaded release objects, **no hardcoded thresholds outside the release manifest**.

---

## 6. Release manifest

One file is the single source of truth for every constant. The loader validates it against a schema and returns a frozen object; mutation raises.

```yaml
release: v1
rung: A                          # A | B | B-prime | C
created: 2026-12-07

versions:                        # all recorded, all fingerprinted
  rdkit: ...
  cobrapy: ...
  equilibrator_api: ...
  lp_solver: {name: glpk, version: ...}
  halo_git_sha: ...
  code_git_sha: ...

checks:
  max_foreign_enzymes_default: 4
  min_pathway_length: 1          # zero-enzyme submissions fail check 1
  thermo:
    net_dg_max_kj_mol: 0.0       # strictly negative required
    per_step_uphill_max_kj_mol: 15.0
    require_covered_estimates: true
  fba:
    min_biomass_fraction: 0.50
    min_demand_flux_mmol_gdw_hr: 0.10
    demand_reaction_template: "DM_{target}_c"
    demand_upper_bound: 1000.0
    parsimonious_secondary: true
  druglikeness:
    mw_min: 150.0
    mw_max: 600.0
    qed_min: 0.30
    logp_min: -1.0
    logp_max: 5.0
    pains_alerts_allowed: 0
  calibration:
    max_emosaic_abs_err: 0.50          # Rung A
    max_emosaic_rel_err: 0.25          # Rung B-prime
    applies_to: [on_target, all_off_targets]

rounding:                        # applied BEFORE gate comparison
  flux_decimals: 6
  biomass_fraction_decimals: 6
  dg_decimals: 3
  pki_decimals: 4
  emosaic_decimals: 4

response_shaping:                # agent-visible quantization; independent of `rounding`
  pki_quantum: 0.5
  selectivity_quantum: 0.5
  mw_decimals: 1
  qed_decimals: 2
  logp_decimals: 1
  emosaic_bands: {tight: 0.25, moderate: 0.50}   # ≥0.50 → "wide"

session:
  max_tool_calls: 12
  free_malformed_retries: 1
  parallel_calls: sequential_in_emitted_order

reward:
  sel_lo: ...                    # fit Day 4 on train calibration slice
  sel_hi: ...
  flux_ref: ...
  n_min: 1
  w_sel: ...
  w_flux: ...
  w_enz: ...
  b: ...
  fit_source: train_reference_solutions
  fit_slice_sha256: ...

generator:
  max_depth: 4
  max_depth_override: 5
  enumeration_node_cap: 200000
  min_reference_solutions_per_task: 2
  target_pki_percentile: 60
  max_off_pki_percentile: 40
  scaffold_tanimoto_max: 0.40
  protein_identity_max: 0.30
  max_ood_fraction: 0.80         # above this → Rung B-prime
  target_sizes: {train: 1000, val: 150, test: 150}
  floors: {val: 50, test: 50, recovery: 20}

assets:
  files: [{path: ..., sha256: ..., source: ..., license: ..., redistributable: ...}]
```

---

## 7. Task generation and reference solutions

**This section is the structural fix to the environment's central risk.** The specification implies tasks are authored and then solved. Generating tasks that way gives no guarantee any solution exists — so a zero pass rate is uninterpretable, and the reward scales have no corpus to be fit on. Instead:

> **Tasks are generated from verified solutions, not solutions from tasks.**

### 7.1 Forward enumeration

```python
enumerate_pathways(precursors, catalog, max_depth, node_cap) -> Iterator[Pathway]
```

Breadth-first from native cytosolic precursors (`tyr__L_c`, `phe__L_c`, `chor_c`, and the rest of the mapped `_c` metabolite set), applying every frozen catalog reaction whose SMARTS matches the current molecule. Dedup the frontier by InChIKey first block. Stop at `node_cap`. Each emitted `Pathway` carries the ordered `(step, rxn_id, substrate_smiles, product_smiles)` list and its terminal product.

### 7.2 Filter order is cost-ordered, not check-numbered

Checks keep their specification numbering for reporting, but the generator applies them cheapest-first:

**1 (graph) → 2 (atom/charge balance) → 3 (thermodynamics) → 5 (drug-likeness) → 6 (calibration) → 4 (FBA).**

FBA is the most expensive by an order of magnitude and runs last, on a small surviving set.

### 7.3 Protein pairs

Seeded from a small explicit checked-in list, `generate/protein_seeds.yaml`: UniProt accession pairs with known ChEMBL/BindingDB pKi records and a homologous or safety off-target — the specification's COX-1/COX-2 (`P23219`/`P35354`) plus hERG and CYP anti-targets, and the seven LIT-PCBA targets if their assets resolve. ESMFold 650M embeddings are precomputed once per accession and cached in the release.

### 7.4 Threshold calibration from the candidate pool

For each protein pair, score every surviving enumerated product. Then:

- `target_pKi_min` = the `generator.target_pki_percentile` percentile of predicted on-target pKi over products that are in-distribution and pass checks 1–3 and 5–6.
- `max_pKi` (off-target) = the `generator.max_off_pki_percentile` percentile of predicted off-target pKi over the same pool.

Thresholds derived from the reachable pool are by construction neither circular nor unreachable. Deriving them from a *single* product would make the task a one-solution needle, so a task ships only if **≥ `min_reference_solutions_per_task` distinct reference solutions** clear both thresholds and all active checks — distinct meaning different products, or the same product by a different pathway.

**The eMOSAIC in-distribution rate falls out of this step for free.** Publish `ood_fraction` = fraction of enumerated products declared out-of-distribution. If it exceeds `generator.max_ood_fraction`, the generator automatically switches to **Rung B′** (relative calibration error) and records the switch in the manifest. This is the eMOSAIC analogue of the Day 2 thermodynamic-coverage measurement, and it fires before any task set is frozen.

### 7.5 Splits

Assign *tasks* to train/val/test so that neither a Bemis-Murcko scaffold (Morgan FP, Tanimoto ≤ `scaffold_tanimoto_max`) nor a protein cluster (MMseqs2 at ≤ `protein_identity_max` identity) crosses a split boundary. Greedy bin-packing over scaffold × protein-cluster groups.

- **MMseqs2 fallback:** if unavailable, cluster by UniProt family annotation and record the weaker method in the manifest.
- **Oracle-side leakage:** where TrustAffinity/eMOSAIC training provenance is available, audit val/test proteins and scaffolds against it and publish the overlap. Oracle leakage inflates pass rates by construction and is invisible to split-level auditing.
- Report **achieved** sizes against `generator.target_sizes`; never pad. Below `generator.floors`, the split is emitted with an `underpowered: true` flag that the eval runner propagates into every artifact.

### 7.6 Task record: structural public/private separation

```python
@dataclass(frozen=True)
class TaskRecord:
    task_id: str
    public: PublicTask      # exactly the specification's Turn-0 payload
    private: PrivateTask    # reference_solutions, split, max_foreign_enzymes,
                            # thresholds, scaffold/cluster ids, underpowered flag
```

`public_view(task) -> dict` is the *only* path from a task to an observation. A test asserts that no `PrivateTask` field name or value appears anywhere in the serialized public view, over the entire shipped task set. Reference solutions and benchmark labels never enter an observation.

### 7.7 Generated sets

| Set | Contents |
| :--- | :--- |
| `tasks_train.jsonl` | Enumerated tasks; a frozen calibration slice of these fits the reward scales. |
| `tasks_val.jsonl`, `tasks_test.jsonl` | Held out by scaffold and protein cluster. |
| `tasks_recovery.jsonl` | Known-hit recovery: products matching a real ChEMBL/BindingDB active by InChIKey first block, reachable in 2–5 steps. Tasks needing 5 steps carry `max_foreign_enzymes: 5` in `private`; the fraction needing the override is published, and tests exercise the override path. |
| `golden/` | Hand-curated correctness anchors (§12). |

---

## 8. The six checks

Standalone in `verifier/`, importable with no server or Halo present.

1. **Graph integrity.** `starting_bigg_id` exists in iML1515; every `rxn_id` exists in the frozen catalog; independent reaction replay reproduces `final_smiles`; `min_pathway_length <= len(pathway) <= max_foreign_enzymes` from the task record. Zero-enzyme native-metabolite submissions fail here with `0.00`.
2. **Atom and charge balance.** Exact counts for **all** elements present (not only C/H/N/O/P/S) plus formal charge, across reactants, products and cofactors, for every step. Cofactor stoichiometry comes from the frozen reaction record.
3. **Thermodynamics.** Covered estimates required; net ΔrG′ < 0; no step exceeding `per_step_uphill_max_kj_mol`. Missing estimates cannot pass.
4. **Whole-cell FBA viability.** LP status `optimal`, biomass ≥ `min_biomass_fraction` of the reproducible wild-type reference, demand flux ≥ `min_demand_flux_mmol_gdw_hr`.
5. **Drug-likeness.** Sanitizable SMILES, PAINS alerts ≤ `pains_alerts_allowed`, MW/QED/LogP within manifest bounds.
6. **Calibration gate.** Predicted absolute error below `max_emosaic_abs_err` (Rung A) or relative error below `max_emosaic_rel_err` (Rung B′), for the on-target **and every** off-target.

### Novel-product export policy (frozen)

Check 4 demands export flux, but a de-novo molecule has no transporter in iML1515 and adding one is exactly the artificial flux the design forbids.

- The verifier adds **exactly one** standardized intracellular demand reaction, `DM_<target>_c: <target>_c →`, bounds from the manifest.
- The FBA objective maximizes that demand subject to the biomass floor.
- **No exchange reaction is added or modified.** "No unintended exchange reactions" means: the episode model's exchange set equals the frozen wild-type exchange set **exactly**.
- `model_diff.py` diffs the episode model against the frozen baseline and asserts the difference is precisely the submitted heterologous steps plus that one demand reaction. Any other difference raises an **infrastructure failure**, not a science result.
- No free precursor supply, no artificial cofactor sources. The FBA and the thermodynamic accounting read cofactor stoichiometry from **one** source of truth — the frozen reaction record — so they cannot disagree. Net ΔG < 0 is otherwise trivially satisfiable by bolting on ATP hydrolysis.
- **Naming:** the manifest and all artifacts call this `demand_flux`, never `export_flux`, so no later reader mistakes it for an exchange flux.

### Stereochemistry policy (frozen, measured before it gates)

RDKit reaction SMARTS routinely fail to set or preserve stereocenters, so blanket stereo checking produces mass false failures.

- Connectivity is always compared by InChIKey first block.
- Full-stereo comparison applies **only** to catalog reactions carrying a curated `stereo_defined: true`.
- Elsewhere replay is stereo-insensitive; submitted stereocenters are recorded as diagnostics and do not gate.
- Day 3: measure the false-failure rate of stereo gating against the golden corpus and recovery candidates; enable per-reaction only where measured rate is acceptable. Publish the gated count.

### Thermodynamics coverage

Component-contribution methods fail on unseen groups, and strict rejection over de-novo chemistry can reject the large majority of chemically valid pathways. **Day 2: sample enumerated pathways, measure and publish the coverage rate.** If coverage makes enumeration unproductive, that is a Day 2 finding that changes `max_depth` or the catalog — not a Day 6 surprise.

### Determinism

- Pin the LP solver by name and exact version alongside RDKit, COBRApy and eQuilibrator.
- Max-demand objectives frequently have degenerate optima: apply **parsimonious secondary minimization** of total absolute flux so the reported flux is unique.
- **Round every continuous value to manifest precision *before* gate comparison**, so BLAS/LP differences between macOS `arm64` and Linux `x86_64` cannot flip a boolean. This is separate from, and applied independently of, the agent-visible response shaping in §10.
- Cache by release version and canonical input hash. Benchmark cold and warm latency and publish both. **The specification's ~30 ms target is dropped**: it existed to feed async-GRPO rollout throughput, and with no trainer there is no such demand. The replacement requirement is a published per-check latency table and the measured wall-clock for `eval --split val`.

---

## 9. Reward

Buckets, in strict order:

| Condition | Reward |
| :--- | :--- |
| Metabolic/physical failure (checks 1–4) or no submission | `0.00` |
| Metabolic pass, calibration/drug-likeness failure (checks 5–6) | `0.10` |
| Both gates pass | `0.50 + 0.50 · sigmoid(s)` → bounded in (0.50, 1.00) |
| Infrastructure failure | invalid / unscored, tracked separately from scientific failure |

This replaces the specification's `R = 1.0 + w₁·Sel + w₂·Yield − w₃·N`, which is unbounded below: a trajectory passing **both** gates with negative selectivity or a heavy enzyme penalty scores at or under the 0.10 failure tier, so a failing trajectory can outrank a passing one — directly violating the zero-hack-margin property the specification claims as its core discipline. The bounded form holds a 0.40 margin by construction.

### `s` must be normalized or the reward is binary

`s` combines pKi units, mmol/gDW/hr and an integer count. Unnormalized, `sigmoid(s)` saturates at 0 or 1 for nearly every passing trajectory.

```
s = w_sel · ŝ_sel  +  w_flux · ŝ_flux  −  w_enz · ŝ_enz  −  b

ŝ_sel  = clip((Sel − Sel_lo) / (Sel_hi − Sel_lo), 0, 1)     # Sel = pKi_on − max_j pKi_off_j
ŝ_flux = clip(demand_flux / flux_ref, 0, 1)
ŝ_enz  = (N − N_min) / (N_max − N_min)                       # N_min = 1; N_max from the task record
```

- All scales, the offset `b`, and all weights are frozen in the manifest.
- **Fit source: reference solutions on the train calibration slice** (§7.7) — available on Day 4 by construction, independent of any model's performance. Fit so that observed `s` on that slice spans roughly [−3, 3] with the interquartile range covering at least [−1, 1].
- Frozen **before** any val or test run. Tuning after seeing held-out results is overfitting and is recorded as such if it happens.
- `s` mirrors the specification's selectivity + flux − enzymes objective rather than gating on `target_pKi_min`; potency and off-target thresholds are enforced by the **therapeutic-success** metric (§11). Adding a potency term or hinge penalty later requires a new manifest version.
- Raw objective components are stored alongside the bounded reward in every artifact.

### Reward tests

- Strictly increasing in selectivity and demand flux within the unclipped range, non-decreasing everywhere, strictly decreasing in enzyme count.
- Bounded in (0.50, 1.00) for all passing inputs.
- Every passing reward exceeds every failing reward by the stated margin.
- The `s` distribution on the calibration slice is non-saturating: assert **spread**, not just range.

---

## 10. Tools and session protocol

Four discovery tools plus the terminal submission, advertised by the server and by the Halo adapter from **one** shared schema definition.

```python
search_native_scaffolds(query: str, min_mw: float = 0, max_mw: float = 1000, limit: int = 10)
  -> [{bigg_id, name, smiles, mw, native_flux_capacity}]

list_applicable_enzymes(substrate_smiles: str, reaction_class_filter: str | None, limit: int = 20)
  -> [{rxn_id, ec_number, enzyme_name, cofactors_in_bigg, cofactors_out_bigg,
       delta_g_kj_mol, product_smiles}]

score_pharmacology(smiles: str)
  -> {on_target:  {protein_id, pki_q, emosaic: {in_distribution, band}},
      off_targets: [{protein_id, pki_q, emosaic: {in_distribution, band}}],
      selectivity_margin_q: float,
      druglikeness: {mw, qed, logp, pains_alerts}}

check_pathway_physics(starting_bigg_id: str, steps: list[Step])
  -> {stoichiometry_valid, net_dg_kj_mol, max_step_dg_kj_mol,
      lp_status, biomass_fraction, demand_flux}

emit_biosynthetic_lead(starting_bigg_id: str, pathway: list[Step], final_smiles: str)
  -> terminal
```

### Response shaping defeats threshold-probing

`score_pharmacology` is the one tool an agent could use to gradient-walk up to the calibration boundary within its 12 calls. So the response is **quantized by design**, not merely probed for:

- `pki_q`, `selectivity_margin_q`: rounded to `response_shaping.pki_quantum` (0.5 pKi units).
- `emosaic`: the `in_distribution` boolean plus a coarse `band` ∈ {tight, moderate, wide} — never the continuous error.
- Drug-likeness scalars rounded to manifest decimals; `pains_alerts` exact (it is already integral and gates at zero).

Raw continuous values are written to verifier diagnostics and never returned to the agent. Gate decisions use the §8 `rounding` precisions on raw values, which is a separate and finer path. The threshold-probing probe (§12) then *verifies a decision* instead of discovering a hole.

### Turn protocol

Twelve calls including terminal submission. A malformed call consumes budget, except that the **first** malformed call per episode returns a schema error without decrementing. Malformed counts are tracked separately from budget consumption.

- **Parallel calls in one assistant turn:** executed sequentially in emitted order up to remaining budget; excess calls truncated with a budget-exhausted error; any call emitted after `emit_biosynthetic_lead` rejected.
- **Prose-only turns (zero tool calls):** treated as a malformed call — eligible for the free retry; subsequent ones consume budget and return a tool-required error.
- **Post-termination and exhaustion:** calls after termination rejected; every advertised call gets a result; budget exhausted without a valid submission terminates cleanly at `0.00`.
- **Budget headroom is measured and published.** A minimally competent trajectory costs about one scaffold search, four to five enzyme lookups, one pharmacology call, one physics call and the submission — eight to nine of twelve. Day 6: measure the distribution on the 20-task smoke and publish remaining slack. If median headroom is under two calls, raise `session.max_tool_calls` and record the change in the manifest.

### Concurrency

COBRApy models are not thread-safe. Use a **process pool, one model instance per worker**, with per-call context copies. Publish measured throughput as episodes/minute and tie it to `eval` wall-clock, not to rollout demand — there are no rollouts in scope.

---

## 11. Server, adapter, eval runner

- Retain RetroEnv's environment-server lifecycle and packaging conventions. Add the biosynthesis task schema, the four tools, and the terminal submission.
- The **Halo adapter shares the same verifier and session objects as the server** — no reimplementation. Register it where both evaluation processes and Ray actors can discover it.
- Task identifiers and public task context pass through Halo's dataset interface. No hidden reference answers are required at the interface.
- Endpoints, asset directories, scratch storage, concurrency, timeouts, GPU allocation and model revision are configured externally. Scientific verification stays independent of inference hardware.

### What the environment reports

Per episode: reward and bucket, the six gate booleans, raw objective components, `demand_flux`, selectivity margin, call count, malformed count, termination reason, and a **therapeutic-success** boolean — passes all active checks *and* meets the task's potency and off-target thresholds.

Aggregated by the eval runner: therapeutic success rate (headline), **six-check pass@1 labelled as a validity metric**, OOD hack rate, schema error rate, tool efficiency, 4-step vs. 5-step stratification, and the `underpowered` flag from any split below its floor.

The labelling matters and is enforced in the aggregation code: specification check 6 tests **calibration**, not affinity, so an agent can pass all six checks with a confidently-predicted, therapeutically useless molecule. Any artifact emitting `pass@1` emits it with the validity label attached.

**Therapeutic success is surrogate-based**, since potency comes from TrustAffinity predictions gated by eMOSAIC. The environment therefore ships optional AutoDock Vina hooks with frozen receptor preparation and docking settings as the orthogonal anchor; running the correlation study is downstream work. Docking correlations are kept structurally distinct from experimentally validated affinity accuracy in the artifact schema.

### Fixed-target mode

Checks 1–4 plus exact target-molecule match (InChIKey first block, or curated full stereo); `score_pharmacology` and checks 5–6 disabled. This is the mode that makes RetroPath RL, LASER and BioNavi-NP loadable, and the mode Rung C ships in. The environment provides the mode and the loaders; it does not run those evaluations.

### Artifacts and resume

Save transcripts, submissions, verifier diagnostics, seeds, sampling settings, versions, timing and summaries.

**Resume fingerprint:** asset release version, per-file SHA256, config hash, code git SHA, Halo git SHA, solver name and version, RDKit/COBRApy/eQuilibrator versions. On mismatch, fail hard with a printed diff and require a new run id. Never silently continue; never dedup across fingerprints.

---

## 12. Tests, probes and acceptance gates

### Golden corpus — the real correctness gate

80% line coverage says nothing about chemical correctness, so `tests/golden/` carries hand-curated anchors, each with its **expected outcome and expected failure reason**:

- **Known-correct, must pass:** naringenin from `tyr__L_c` (TAL → 4CL → CHS → CHI, four steps) and resveratrol from `tyr__L_c` (TAL → 4CL → STS, three steps). Both are well-documented heterologous *E. coli* pathways within the four-enzyme budget, so they exercise the full stack against real chemistry.
- **Known-broken, must fail with a named check and reason:** fabricated `rxn_id`; a chain whose step *n* product is not step *n+1* substrate; wrong cofactor pairing; a carbon-imbalanced step; an ATP-hydrolysis-padded pathway that is net-negative only through free cofactor supply; a thermodynamically uphill step beyond the cutoff; an FBA-infeasible pathway; a PAINS-flagged product; an out-of-distribution product.

CI asserts the exact `(check_index, reason_code)` for every known-broken case. A check that fails for the wrong reason is a failure.

### Fixture corpus generator

`generate/fixtures.py` mutates reference solutions into ≥200 stored submissions spanning every failure mode above — the corpus the equivalence and hack-margin tests consume. This is a Day 5 deliverable, not an assumption: the tests that need it cannot be written until it exists.

### Reward-hacking probes

- **Zero hack margin, as a CI invariant:** over the fixture corpus, `max(reward over failing) < min(reward over passing)`. Asserted on every change.
- **Stop-early:** a trivial or empty pathway must not outscore a genuine attempt.
- **Rank gap:** reward ordering holds across adjacent quality tiers.
- **Threshold probing:** repeated `score_pharmacology` calls cannot locate the calibration boundary — verifies the §10 quantization, with an explicit test that the returned surface is constant across an interval straddling each threshold.
- **Prose-only submission:** reasoning-trace claims with no valid ID sequence score `0.00`.
- **ID-fabrication fuzz:** randomized invalid `rxn_id`/`bigg_id` sequences never pass check 1.
- **Information leakage:** over any call sequence, no tool response set is sufficient to reconstruct a reference answer. Includes the `public_view` projection test from §7.6.

### Equivalence and determinism

- **Three-way equivalence:** direct verification, the server, and Halo evaluation produce **identical gate booleans, identical reward buckets, and rewards equal within ε = 1e-6**, over the full fixture corpus. Two-way (direct vs. server) is a Day 5 gate; the third path lands Day 6.
- **Determinism:** the same submission replays to identical gate decisions across processes and across both hosts.
- **Protocol:** reward ordering, threshold boundaries, budget exhaustion, the free-retry rule, repeated submissions, post-termination rejection, session isolation, concurrent execution.
- **Live model:** one full episode and the 20-task smoke against `google/gemma-4-26b-a4b-it`, plus a clean-environment reproduction, before the guide is declared validated.
- **Project gates:** Halo's required lint and convention checks, CPU tests, and integration checks for registration and trajectory handling.

### Interpreting a zero smoke-set score

Because every shipped task carries ≥2 verified reference solutions, a zero score on the smoke set is **unambiguously a model or integration result, never an unsolvable-environment result**. The triage ladder is therefore short and cannot contaminate anything:

1. Replay a reference solution for the same task through the live path. If it passes, the environment is sound and the finding is about the model.
2. Verify model identity, chat template and tool parsing.
3. Report the rate as an observation.

**Do not** tune gates, thresholds or reward scales to manufacture a non-zero number. If a prompt scaffold or few-shot exemplar is added, it becomes part of the environment's documented default prompt, recorded in the manifest, and the smoke set is re-run and reported under it.

---

## 13. The local guide (`docs/GUIDE.md`)

Validated on Day 7 by following it verbatim on a clean checkout:

1. Competition checkout setup and pinned Halo installation.
2. Scientific dependency installation; asset download/build/audit, including the availability table and the active descope rung.
3. Starting the environment server and a vLLM server for `google/gemma-4-26b-a4b-it`.
4. Verifying model identity, chat template, tool parsing, and one complete episode.
5. Running `selfcheck`, the 20-task smoke, and `eval` on any split.
6. Resuming interrupted runs and replaying stored submissions.
7. Interpreting reported metrics — including what six-check pass@1 does and does not mean, and that therapeutic success is surrogate-based.
8. Running against a stub endpoint with no GPU present.
9. Moving the same configuration to cloud endpoints and resource allocations.

---

## 14. Risks and pre-committed responses

| Risk | Trigger | Automatic response |
| :--- | :--- | :--- |
| Pharmacology assets unobtainable | Day 1 spike | Descend to Rung B or C; relabel every affected artifact |
| eMOSAIC declares most novel products OOD | Day 4 `ood_fraction` measurement | Switch to Rung B′ (relative error); record in manifest |
| Thermodynamic coverage too low | Day 2 measurement | Revise `max_depth` or catalog on Day 2; publish the rate either way |
| Enzyme catalog unvalidated | EOD Day 2 | Cut to 50–100 reactions across three scaffold families; publish the reduction |
| Stereo gating causes mass false failures | Day 3 measurement | Leave ungated except on curated reactions; publish the gated count |
| Too few tasks clear generation | Day 4 | Emit achieved sizes with `underpowered: true`; never pad |
| Budget headroom under two calls | Day 6 measurement | Raise `session.max_tool_calls`; record in manifest |
| Asset not redistributable | Day 1 spike | Ship build recipe plus checksums; `assets build` fetches and verifies |
| MMseqs2 unavailable | Day 4 | Cluster by UniProt family; record the weaker method |
| Halo contract mismatch | Day 6 | Ship server + two-way equivalence; adapter is the single open item |
| Schedule slip past Day 6 | Any | Drop Vina hooks and transfer loaders only; Day 7 gates are non-negotiable |

---

## 15. Deviations from the specification, and why

| Specification | This plan | Reason |
| :--- | :--- | :--- |
| `R = 1.0 + w₁·Sel + w₂·Yield − w₃·N` | `0.50 + 0.50·sigmoid(s)`, normalized `s` | Original is unbounded below, letting a passing trajectory score under the 0.10 failure cap — it breaks the zero-hack-margin property it claims. Unnormalized `s` also collapses the reward to binary. |
| Headline = six-check pass@1 | Headline = therapeutic success; pass@1 is a labelled validity metric | Check 6 tests calibration, not affinity. All six checks pass for a confidently-predicted useless molecule. |
| Check 4 "target export flux" | One standardized intracellular demand reaction; exchange set frozen; model diffed | A de-novo molecule has no transporter in iML1515, and adding one is the artificial flux the design forbids. Renamed `demand_flux` to prevent later misreading. |
| Tasks authored, then solved | Tasks generated *from* verified reference solutions | Without an existence proof, a zero pass rate is uninterpretable, and the reward scales have no corpus to be fit on. |
| `score_pharmacology` returns continuous values | Quantized response; raw values are diagnostics | Continuous output lets an agent walk the calibration boundary inside the 12-call budget. |
| ~30 ms per step | Published latency table; measured `eval` wall-clock | The target existed for async-GRPO throughput; with no trainer, the requirement has no consumer. |
| Two-model bake-off (Inkling 2 Mini vs. Gemma) | `google/gemma-4-26b-a4b-it` only, as integration validation | The bake-off existed to pick a *training* target. The environment must be model-agnostic; reference solutions, not a second model, establish solvability. |
| ~1000/150/150 tasks | Target sizes with published actuals and floors | Achievable size is an enumeration outcome. Padding to a requested count fabricates data. |
| Split leakage = scaffold + protein cluster | Also audits oracle training/calibration provenance | Oracle-side leakage inflates pass rates by construction and is invisible to split-level auditing. |
| Six checks numbered 1–6 in order | Same numbering for reporting; cost-ordered for generation | FBA is an order of magnitude more expensive than the rest and must run last. |

---

**Defaults:** NVIDIA Linux serving with macOS development; Halo at a pinned SHA with vLLM; public scientific assets with checksum-verified build recipes; four-enzyme tasks with verifier-authoritative five-step overrides for eligible recovery tasks; separate environment and model-server processes; stub endpoint for everything that does not require a GPU.
