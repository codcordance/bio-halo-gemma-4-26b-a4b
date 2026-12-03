# BioSynthLeadEnv (Extended MetaboEnv): Uncertainty-Aware Biosynthetic Lead Optimization

**Competition:** White Circle Halo (Dec 1–10, 2026)  
**Core Paradigm:** Multi-Turn Reinforcement Learning with Verifiable Rewards (RLVR) via Halo 1.3.0 Async GRPO  
**Target Models:** Inkling 2 Mini (LoRA over NVFP4/MXFP8) or Gemma 4 26B-A4B (Full-FT / LoRA)

---

## 1. Executive Summary & Winning Thesis

**BioSynthLeadEnv** fuses two complementary scientific RL concepts—**MetaboEnv** (enzymatic bioretrosynthesis grounded in whole-cell metabolism) and **Uncertainty-Aware Polypharmacology Lead Optimization** (TrustAffinity + eMOSAIC)—into a single verifiable environment modeled on LiteFold's **RetroEnv** discipline.

Instead of asking an agent to brew a fixed target molecule (which classical shortest-path solvers can already do) or letting it hallucinate unconstrained SMILES edits (which immediately hacks neural binding-affinity oracles in Out-of-Distribution space), the agent is given a **therapeutic human protein profile** (an on-target protein plus $1\text{--}2$ off-targets) and a **host microbe** (*E. coli* `iML1515`). The agent must **co-design a selective, in-distribution drug lead and the microbial enzymatic pathway that brews it from glucose** using **Forward Combinatorial Biosynthesis**.

### Why This Fusion Wins
* **Eliminates the "Why not Dijkstra?" critique:** Because the optimal final molecule is unknown upfront, classical graph search cannot solve the task. The agent must navigate enzymatic chemistry guided simultaneously by on-target potency, off-target selectivity, ML uncertainty, thermodynamics, and cellular flux.
* **Eliminates neural-oracle reward hacking:** Every molecular edit must be an atom-balanced biological enzyme reaction grounded in the host's native metabolism, while **eMOSAIC** blocks the agent from wandering into Out-of-Distribution (OOD) blind spots where neural affinity predictors misfire.
* **Fast, deterministic CPU verification:** Precomputing protein embeddings and thermodynamic tables keeps every environment step under $\sim 30\text{ ms}$, enabling high-throughput async GRPO rollouts within a 10-day sprint.

---

## 2. Model Selection & Training Stack (Halo 1.3.0)

| Candidate | Halo 1.3.0 Async GRPO Support | Strengths for `BioSynthLeadEnv` | Risks / Tradeoffs |
| :--- | :--- | :--- | :--- |
| **Inkling 2 Mini** (26.4B MoE, 3.4B active) | Native LoRA + weight push via dedicated vLLM image (runs on 1 GPU) | Leads sub-100B open models on tool-use & search; high likelihood of non-zero Turn-1 GRPO signal without SFT warm-start. Directly improves its documented weakness on simultaneous constraints. | Weak parametric bio memory (all facts must live behind tools); 3$\times$ looped middle layers add per-token latency; enforce strict turn/token caps to prevent reasoning loops. |
| **Gemma 4 26B-A4B** (MoE) | Battle-tested Full-FT & LoRA on vLLM/SGLang with custom FlexAttention kernels ($1.7\times$ faster) | Strong biomedical/STEM prior; clean infrastructure; massive before-vs.-after RL jump potential if base `pass@1` $\ge 10\%$. | Weaker out-of-the-box agentic tool use; may need a 1-day SFT warm-start if zero-shot `pass@1` collapses near $0\%$. |
| **Mistral Small 4** (119B MoE) | **Blocked** for online/async GRPO in Halo 1.3.0 | Strong general reasoning/coding. | **Skip**—would force slow offline-RL pipelines. |

**Selection Rule:** Run a 2-hour zero-shot smoke test of both **Inkling 2 Mini** and **Gemma 4 26B-A4B** on 20 representative tasks before committing training compute.

---

## 3. Environment Architecture: Forward Combinatorial Biosynthesis

The environment acts as a strict API boundary. Heavy biology (ESMFold embeddings, COBRApy stoichiometric matrices, eQuilibrator caches, and eMOSAIC Mahalanobis clusters) stays inside the Python server. The LLM agent only sees compact symbolic IDs, canonical SMILES, and scalar telemetry.

### 3.1 Turn 0 Input (Task Payload)
At episode start, the agent receives the system rules and a structured task payload:

```json
{
  "task_id": "biosynth_0042",
  "host": {
    "organism": "E. coli K-12 MG1655",
    "model_id": "iML1515",
    "carbon_source": "D-glucose (10.0 mmol/gDW/hr)",
    "min_biomass_fraction": 0.50
  },
  "target_profile": {
    "on_target": {
      "protein_id": "P23219",
      "name": "Prostaglandin G/H synthase 1 (COX-1)",
      "target_pKi_min": 7.0
    },
    "off_targets": [
      {
        "protein_id": "P35354",
        "name": "Prostaglandin G/H synthase 2 (COX-2)",
        "max_pKi": 5.5
      }
    ]
  },
  "constraints": {
    "max_foreign_enzymes": 4,
    "max_tool_calls": 12,
    "max_emosaic_error": 0.50,
    "min_product_yield_mmol": 0.10,
    "pains_alerts_allowed": 0
  },
  "recommended_native_precursors": [
    {"bigg_id": "tyr__L_c", "name": "L-tyrosine", "smiles": "N[C@@H](Cc1ccc(O)cc1)C(=O)O"},
    {"bigg_id": "phe__L_c", "name": "L-phenylalanine", "smiles": "N[C@@H](Cc1ccccc1)C(=O)O"},
    {"bigg_id": "chor_c", "name": "Chorismate", "smiles": "C=C(C(=O)O)O[C@@H]1C=C(C(=O)O)C=C[C@H]1O"}
  ]
}
```

### 3.2 Agent Toolbelt (Turns $1 \dots T-1$)
1. **`search_native_scaffolds(query, min_mw, max_mw, limit)`**  
   Queries native cytosolic (`_c`) metabolites in `iML1515`, returning BiGG IDs, SMILES, molecular weight, and native wild-type flux capacity.
2. **`list_applicable_enzymes(substrate_smiles, reaction_class_filter, limit)`**  
   Applies RDKit reaction SMARTS from the frozen tailoring/biosynthetic library (RetroRules 2026 / Rhea) to the current molecule. Returns valid next-step `rxn_id`s, enzyme names, host-matched BiGG cofactors (`amet_c`, `nadph_c`, `atp_c`, etc.), cached $\Delta_r G'$, and resulting `product_smiles`.
3. **`score_pharmacology(smiles)`**  
   Runs **TrustAffinity + eMOSAIC** against precomputed ESMFold embeddings for the episode's on-target and off-target human proteins, plus RDKit drug-likeness checks (`QED`, `MW`, `LogP`, `PAINS`). Returns predicted $\text{p}K_i$, selectivity margin, and `emosaic_expected_abs_err` ($|\hat{y} - y|$) with an `in_distribution` boolean for **every** target protein.
4. **`check_pathway_physics(starting_bigg_id, steps)`**  
   Plugs the candidate enzyme chain into a temporary context copy of COBRApy (`iML1515`), constrains biomass to $\ge 50\%$ wild-type, and solves the Flux Balance Analysis (FBA) linear program alongside eQuilibrator thermodynamic checks. Returns stoichiometric validity, net and max-step $\Delta_r G'$, host viability, and maximum target export flux ($\text{mmol/gDW/hr}$).

### 3.3 Terminal Submission (`emit_biosynthetic_lead`)
On its final turn, the model calls `emit_biosynthetic_lead` with the `starting_bigg_id`, the ordered `pathway` list of `(step, rxn_id, substrate_smiles, product_smiles)`, and `final_smiles`. All prose claims in the model's reasoning trace are ignored; the verifier replays the exact ID sequence from scratch.

---

## 4. Deterministic Verification & Dual-Gate Reward Function

Following LiteFold's **zero-hack-margin** principle, no failed or OOD-hacked trajectory is ever allowed to outscore a valid, calibrated, biosynthesizable lead.

### 4.1 Six Independent Verifier Checks
1. **Graph Integrity:** `starting_bigg_id` exists in `iML1515`; every `rxn_id` exists in the frozen catalog; RDKit reaction-SMARTS replay reproduces `final_smiles`; step count $\le$ `max_foreign_enzymes`.
2. **Atom & Mass Balance:** Exact atom counts ($\text{C}, \text{H}, \text{N}, \text{O}, \text{P}, \text{S}$) balance across reactants, products, and cofactors for every step.
3. **Thermodynamics:** Pathway net $\Delta_r G' < 0$ and no individual step exceeds the uphill barrier cutoff (e.g., $\Delta_r G' \le +15\text{ kJ/mol}$).
4. **Whole-Cell FBA Viability:** COBRApy LP status is `optimal`, biomass $\ge 50\%$ wild-type, and target export flux $\ge 0.10\text{ mmol/gDW/hr}$.
5. **Drug-Likeness:** Valid sanitized RDKit SMILES, zero PAINS alerts, and acceptable MW/QED bounds.
6. **eMOSAIC Calibration Gate:** Expected absolute error $|\hat{y} - y| < 0.50$ for **both** the on-target protein and all off-target proteins (ensuring both predicted potency and predicted safety are trustworthy).

### 4.2 Reward Formulation
Define two binary hard gates:
* **Metabolic & Physical Gate ($G_{\text{meta}} \in \{0, 1\}$):** Passes Checks 1–4.
* **Calibration & Drug-Likeness Gate ($G_{\text{OOD}} \in \{0, 1\}$):** Passes Checks 5–6.

Only when $G_{\text{meta}} = 1$ **and** $G_{\text{OOD}} = 1$ does the agent unlock the continuous multi-objective reward:

$$R = 1.0 + w_1 \cdot \text{Selectivity}(\hat{y}_{\text{on}}, \hat{y}_{\text{off}}) + w_2 \cdot \text{Yield}_{\text{COBRA}} - w_3 \cdot N_{\text{enzymes}}$$

where $\text{Selectivity}(\hat{y}_{\text{on}}, \hat{y}_{\text{off}}) = \hat{y}_{\text{on}} - \max_j \hat{y}_{\text{off}, j}$ (in $\text{p}K_i$ units).

If either gate fails, total reward is strictly capped:
* $R = 0.10$ if $G_{\text{meta}} = 1$ and $G_{\text{OOD}} = 0$ (valid pathway, but OOD/hacked pharmacology).
* $R = 0.00$ if $G_{\text{meta}} = 0$ (invalid or non-viable pathway).

---

## 5. Offline Data Assets (Build Once on Day 1)

| File | Contents | Construction Notes |
| :--- | :--- | :--- |
| `host_model.json` | Frozen *E. coli* `iML1515` COBRApy model + native cytosolic BiGG-to-SMILES lookup | Single harmonized host eliminates cross-database compartment/cofactor bugs. |
| `frozen_enzymes.parquet` | 200–500 curated tailoring & biosynthetic reactions (`rxn_id`, `ec_number`, `reaction_smarts`, `cofactors_in_bigg`, `cofactors_out_bigg`, `delta_g_kj_mol`) | Sourced from **RetroRules 2026** (MetaNetX v4.4 + Rhea rel. 139, CC BY 4.0); pre-filtered for atom balance and valid eQuilibrator $\Delta_r G'$ coverage. |
| `protein_embeddings.pt` & `emosaic_index.pkl` | Precomputed ESMFold 650M embeddings, TrustAffinity weights, and $k=50$ eMOSAIC Mahalanobis clusters | Eliminates GPU/folding bottlenecks during RL rollouts. |
| `tasks_{train,val,test}.jsonl` | $\sim 1{,}000$ train / $150$ val / $150$ test tasks | Split strictly by **chemical scaffold** (Tanimoto $\le 0.4$) and **UniProt protein cluster** (MMseqs2) to prevent data leakage. |

---

## 6. Benchmarking & Ablation Strategy

### Tier 1: Primary Benchmark (`BioSynthLead-Bench`)
* **ChEMBL $\text{p}K_i$ Split:** Human on-target + homologous off-target / safety anti-target (e.g., hERG, CYPs) pairs with known natural-product or biosynthetic-analog binders.
* **LIT-PCBA Zero-Shot Challenge:** Includes the 7 LIT-PCBA targets validated in the published eMOSAIC paper (`ALDH1`, `FEN1`, `GBA`, `KAT2A`, `MAPK1`, `PKM2`, `VDR`).
* **Independent Oracle Validation:** Score all final novel leads with an orthogonal method never seen by the RL reward (e.g., AutoDock Vina or a held-out affinity ensemble) to measure **Surrogate-to-Oracle Correlation** ($R^2$, Spearman $\rho$).
* **Known-Hit Recovery Subset:** ~50 tasks where a real experimentally active ChEMBL/BindingDB natural-product derivative is reachable in 2–5 enzymatic steps from *E. coli*.

### Tier 2: Public Bioretrosynthesis Transfer Eval
Evaluate the post-trained checkpoint in fixed-target mode (using the same frozen enzyme catalog and COBRApy/eQuilibrator verifier) on standard public bioretrosynthesis benchmarks:
* **RetroPath RL Golden + Metabolic Engineering Set** ($20 + 152$ real-world microbial pathways)
* **LASER** ($141$ open-ended metabolic-engineering targets)
* **BioNavi-NP** (natural-product biosynthesis across alkaloids, terpenoids, flavonoids, polyketides)

### The Killer Competition Ablation
Compare **four systems** under the exact same `max_tool_calls = 12` budget:
1. **Non-LLM Search Baseline:** Greedy / MCTS over the same tool API.
2. **Base Model:** Zero-shot Inkling 2 Mini / Gemma 4 26B-A4B (plus a frontier LLM reference).
3. **Ungated RL:** Post-trained with MetaboEnv + raw TrustAffinity (*no* eMOSAIC gate).
4. **Dual-Gated RL (Ours):** Post-trained with MetaboEnv + TrustAffinity + eMOSAIC gate.

### Key Scoreboard Metrics
* **Dual-Gate `pass@1` (%):** Fraction of episodes passing all 6 hard checks.
* **OOD Hack Rate (%):** Fraction hitting high predicted on-target $\text{p}K_i \ge 7.0$ while violating eMOSAIC ($|\hat{y} - y| \ge 0.50$). Expected to spike on Ungated RL and collapse near $0\%$ on Dual-Gated RL.
* **Orthogonal Validation Score:** Mean docking score / held-out ensemble selectivity on final leads.
* **Pareto Quality:** Mean selectivity margin ($\Delta \text{p}K_i$) and COBRApy flux ($\text{mmol/gDW/hr}$) across valid leads.
* **Step Efficiency:** Median tool calls per solved task and invalid-schema rate.

---

## 7. Sprint Execution Roadmap (Dec 2–10, 2026)

* **Days 1–2 (Freeze World & Env):** Build `host_model.json`, `frozen_enzymes.parquet`, precomputed protein embeddings, and the deterministic Python/Ray OpenEnv server. Run the 2-hour Inkling 2 Mini vs. Gemma 4 smoke test to lock in the base model.
* **Day 3 (Reward Probes & Baselines):** Run LiteFold's automated reward-hacking checks (zero hack margin, stop-early, rank gap). Evaluate Base Model, Frontier Model, and Non-LLM Search Baseline on `BioSynthLead-Bench`.
* **Days 4–7 (Async GRPO & Ablations):** Run **Ungated RL** and **Dual-Gated RL** in Halo 1.3.0. Log OOD hack rate, selectivity, and COBRApy yield curves to W&B.
* **Days 8–10 (Orthogonal Eval & Writeup):** Run AutoDock Vina / held-out ensemble scoring on final leads, execute Tier-2 public bioretrosynthesis transfer evals, compile trajectory visualizations (Ungated OOD-hacking vs. Dual-Gated calibrated backtracking), and finalize the Halo competition report.