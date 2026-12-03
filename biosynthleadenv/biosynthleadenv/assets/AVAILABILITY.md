# Asset availability spike (plan section 2.3)

Resolved 2026-12-02 on macOS arm64 (Python 3.12.16, RDKit 2026.9.3, COBRApy 0.29+,
GLPK via swiglpk 5.0.13).  **Redistributability is a required column.**  Anything not
redistributable ships as a build recipe plus SHA256 checksums; `biosynthlead assets
build` fetches from the primary source and verifies against the checksum.

| Asset | Obtainable? | License | Redistributable? | Decision / fallback |
| :--- | :--- | :--- | :--- | :--- |
| iML1515 genome-scale model | **Yes**, via mirror | CC BY 4.0 (BiGG) | Yes, but not checked in (11.4 MB) | **Recipe + checksum.** `bigg.ucsd.edu` served an **expired TLS certificate** on 2026-12-02, so the primary source is unusable without disabling verification. The build fetches the identical SBML from a public git-LFS mirror (`EPFL-LCSB/remind`), where the LFS object id *is* a SHA256 — content-addressed provenance: `9c772d44ca43350e40dc7ee86c7aa148796856be1eea45e5406c6df8f7dcde28`. Verified: 2712 reactions, 1877 metabolites, wild-type biomass 0.876997 h⁻¹. |
| BiGG → SMILES mapping | **Yes** | CC BY 4.0 (MetaNetX MNXref) | Yes (derived subset) | **Derived subset checked in** (`data/bigg_smiles.json`, 309 KB): SMILES for 680 of 1877 metabolites, 368 cytosolic. Cross-validated against the model's own InChIKey annotations: **574 agree, 0 mismatch**. MetaNetX protonation states do not always match the model's charge, so the release records a frozen per-metabolite protonation delta (see "Neutral-form convention" in the README) and a curated table (`data/curated_smiles.yaml`) supplies the entry-point metabolites MetaNetX does not cover. |
| RetroRules 2026 / Rhea reaction catalog | **Yes** (Zenodo record 5827427 responds 200) | CC BY 4.0 | Yes | **Not used in v1.** RetroRules rules carry no cofactor stoichiometry and no ΔrG′, so each rule would still need hand curation to pass check 2. The plan's pre-committed Day-2 slip response was taken instead: a small hand-curated catalog across three scaffold families, 100% atom- and charge-balance validated at build time. Published reduction: **30 reactions** (plan's reduced target was 50–100). |
| eQuilibrator ΔrG′ | **Yes** | MIT (`equilibrator-api` 0.6.x) | N/A (values, not files) | **Build-time dependency only.** Real component-contribution values at pH 7.5 / I = 0.25 M are frozen into the catalog (e.g. TAL −39.83 ± 4.41, CHS −170.70 ± 16.29 kJ/mol). The verifier never needs eQuilibrator at run time. `assets build --recompute-thermo` re-derives and diffs them. **Coverage finding:** component contribution cannot decompose SAM/SAH or the flavone/flavonol chromone system — those reactions return ±1e5 kJ/mol and are recorded `covered: false`. |
| TrustAffinity weights | **No** | — | — | **Unobtainable.** No public weights. → Rung B substitute `surrogate_v1`. |
| eMOSAIC index + calibration data | **No** | — | — | **Unobtainable.** No public index. → Rung B substitute: distance-based predicted error, calibrated leave-one-out on the reference sets. |
| ESMFold 650M embeddings | Obtainable in principle | — | No (model weights) | **Not required under Rung B.** `surrogate_v1` takes a target only through its ligand set, so no protein embedding is used. Recorded as a limitation, not a gap to be papered over. |
| ChEMBL pKi records (protein-pair seeds) | **Yes** (EBI REST API) | CC BY-SA 3.0 | Yes (derived subset, with attribution) | **Recipe + checksum.** The build fetches `standard_type=Ki` activities with `pchembl_value` for the 12 seed targets and freezes ligand SMILES + pKi into `pharmacology.json`. This is what makes the surrogate data-grounded rather than invented. |
| UniProt sequences for seed accessions | **Yes** (REST, valid TLS) | CC BY 4.0 | Yes | Fetched and checksummed; used for provenance and the protein-cluster audit. |
| MMseqs2 (split clustering) | **No** (not installed) | — | — | **Documented fallback (plan section 7.5):** cluster by UniProt family annotation, recorded in the release as the weaker method. |
| AutoDock Vina + prepared receptors (optional) | Not attempted | — | — | **Dropped** under the plan's slip rule: Vina hooks are the first droppable item. The artifact schema keeps docking fields structurally distinct so they can be filled later. |

## Descope ladder outcome (plan section 2.4)

**Active rung: B** — substitute uncertainty estimator.

TrustAffinity and eMOSAIC are unobtainable, so rung A is not reachable.  Rung B keeps
all six checks active with a named substitute rather than dropping to rung C (metabolic
only), which would have left the dual-gate thesis untested.  `manifest.rung = "B"` and
every artifact carries it, so no number produced here is comparable to an eMOSAIC or
TrustAffinity result.

Rung B′ (relative calibration error) remains implemented and is switched on
automatically by the task generator if the measured OOD fraction exceeds
`generator.max_ood_fraction`; the switch is recorded in the release.

## Dependency check on both hosts (plan section 2.5)

macOS `arm64` wheels confirmed present and working for: RDKit 2026.9.3, COBRApy with
`swiglpk` 5.0.13 (GLPK), NumPy, SciPy, `equilibrator-api`.  The LP solver reproduces
iML1515's published wild-type growth rate.  No part of the schedule needed to move to a
Linux host for dependency reasons.
