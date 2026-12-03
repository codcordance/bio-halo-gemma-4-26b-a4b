"""Building a frozen asset release.

The build is also the catalog's correctness gate.  It discovers substrates by applying
the catalog from its seed metabolites, balance-checks every application, and refuses to
write a release in which any reaction fails to fire or fails to balance.  Measurements
that the plan asks to be published — thermodynamic coverage, InChIKey agreement,
surrogate calibration — land in ``BUILD_REPORT.json``.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from biosynthleadenv.assets import release as release_mod
from biosynthleadenv.assets.catalog_compile import (
    CatalogError,
    CompiledReaction,
    apply_reaction,
    check_balance,
    compile_catalog,
)
from biosynthleadenv.assets.metabolites import build_metabolite_table
from biosynthleadenv.assets.model_io import (
    cofactor_table,
    compute_baseline,
    load_model,
    solver_version,
)
from biosynthleadenv.assets.paths import DATA_DIR, ensure_dir, release_dir
from biosynthleadenv.assets.sources import (
    fetch_chembl_activities,
    fetch_iml1515,
    fetch_uniprot_sequence,
)
from biosynthleadenv.chem.smiles import inchikey_block
from biosynthleadenv.pharmacology.descriptors import fingerprint_to_base64, morgan_fingerprint
from biosynthleadenv.pharmacology.surrogate import leave_one_out_calibration

CATALOG_PATH = DATA_DIR / "catalog.yaml"
CURATED_SMILES_PATH = DATA_DIR / "curated_smiles.yaml"
METANETX_PATH = DATA_DIR / "bigg_smiles.json"
PROTEIN_SEEDS_PATH = Path(__file__).resolve().parent.parent / "generate" / "protein_seeds.yaml"

# Substrate discovery for catalog validation: bounded so the build stays quick.
DISCOVERY_NODE_CAP = 4000
MIN_REFERENCE_LIGANDS = 40

# Pinned Halo revisions, recorded in every release (plan section 2.2).
HALO_GIT_SHA = "1b236cecf20b8fa344f87911bf5f3092aafd2013"
HALO_COMPETITION_GIT_SHA = "2e91de0e3aab1387d608845ecc3ec119c7924775"


class BuildError(RuntimeError):
    """Raised when a release cannot be built or fails its own validation."""


@dataclass(frozen=True)
class BuildResult:
    """Where the release landed and what the build measured."""

    release: str
    directory: Path
    report: dict[str, Any]


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise BuildError(f"required data file missing: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _code_git_sha() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            cwd=Path(__file__).resolve().parents[2],
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def _distribution_version(name: str) -> str | None:
    """Installed version of a distribution, or ``None`` when it is absent."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return str(version(name))
    except PackageNotFoundError:
        return None


def _versions() -> dict[str, Any]:
    import cobra
    import rdkit

    return {
        "rdkit": str(rdkit.__version__),
        "cobrapy": str(cobra.__version__),
        # eQuilibrator is a build-time dependency only: the catalog's ΔrG′ values are
        # frozen, so the verifier never needs it at run time.
        "equilibrator_api": _distribution_version("equilibrator-api"),
        "lp_solver": solver_version(),
        # The Halo revision the adapter was written against; see
        # biosynthleadenv/halo_adapter/CONTRACT.md for what was observed there.
        "halo_git_sha": HALO_GIT_SHA,
        "halo_competition_git_sha": HALO_COMPETITION_GIT_SHA,
        "code_git_sha": _code_git_sha(),
        "python": platform.python_version(),
        "platform": f"{platform.system()}-{platform.machine()}",
    }


def discover_substrates(
    reactions: list[CompiledReaction],
    seeds: dict[str, str],
    cofactors: dict[str, Any],
    max_depth: int,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Apply the catalog outward from the seeds, recording every balance result.

    This is deliberately the same traversal the generator uses, so the build validates
    the catalog on exactly the chemistry the environment will later enumerate.
    """
    # Every reaction's declared examples join the seeds, so a reaction whose substrate
    # sits deeper than `max_depth` is still validated against the chemistry it names.
    frontier = dict(seeds)
    for reaction in reactions:
        for example in reaction.examples:
            frontier.setdefault(f"example:{reaction.rxn_id}:{example}", example)
    seen_blocks = {inchikey_block(smiles) for smiles in frontier.values()}
    per_reaction: dict[str, list[dict[str, Any]]] = {r.rxn_id: [] for r in reactions}
    nodes = len(frontier)

    for _ in range(max_depth):
        next_frontier: dict[str, str] = {}
        for substrate in list(frontier.values()):
            for reaction in reactions:
                try:
                    products = apply_reaction(reaction, substrate)
                except Exception as exc:  # noqa: BLE001 - recorded, not raised
                    per_reaction[reaction.rxn_id].append(
                        {"substrate": substrate, "error": str(exc)[:200]}
                    )
                    continue
                for product in products:
                    result = check_balance(
                        reaction.rxn_id,
                        substrate,
                        product,
                        reaction.cofactors_in,
                        reaction.cofactors_out,
                        cofactors,
                    )
                    per_reaction[reaction.rxn_id].append(
                        {
                            "substrate": substrate,
                            "product": product,
                            "element_delta": result.element_delta,
                            "charge_delta": result.charge_delta,
                            "balanced": result.balanced,
                        }
                    )
                    block = inchikey_block(product)
                    if block not in seen_blocks and result.balanced and nodes < DISCOVERY_NODE_CAP:
                        seen_blocks.add(block)
                        next_frontier[block] = product
                        nodes += 1
        frontier = next_frontier
        if not frontier:
            break

    summary = {
        "nodes_reached": nodes,
        "node_cap": DISCOVERY_NODE_CAP,
        "max_depth": max_depth,
    }
    return per_reaction, summary


def _catalog_report(
    reactions: list[CompiledReaction],
    per_reaction: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    rows = []
    for reaction in reactions:
        applications = per_reaction.get(reaction.rxn_id, [])
        unbalanced = [a for a in applications if not a.get("balanced", False)]
        rows.append(
            {
                "rxn_id": reaction.rxn_id,
                "family": reaction.family,
                "mode": reaction.mode,
                "applications": len(applications),
                "unbalanced": len(unbalanced),
                "examples_of_failure": unbalanced[:3],
                "covered": reaction.covered,
                "delta_g_kj_mol": reaction.delta_g_kj_mol,
            }
        )
    covered = [r for r in reactions if r.covered]
    return {
        "reactions": len(reactions),
        "families": sorted({r.family for r in reactions}),
        "per_family": {
            family: sum(1 for r in reactions if r.family == family)
            for family in sorted({r.family for r in reactions})
        },
        "modes": {
            mode: sum(1 for r in reactions if r.mode == mode) for mode in ("smirks", "lookup")
        },
        "thermodynamic_coverage": {
            "covered": len(covered),
            "total": len(reactions),
            "rate": round(len(covered) / len(reactions), 4),
            "uncovered": [
                {"rxn_id": r.rxn_id, "reason": r.covered_reason} for r in reactions if not r.covered
            ],
        },
        "stereo_gated": [r.rxn_id for r in reactions if r.stereo_defined],
        "detail": rows,
    }


def _validate_catalog_report(report: dict[str, Any]) -> None:
    dead = [row["rxn_id"] for row in report["detail"] if row["applications"] == 0]
    unbalanced = [row for row in report["detail"] if row["unbalanced"]]
    problems: list[str] = []
    if dead:
        problems.append(
            "reactions that never fired on any discovered substrate: " + ", ".join(dead)
        )
    if unbalanced:
        details = "; ".join(
            f"{row['rxn_id']} ({row['unbalanced']} of {row['applications']}): "
            f"{row['examples_of_failure'][0].get('element_delta')} "
            f"charge {row['examples_of_failure'][0].get('charge_delta')}"
            for row in unbalanced
        )
        problems.append("reactions with unbalanced applications: " + details)
    if problems:
        raise BuildError(
            "catalog validation failed; no release written.\n  " + "\n  ".join(problems)
        )


# A seed is only useful if the catalog can act on it, and only tractable if it is small
# enough to be a precursor rather than a product.
SEED_MIN_HEAVY_ATOMS = 5
SEED_MAX_HEAVY_ATOMS = 45


def native_flux_capacity(
    model: Any,
    bigg_ids: list[str],
    manifest: Any,
    baseline: dict[str, Any],
) -> dict[str, float]:
    """Maximum demand flux the wild-type model can carry for each metabolite.

    This is the number ``search_native_scaffolds`` reports: how much of a native
    metabolite the cell could divert at the biomass floor, before any heterologous
    chemistry.  It uses the same one-demand-reaction, no-new-exchange policy as check 4,
    so the two are commensurable.  One LP per metabolite, so it is computed only for the
    enumeration seeds.
    """
    import cobra

    settings = manifest["checks"]["fba"]
    decimals = int(manifest["rounding"]["flux_decimals"])
    biomass_id = str(baseline["biomass_reaction"])
    floor = float(settings["min_biomass_fraction"]) * float(baseline["wild_type_biomass"])

    capacities: dict[str, float] = {}
    for bigg_id in bigg_ids:
        if bigg_id not in model.metabolites:
            continue
        with model:
            demand = cobra.Reaction(
                f"BSL_CAP_{bigg_id}",
                lower_bound=0.0,
                upper_bound=float(settings["demand_upper_bound"]),
            )
            demand.add_metabolites({model.metabolites.get_by_id(bigg_id): -1.0})
            model.add_reactions([demand])
            model.reactions.get_by_id(biomass_id).lower_bound = floor
            model.objective = demand
            solution = model.optimize()
            capacities[bigg_id] = (
                round(float(solution.objective_value), decimals)
                if solution.status == "optimal"
                else 0.0
            )
    return capacities


def _derive_enumeration_seeds(
    metabolite_records: dict[str, dict[str, Any]],
    reactions: list[CompiledReaction],
) -> dict[str, Any]:
    """Mark every cytosolic metabolite the catalog can actually transform as a seed.

    The plan enumerates from "native cytosolic precursors ... and the rest of the mapped
    `_c` metabolite set".  Rather than hand-pick that set, it is derived: a mapped
    cytosolic metabolite is a seed if at least one frozen catalog reaction applies to it.
    The curated entries stay seeds regardless, because they are the documented family
    entry points.
    """
    from biosynthleadenv.chem.smiles import ChemError, heavy_atom_count

    curated = sorted(
        bigg_id for bigg_id, record in metabolite_records.items() if record["enumeration_seed"]
    )
    derived: dict[str, list[str]] = {}
    for bigg_id, record in metabolite_records.items():
        if record["compartment"] != "c":
            continue
        try:
            size = heavy_atom_count(record["smiles"])
        except ChemError:
            continue
        if not SEED_MIN_HEAVY_ATOMS <= size <= SEED_MAX_HEAVY_ATOMS:
            continue
        applicable: list[str] = []
        for reaction in reactions:
            try:
                if apply_reaction(reaction, record["smiles"]):
                    applicable.append(reaction.rxn_id)
            except Exception:  # noqa: BLE001 - a template that cannot apply is not a seed
                continue
        if applicable:
            derived[bigg_id] = sorted(applicable)
            record["enumeration_seed"] = True
            record.setdefault("seed_source", "derived")
    for bigg_id in curated:
        metabolite_records[bigg_id]["seed_source"] = "curated"

    return {
        "policy": (
            "a mapped cytosolic metabolite with 5-45 heavy atoms is a seed when at least "
            "one frozen catalog reaction applies to it; curated family entry points are "
            "seeds regardless"
        ),
        "curated": curated,
        "derived": sorted(set(derived) - set(curated)),
        "derived_count": len(set(derived) - set(curated)),
        "applicable_reactions_per_derived_seed": {
            bigg_id: len(rxn_ids) for bigg_id, rxn_ids in sorted(derived.items())
        },
        "total": len(
            [b for b, r in metabolite_records.items() if r["enumeration_seed"]]
        ),
    }


def _nearest_neighbour_p95(fingerprints: list[Any]) -> float:
    """p95 of within-set nearest-neighbour Tanimoto distance.

    This is the in-distribution cut for one target: a query further from the reference
    set than its own members are from each other is out of distribution.  Derived from
    the data rather than asserted, and recorded in the release.
    """
    import numpy as np

    from biosynthleadenv.pharmacology.descriptors import bulk_tanimoto

    if len(fingerprints) < 2:
        return 1.0
    distances: list[float] = []
    for index, fingerprint in enumerate(fingerprints):
        similarities = bulk_tanimoto(fingerprint, fingerprints)
        similarities[index] = -1.0
        distances.append(1.0 - float(similarities.max()))
    return round(float(np.percentile(np.asarray(distances), 95)), 4)


def build_pharmacology(
    seeds: dict[str, Any],
    manifest: Any,
    *,
    offline: bool,
    max_records: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fetch and freeze the surrogate's reference sets, then calibrate them."""
    targets: dict[str, Any] = {}
    provenance: list[dict[str, Any]] = []

    for entry in seeds["targets"]:
        target_id = str(entry["target_id"])
        records = fetch_chembl_activities(
            str(entry["chembl_id"]), max_records=max_records, offline=offline
        )
        ligands, pki, fingerprints, molecule_ids = [], [], [], []
        type_mix: dict[str, int] = {}
        for record in records:
            try:
                fingerprint = morgan_fingerprint(record["smiles"])
            except Exception:  # noqa: BLE001 - a ChEMBL SMILES we cannot parse is dropped
                continue
            ligands.append(record["smiles"])
            pki.append(float(record["pki"]))
            fingerprints.append(fingerprint_to_base64(fingerprint))
            molecule_ids.append(record["molecule_chembl_id"])
            for standard_type in record.get("standard_types", ["unknown"]):
                type_mix[standard_type] = type_mix.get(standard_type, 0) + 1

        if len(pki) < MIN_REFERENCE_LIGANDS:
            raise BuildError(
                f"target {target_id} has only {len(pki)} usable Ki records "
                f"(minimum {MIN_REFERENCE_LIGANDS}); the surrogate would be unusable"
            )

        sequence, sequence_sha = fetch_uniprot_sequence(str(entry["uniprot"]), offline=offline)
        nn_p95 = _nearest_neighbour_p95([morgan_fingerprint(s) for s in ligands])
        targets[target_id] = {
            "target_id": target_id,
            "chembl_id": entry["chembl_id"],
            "uniprot": entry["uniprot"],
            "name": entry["name"],
            "cluster": entry["cluster"],
            "sequence_length": len(sequence),
            "sequence_sha256": sequence_sha,
            "n": len(pki),
            "ligands": ligands,
            "molecule_ids": molecule_ids,
            "pki": pki,
            "fingerprints": fingerprints,
            "standard_type_mix": dict(sorted(type_mix.items())),
            "nn_distance_p95": nn_p95,
        }
        provenance.append(
            {
                "target_id": target_id,
                "chembl_id": entry["chembl_id"],
                "records": len(pki),
                "uniprot": entry["uniprot"],
                "sequence_sha256": sequence_sha,
                "standard_type_mix": dict(sorted(type_mix.items())),
                "pki_range": [round(min(pki), 3), round(max(pki), 3)],
                "nn_distance_p95": nn_p95,
            }
        )

    payload = {
        "provider": str(manifest["pharmacology"]["provider"]),
        "substitute_for": manifest["pharmacology"]["substitute_for"].to_dict(),
        "rung": str(manifest["rung"]),
        "source": "EMBL-EBI ChEMBL REST API, standard_type=Ki with pChEMBL values",
        "license": "CC BY-SA 3.0 (ChEMBL); UniProt sequences CC BY 4.0",
        "targets": targets,
        "panels": {
            str(pair["pair_id"]): {
                "on_target": pair["on_target"],
                "off_targets": list(pair["off_targets"]),
                "rationale": pair.get("rationale", ""),
            }
            for pair in seeds["pairs"]
        },
    }
    calibration = leave_one_out_calibration(payload, manifest)
    payload["calibration"] = calibration
    report = {
        "provider": payload["provider"],
        "targets": provenance,
        "panels": sorted(payload["panels"]),
        "calibration": calibration,
    }
    return payload, report


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")


def build_release(
    release: str,
    manifest: Any,
    *,
    offline: bool = False,
    strict: bool = True,
    max_chembl_records: int = 600,
    flux_capacity: bool = True,
) -> BuildResult:
    """Build one asset release end to end and write it to disk."""
    directory = ensure_dir(release_dir(release))

    model_source = fetch_iml1515(offline=offline)
    model = load_model(model_source.path)
    cofactors = cofactor_table(model)
    baseline = compute_baseline(model, decimals=int(manifest["rounding"]["flux_decimals"]))

    metabolite_records, metabolite_report = build_metabolite_table(
        model,
        json.loads(METANETX_PATH.read_text(encoding="utf-8")),
        _read_yaml(CURATED_SMILES_PATH),
    )

    raw_catalog = _read_yaml(CATALOG_PATH)
    try:
        reactions, fragments = compile_catalog(raw_catalog)
    except CatalogError as exc:
        raise BuildError(f"catalog does not compile: {exc}") from exc

    seed_report = _derive_enumeration_seeds(metabolite_records, reactions)
    metabolite_report["enumeration_seed_selection"] = seed_report
    metabolite_report["enumeration_seeds"] = sorted(
        bigg_id
        for bigg_id, record in metabolite_records.items()
        if record["enumeration_seed"]
    )

    seeds = {
        bigg_id: record["smiles"]
        for bigg_id, record in metabolite_records.items()
        if record["enumeration_seed"]
    }
    if not seeds:
        raise BuildError("no enumeration seeds survived metabolite validation")

    per_reaction, discovery = discover_substrates(
        reactions, seeds, cofactors, int(manifest["generator"]["max_depth"])
    )
    catalog_report = _catalog_report(reactions, per_reaction)
    catalog_report["substrate_discovery"] = discovery
    if strict:
        _validate_catalog_report(catalog_report)

    if flux_capacity:
        baseline["native_flux_capacity"] = native_flux_capacity(
            model, sorted(seeds), manifest, baseline
        )
    else:
        baseline["native_flux_capacity"] = {}

    protein_seeds = _read_yaml(PROTEIN_SEEDS_PATH)
    pharmacology_payload, pharmacology_report = build_pharmacology(
        protein_seeds, manifest, offline=offline, max_records=max_chembl_records
    )

    shutil.copyfile(model_source.path, directory / release_mod.MODEL_FILE)
    _write_json(
        directory / release_mod.CATALOG_FILE,
        {
            "version": raw_catalog.get("version", 1),
            "fragments": fragments,
            "reactions": [reaction.to_dict() for reaction in reactions],
        },
    )
    _write_json(
        directory / release_mod.METABOLITES_FILE,
        {"metabolites": metabolite_records, "report": metabolite_report},
    )
    _write_json(directory / release_mod.BASELINE_FILE, baseline)
    _write_json(
        directory / release_mod.PROTEINS_FILE,
        {
            "proteins": protein_seeds["targets"],
            "panels": protein_seeds["pairs"],
            "cluster_method": "uniprot_family_annotation",
            "cluster_method_note": (
                "MMseqs2 is unavailable on this host; the plan's documented fallback "
                "(UniProt family annotation) is in force and recorded as the weaker method."
            ),
        },
    )
    _write_json(directory / release_mod.PHARMACOLOGY_FILE, pharmacology_payload)

    report = {
        "release": release,
        "rung": str(manifest["rung"]),
        "versions": _versions(),
        "sources": [model_source.to_dict()],
        "model_baseline": {k: v for k, v in baseline.items() if k != "exchange_ids"},
        "metabolites": metabolite_report,
        "catalog": catalog_report,
        "pharmacology": pharmacology_report,
    }
    _write_json(directory / release_mod.BUILD_REPORT_FILE, report)

    lock = manifest.to_dict()
    lock["versions"] = _versions()
    lock["assets"] = {
        "files": [
            {
                "path": name,
                "sha256": release_mod.sha256_file(directory / name),
                "source": model_source.source if name == release_mod.MODEL_FILE else "derived",
                "license": model_source.license
                if name == release_mod.MODEL_FILE
                else "see AVAILABILITY.md",
                "redistributable": name != release_mod.MODEL_FILE,
            }
            for name in sorted(
                (
                    release_mod.MODEL_FILE,
                    release_mod.CATALOG_FILE,
                    release_mod.METABOLITES_FILE,
                    release_mod.BASELINE_FILE,
                    release_mod.PROTEINS_FILE,
                    release_mod.PHARMACOLOGY_FILE,
                    release_mod.BUILD_REPORT_FILE,
                )
            )
        ]
    }
    _write_json(directory / release_mod.MANIFEST_LOCK_FILE, lock)

    checksums = {
        name: release_mod.sha256_file(directory / name)
        for name in sorted(
            (
                release_mod.MODEL_FILE,
                release_mod.CATALOG_FILE,
                release_mod.METABOLITES_FILE,
                release_mod.BASELINE_FILE,
                release_mod.PROTEINS_FILE,
                release_mod.PHARMACOLOGY_FILE,
                release_mod.BUILD_REPORT_FILE,
                release_mod.MANIFEST_LOCK_FILE,
            )
        )
    }
    _write_json(directory / release_mod.CHECKSUMS_FILE, checksums)
    release_mod.load_release.cache_clear()

    return BuildResult(release=release, directory=directory, report=report)
