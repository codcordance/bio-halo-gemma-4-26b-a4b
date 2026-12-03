"""Task assembly: tasks are generated *from* verified solutions.

The order of operations is the plan's cost-ordered filter — graph, balance,
thermodynamics, drug-likeness, calibration, and only then FBA — because FBA costs an
order of magnitude more than the rest and must run on a small surviving set.

A task ships only if at least ``generator.min_reference_solutions_per_task`` distinct
reference solutions clear every active check and both of its thresholds.  "Distinct"
means a different product, or the same product by a different pathway.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from biosynthleadenv.assets.release import AssetRelease
from biosynthleadenv.chem.smiles import inchikey_block
from biosynthleadenv.generate.calibrate import (
    ProductScore,
    decide_rung,
    derive_thresholds,
    measure_ood,
    score_products,
)
from biosynthleadenv.generate.enumeration import Pathway, enumerate_pathways, enumeration_report
from biosynthleadenv.generate.scaffolds import bemis_murcko, merge_similar_scaffolds
from biosynthleadenv.generate.splits import assign_splits, audit_oracle_leakage
from biosynthleadenv.pharmacology.surrogate import SurrogateOracle, TargetPanel
from biosynthleadenv.tasks.records import (
    MODE_DESIGN,
    MODE_FIXED_TARGET,
    PrivateTask,
    PublicTask,
    ReferenceSolution,
    TaskRecord,
)
from biosynthleadenv.verifier.checks import (
    check_balance_all,
    check_druglikeness,
    check_thermodynamics,
)
from biosynthleadenv.verifier.fba import run_fba
from biosynthleadenv.verifier.types import ReplayStep

OBJECTIVE_TEMPLATE = (
    "Design a selective {on_name} lead and the Escherichia coli pathway that makes it. "
    "Start from the native cytosolic metabolite {start}, use at most {max_enzymes} "
    "heterologous enzymes from the catalog, and submit the pathway with "
    "emit_biosynthetic_lead. The product must be potent on {on_name} (predicted pKi at "
    "least {pki_min}), no more than {max_off} on each off-target ({off_names}), "
    "drug-like, and the pathway must keep the cell viable."
)


@dataclass
class _PathwayVerification:
    """Cached metabolic verification of one pathway, independent of any panel."""

    ok: bool
    reason: str | None
    demand_flux: float | None = None
    biomass_fraction: float | None = None


@dataclass
class GenerationResult:
    """The generated task sets and everything measured on the way."""

    tasks: dict[str, list[TaskRecord]] = field(default_factory=dict)
    recovery: list[TaskRecord] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)
    rung: str = "B"
    rung_reason: str = ""


def _replay_steps(pathway: Pathway, starting_smiles: str) -> tuple[ReplayStep, ...]:
    steps: list[ReplayStep] = []
    current = starting_smiles
    for index, (rxn_id, product) in enumerate(
        zip(pathway.rxn_ids, pathway.intermediates, strict=True), 1
    ):
        steps.append(
            ReplayStep(
                index=index, rxn_id=rxn_id, substrate_smiles=current, product_smiles=product
            )
        )
        current = product
    return tuple(steps)


class TaskGenerator:
    """Builds task sets from the frozen release."""

    def __init__(self, release: AssetRelease, manifest: Any):
        self.release = release
        self.manifest = manifest
        self.oracle = SurrogateOracle(release.pharmacology, manifest)
        self._fba_cache: dict[tuple[str, tuple[str, ...]], _PathwayVerification] = {}
        self._model = None
        self._native_index: dict[str, str] | None = None

    @property
    def model(self):
        if self._model is None:
            from biosynthleadenv.assets.model_io import load_model

            self._model = load_model(self.release.model_path)
        return self._model

    @property
    def native_index(self) -> dict[str, str]:
        if self._native_index is None:
            self._native_index = {
                str(record["inchikey_block"]): bigg_id
                for bigg_id, record in self.release.metabolites.items()
                if record["compartment"] == "c"
            }
        return self._native_index

    # ------------------------------------------------------------------ verification
    def verify_metabolic(self, pathway: Pathway) -> _PathwayVerification:
        """Checks 2, 3 and 4 for one pathway, cached by (start, reaction sequence).

        Check 4 runs without the parsimonious secondary minimization here: it leaves the
        objective at its optimum, so every gate decision is identical and generation
        avoids paying for a second LP on thousands of candidates.
        """
        key = (pathway.starting_bigg_id, pathway.rxn_ids)
        cached = self._fba_cache.get(key)
        if cached is not None:
            return cached

        record = self.release.metabolite(pathway.starting_bigg_id)
        if record is None:
            result = _PathwayVerification(False, "starting metabolite unmapped")
            self._fba_cache[key] = result
            return result

        reactions = [self.release.reactions[rxn_id] for rxn_id in pathway.rxn_ids]
        steps = _replay_steps(pathway, record["smiles"])

        balance = check_balance_all(steps, reactions, self.release, self.manifest)
        if not balance.passed:
            result = _PathwayVerification(False, f"check2:{balance.reason}")
            self._fba_cache[key] = result
            return result

        # Check 3 before check 4: it costs nothing and a net-uphill pathway must never
        # become a reference solution, however feasible the LP finds it.
        thermo = check_thermodynamics(reactions, self.manifest)
        if not thermo.passed:
            result = _PathwayVerification(False, f"check3:{thermo.reason}")
            self._fba_cache[key] = result
            return result

        settings = self.manifest["checks"]["fba"]
        try:
            outcome = run_fba(
                self.model,
                reactions,
                steps,
                starting_bigg_id=pathway.starting_bigg_id,
                starting_protonation_delta_h=int(record["protonation_delta_h"]),
                native_index=self.native_index,
                baseline_biomass=float(self.release.baseline["wild_type_biomass"]),
                biomass_reaction_id=str(self.release.baseline["biomass_reaction"]),
                manifest=self.manifest,
                parsimonious_override=False,
            )
        except Exception as exc:  # noqa: BLE001 - recorded as a generation failure
            result = _PathwayVerification(False, f"fba_error:{type(exc).__name__}")
            self._fba_cache[key] = result
            return result

        if outcome.unexpected:
            result = _PathwayVerification(False, "model_diff_unexpected")
        elif outcome.status != "optimal":
            result = _PathwayVerification(False, f"lp:{outcome.status}")
        elif outcome.biomass_fraction < float(settings["min_biomass_fraction"]):
            result = _PathwayVerification(False, "biomass_below_floor")
        elif outcome.demand_flux < float(settings["min_demand_flux_mmol_gdw_hr"]):
            result = _PathwayVerification(False, "demand_flux_below_floor")
        else:
            result = _PathwayVerification(
                True,
                None,
                demand_flux=outcome.demand_flux,
                biomass_fraction=outcome.biomass_fraction,
            )
        self._fba_cache[key] = result
        return result

    # -------------------------------------------------------------------- generation
    def generate(
        self,
        *,
        max_depth: int | None = None,
        node_cap: int | None = None,
        max_fba_per_panel: int = 60,
        max_tasks_per_panel: int = 40,
    ) -> GenerationResult:
        """Enumerate, calibrate, assemble and split."""
        generator_settings = self.manifest["generator"]
        depth = max_depth or int(generator_settings["max_depth"])
        cap = node_cap or int(generator_settings["enumeration_node_cap"])

        pathways = list(
            enumerate_pathways(self.release, max_depth=depth, node_cap=cap, covered_only=True)
        )
        report: dict[str, Any] = {
            "enumeration": enumeration_report(self.release, pathways, covered_only=True)
        }

        routes: dict[str, list[Pathway]] = {}
        for pathway in pathways:
            routes.setdefault(pathway.block, []).append(pathway)

        # Drug-likeness is a product-level filter and runs before anything per-panel.
        druglike: dict[str, str] = {}
        druglike_failures: dict[str, int] = {}
        for block, candidates in routes.items():
            smiles = candidates[0].final_smiles
            result = check_druglikeness(smiles, self.manifest)
            if result.passed:
                druglike[block] = smiles
            else:
                reason = str(result.reason)
                druglike_failures[reason] = druglike_failures.get(reason, 0) + 1
        report["druglikeness_filter"] = {
            "products_in": len(routes),
            "products_passing": len(druglike),
            "failures_by_reason": dict(sorted(druglike_failures.items())),
        }

        panels = self.release.pharmacology["panels"]
        scored: dict[str, list[ProductScore]] = {}
        ood: dict[str, Any] = {}
        for pair_id, panel_record in sorted(panels.items()):
            panel = TargetPanel(
                on_target=str(panel_record["on_target"]),
                off_targets=tuple(str(x) for x in panel_record["off_targets"]),
            )
            scores = score_products(self.oracle, panel, druglike)
            scored[pair_id] = scores
            ood[pair_id] = measure_ood(scores)

        pooled = [score for scores in scored.values() for score in scores]
        pooled_ood = measure_ood(pooled)
        rung, rung_reason = decide_rung(pooled_ood.get("ood_fraction"), self.manifest)
        relative = rung == "B-prime"
        report["ood"] = {
            "per_panel": ood,
            "pooled": pooled_ood,
            "rung_decision": {"rung": rung, "reason": rung_reason},
        }

        result = GenerationResult(rung=rung, rung_reason=rung_reason)
        all_tasks: list[TaskRecord] = []
        per_panel_report: dict[str, Any] = {}

        for pair_id, panel_record in sorted(panels.items()):
            tasks, panel_report = self._tasks_for_panel(
                pair_id,
                panel_record,
                scored[pair_id],
                routes,
                relative=relative,
                max_fba=max_fba_per_panel,
                max_tasks=max_tasks_per_panel,
            )
            all_tasks.extend(tasks)
            per_panel_report[pair_id] = panel_report

        report["panels"] = per_panel_report
        report["fba_verifications"] = {
            "pathways_checked": len(self._fba_cache),
            "pathways_passing": sum(1 for v in self._fba_cache.values() if v.ok),
            "failures_by_reason": _count_reasons(self._fba_cache),
            "note": (
                "Check 4 ran without the parsimonious secondary minimization, which does "
                "not change any gate decision; the verifier applies it for uniqueness."
            ),
        }

        self._split_tasks(all_tasks, result, report)
        result.report = report
        return result

    def generate_recovery(
        self,
        *,
        max_fba: int = 120,
        node_cap: int | None = None,
    ) -> tuple[list[TaskRecord], dict[str, Any]]:
        """Known-hit recovery tasks.

        A product whose InChIKey first block matches a real ChEMBL active for one of the
        panel's on-targets, reachable in ``recovery_min_steps``..``recovery_max_steps``.
        Reaching five steps needs the verifier-authoritative override, so those tasks
        carry ``max_foreign_enzymes: 5`` in ``private`` and the fraction that need it is
        published.
        """
        settings = self.manifest["generator"]
        depth = int(settings["recovery_max_steps"])
        minimum_steps = int(settings["recovery_min_steps"])
        cap = node_cap or int(settings["enumeration_node_cap"])

        pathways = list(
            enumerate_pathways(self.release, max_depth=depth, node_cap=cap, covered_only=True)
        )
        routes: dict[str, list[Pathway]] = {}
        for pathway in pathways:
            if minimum_steps <= pathway.depth <= depth:
                routes.setdefault(pathway.block, []).append(pathway)

        actives: dict[str, dict[str, Any]] = {}
        for target_id, record in self.release.pharmacology["targets"].items():
            for smiles, pki in zip(record["ligands"], record["pki"], strict=True):
                if not _safe_block(smiles):
                    continue
                block = inchikey_block(smiles)
                if block in routes:
                    actives.setdefault(block, {}).setdefault(target_id, float(pki))

        panels = self.release.pharmacology["panels"]
        proteins = {p["target_id"]: p for p in self.release.proteins}
        tasks: list[TaskRecord] = []
        budget = max_fba
        needing_override = 0
        report: dict[str, Any] = {
            "enumeration": enumeration_report(self.release, pathways, covered_only=True),
            "known_hit_products": len(actives),
            "candidates": sorted(actives),
        }

        relative = str(self.manifest["rung"]) == "B-prime"
        calibration_limit = float(
            self.manifest["checks"]["calibration"][
                "max_emosaic_rel_err" if relative else "max_emosaic_abs_err"
            ]
        )
        rejected: dict[str, int] = {}

        for block, hits in sorted(actives.items()):
            for pair_id, panel_record in sorted(panels.items()):
                on_target = str(panel_record["on_target"])
                if on_target not in hits:
                    continue
                solutions: list[ReferenceSolution] = []
                panel = TargetPanel(
                    on_target=on_target,
                    off_targets=tuple(str(x) for x in panel_record["off_targets"]),
                )
                # A recovery task is still a six-check task: its reference solutions have
                # to clear drug-likeness and the calibration gate like any other, or the
                # task would ship unsolvable.
                sample = routes[block][0].final_smiles
                druglike = check_druglikeness(sample, self.manifest)
                scores = score_products(self.oracle, panel, {block: sample})
                clears_pharmacology = bool(
                    druglike.passed
                    and scores
                    and scores[0].passes_calibration(
                        relative=relative, limit=calibration_limit
                    )
                )
                if not clears_pharmacology:
                    # A real active that the Rung-B substitute cannot score confidently
                    # still makes a sound recovery task — in fixed-target mode, where the
                    # gates are checks 1-4 plus an exact match and pharmacology is off.
                    # Emitting it that way keeps the known-hit set usable and keeps the
                    # five-step override path exercised, without pretending the
                    # pharmacology gate was cleared.
                    rejected[
                        f"{block}:{'druglikeness' if not druglike.passed else 'calibration'}"
                    ] = 1
                for pathway in routes[block][:3]:
                    if budget <= 0:
                        break
                    verification = self.verify_metabolic(pathway)
                    budget -= 1
                    if not verification.ok:
                        continue
                    predictions = self.oracle.predict_panel(panel, pathway.final_smiles)
                    max_off = max(
                        (predictions[t].pki for t in panel.off_targets), default=0.0
                    )
                    solutions.append(
                        ReferenceSolution(
                            starting_bigg_id=pathway.starting_bigg_id,
                            rxn_ids=pathway.rxn_ids,
                            final_smiles=pathway.final_smiles,
                            inchikey_block=block,
                            selectivity_margin=hits[on_target] - max_off,
                            on_target_pki=hits[on_target],
                            max_off_target_pki=max_off,
                            demand_flux=verification.demand_flux,
                            scaffold=bemis_murcko(pathway.final_smiles),
                        )
                    )
                if len(solutions) < int(settings["min_reference_solutions_per_task"]):
                    continue
                needed = max(len(s.rxn_ids) for s in solutions)
                default_budget = int(
                    self.manifest["checks"]["max_foreign_enzymes_default"]
                )
                budget_enzymes = max(default_budget, needed)
                if needed > int(self.manifest["checks"]["max_foreign_enzymes_default"]):
                    needing_override += 1
                measured = hits[on_target]
                off_cap = max(s.max_off_target_pki for s in solutions)
                task = self._make_task(
                    pair_id=pair_id,
                    panel_record=panel_record,
                    start=solutions[0].starting_bigg_id,
                    scaffold=solutions[0].scaffold or "",
                    solutions=tuple(solutions),
                    pki_min=round(measured, 4),
                    off_max=round(off_cap, 4),
                    max_enzymes=budget_enzymes,
                )
                # The id must not name the split: a task id travels into observations, and
                # "which split am I in" is private.
                recovery_id = f"{task.task_id}-hit-{block[:8].lower()}"
                recovered = TaskRecord(
                    task_id=recovery_id,
                    public=PublicTask.from_dict(
                        {**task.public.to_dict(), "task_id": recovery_id}
                    ),
                    private=PrivateTask.from_dict(
                        {**task.private.to_dict(), "split": "recovery"}
                    ),
                )
                if not clears_pharmacology:
                    recovered = make_fixed_target_task(
                        recovered,
                        target_smiles=solutions[0].final_smiles,
                        manifest=self.manifest,
                    )
                    recovered = TaskRecord(
                        task_id=recovery_id,
                        public=PublicTask.from_dict(
                            {**recovered.public.to_dict(), "task_id": recovery_id}
                        ),
                        private=PrivateTask.from_dict(
                            {**recovered.private.to_dict(), "split": "recovery"}
                        ),
                    )
                tasks.append(recovered)
                _ = proteins  # identity lookups happen inside _make_task

        report["tasks"] = len(tasks)
        report["known_hits_rejected_by_check"] = dict(sorted(rejected.items()))
        report["tasks_needing_five_step_override"] = needing_override
        report["five_step_override_fraction"] = (
            round(needing_override / len(tasks), 4) if tasks else None
        )
        report["fba_budget_remaining"] = budget
        return tasks, report

    def _tasks_for_panel(
        self,
        pair_id: str,
        panel_record: dict[str, Any],
        scores: list[ProductScore],
        routes: dict[str, list[Pathway]],
        *,
        relative: bool,
        max_fba: int,
        max_tasks: int,
    ) -> tuple[list[TaskRecord], dict[str, Any]]:
        """Build every task for one protein panel."""
        manifest = self.manifest
        thresholds = derive_thresholds(scores, manifest, relative=relative)
        limit = float(
            manifest["checks"]["calibration"][
                "max_emosaic_rel_err" if relative else "max_emosaic_abs_err"
            ]
        )
        eligible = [s for s in scores if s.passes_calibration(relative=relative, limit=limit)]

        report: dict[str, Any] = {
            "thresholds": thresholds,
            "scored": len(scores),
            "calibration_eligible": len(eligible),
        }
        if thresholds["target_pki_min"] is None:
            report["skipped"] = thresholds["reason"]
            return [], report

        pki_min = float(thresholds["target_pki_min"])
        off_max = float(thresholds["max_off_pki"])
        qualified = [
            s for s in eligible if s.on_pki >= pki_min and s.max_off_pki <= off_max
        ]
        report["threshold_qualified"] = len(qualified)

        by_scaffold: dict[str, list[ProductScore]] = {}
        for score in qualified:
            by_scaffold.setdefault(bemis_murcko(score.smiles), []).append(score)
        merge = merge_similar_scaffolds(
            list(by_scaffold),
            tanimoto_max=float(manifest["generator"]["scaffold_tanimoto_max"]),
        )
        grouped: dict[str, list[ProductScore]] = {}
        for scaffold, members in by_scaffold.items():
            grouped.setdefault(merge[scaffold], []).extend(members)
        report["scaffold_groups"] = len(grouped)

        minimum = int(manifest["generator"]["min_reference_solutions_per_task"])
        max_enzymes_default = int(manifest["checks"]["max_foreign_enzymes_default"])
        tasks: list[TaskRecord] = []
        fba_budget = max_fba
        skipped_for_references = 0

        for scaffold, members in sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0])):
            if len(tasks) >= max_tasks:
                break
            # A task is one (panel, scaffold group, starting metabolite).  The start is
            # part of the brief the agent is given and the verifier enforces it, so two
            # tasks that differ only in it are genuinely different synthesis problems —
            # not the same problem counted twice.
            by_start: dict[str, list[ReferenceSolution]] = {}
            for score in sorted(members, key=lambda s: (-s.selectivity, s.block)):
                for pathway in routes.get(score.block, [])[:2]:
                    if fba_budget <= 0:
                        break
                    if len(pathway.rxn_ids) > max_enzymes_default:
                        continue
                    verification = self.verify_metabolic(pathway)
                    fba_budget -= 1
                    if not verification.ok:
                        continue
                    by_start.setdefault(pathway.starting_bigg_id, []).append(
                        ReferenceSolution(
                            starting_bigg_id=pathway.starting_bigg_id,
                            rxn_ids=pathway.rxn_ids,
                            final_smiles=pathway.final_smiles,
                            inchikey_block=score.block,
                            selectivity_margin=score.selectivity,
                            on_target_pki=score.on_pki,
                            max_off_target_pki=score.max_off_pki,
                            demand_flux=verification.demand_flux,
                            scaffold=scaffold,
                        )
                    )

            for start, solutions in sorted(by_start.items()):
                if len(solutions) < minimum:
                    skipped_for_references += 1
                    continue
                if len(tasks) >= max_tasks:
                    break
                tasks.append(
                    self._make_task(
                        pair_id=pair_id,
                        panel_record=panel_record,
                        start=start,
                        scaffold=scaffold,
                        solutions=tuple(solutions[:6]),
                        pki_min=pki_min,
                        off_max=off_max,
                        max_enzymes=max_enzymes_default,
                    )
                )

        report["tasks"] = len(tasks)
        report["scaffold_starts_below_reference_minimum"] = skipped_for_references
        report["fba_budget_remaining"] = fba_budget
        return tasks, report

    def _make_task(
        self,
        *,
        pair_id: str,
        panel_record: dict[str, Any],
        start: str,
        scaffold: str,
        solutions: tuple[ReferenceSolution, ...],
        pki_min: float,
        off_max: float,
        max_enzymes: int,
    ) -> TaskRecord:
        proteins = {p["target_id"]: p for p in self.release.proteins}
        on_target = proteins[str(panel_record["on_target"])]
        off_targets = tuple(proteins[str(t)] for t in panel_record["off_targets"])
        needed = max(len(solution.rxn_ids) for solution in solutions)
        budget = max(max_enzymes, needed)

        scaffold_id = inchikey_block(scaffold) if scaffold else "acyclic"
        task_id = f"bsl-{pair_id}-{start}-{scaffold_id[:10]}".lower()

        public = PublicTask(
            task_id=task_id,
            mode=MODE_DESIGN,
            on_target=_public_protein(on_target),
            off_targets=tuple(_public_protein(p) for p in off_targets),
            advertised_target_pki_min=pki_min,
            advertised_max_off_pki=off_max,
            advertised_max_foreign_enzymes=budget,
            # The brief names the starting metabolite, and PrivateTask.allowed_starts is
            # what the verifier reads: "design this from that precursor" is the task.
            starting_candidates=(start,),
            max_tool_calls=int(self.manifest["session"]["max_tool_calls"]),
            rung=str(self.manifest["rung"]),
            objective=OBJECTIVE_TEMPLATE.format(
                start=start,
                on_name=on_target["name"],
                max_enzymes=budget,
                pki_min=pki_min,
                max_off=off_max,
                off_names=", ".join(p["name"] for p in off_targets),
            ),
        )
        private = PrivateTask(
            split="unassigned",
            pair_id=pair_id,
            target_pki_min=pki_min,
            max_off_pki=off_max,
            max_foreign_enzymes=budget,
            reference_solutions=solutions,
            allowed_starts=(start,),
            scaffold_ids=(scaffold_id,),
            cluster_ids=tuple(
                sorted({str(on_target["cluster"]), *(str(p["cluster"]) for p in off_targets)})
            ),
        )
        return TaskRecord(task_id=task_id, public=public, private=private)

    def _split_tasks(
        self,
        tasks: list[TaskRecord],
        result: GenerationResult,
        report: dict[str, Any],
    ) -> None:
        """Assign splits over scaffold x protein-cluster groups and record the outcome."""
        group_sizes: dict[tuple[str, str], int] = {}
        for task in tasks:
            group = (task.private.scaffold_ids[0], task.private.cluster_ids[0])
            group_sizes[group] = group_sizes.get(group, 0) + 1

        assignment = assign_splits(group_sizes, self.manifest)
        by_split: dict[str, list[TaskRecord]] = {"train": [], "val": [], "test": []}
        for task in tasks:
            group = (task.private.scaffold_ids[0], task.private.cluster_ids[0])
            split = assignment.group_to_split[group]
            private = PrivateTask.from_dict(
                {
                    **task.private.to_dict(),
                    "split": split,
                    "underpowered": assignment.underpowered.get(split, False),
                    "ood_fraction_at_generation": report["ood"]["pooled"].get("ood_fraction"),
                }
            )
            by_split[split].append(
                TaskRecord(task_id=task.task_id, public=task.public, private=private)
            )

        result.tasks = by_split
        reference_blocks = {
            target_id: {
                inchikey_block(smiles)
                for smiles in record["ligands"][:2000]
                if _safe_block(smiles)
            }
            for target_id, record in self.release.pharmacology["targets"].items()
        }
        report["splits"] = assignment.report
        report["oracle_leakage"] = audit_oracle_leakage(
            {
                split: [
                    solution.inchikey_block
                    for task in split_tasks
                    for solution in task.private.reference_solutions
                ]
                for split, split_tasks in by_split.items()
            },
            reference_blocks,
        )


def _public_protein(record: dict[str, Any]) -> dict[str, Any]:
    """The agent-visible projection of a protein: identity, never cluster or provenance."""
    return {
        "target_id": record["target_id"],
        "uniprot": record["uniprot"],
        "name": record["name"],
    }


def _count_reasons(cache: dict[Any, _PathwayVerification]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for verification in cache.values():
        if verification.ok:
            continue
        counts[verification.reason or "unknown"] = (
            counts.get(verification.reason or "unknown", 0) + 1
        )
    return dict(sorted(counts.items()))


def _safe_block(smiles: str) -> bool:
    try:
        inchikey_block(smiles)
    except Exception:  # noqa: BLE001 - a ChEMBL SMILES we cannot key is skipped
        return False
    return True


def make_fixed_target_task(
    task: TaskRecord,
    *,
    target_smiles: str,
    manifest: Any,
) -> TaskRecord:
    """Derive the fixed-target variant of a design task.

    Checks 1-4 plus an exact target-molecule match; ``score_pharmacology`` and checks 5
    and 6 are disabled.  This is the mode that makes external retrosynthesis baselines
    loadable, and the mode rung C would ship in.
    """
    block = inchikey_block(target_smiles)
    public = PublicTask.from_dict(
        {
            **task.public.to_dict(),
            "task_id": f"{task.task_id}-fixed",
            "mode": MODE_FIXED_TARGET,
            "target_molecule_smiles": target_smiles,
            "objective": (
                "Reproduce the given target molecule in Escherichia coli using at most "
                f"{task.private.max_foreign_enzymes} heterologous catalog enzymes. "
                "Pharmacology scoring is disabled in this mode; the product must match "
                "the target exactly by connectivity."
            ),
        }
    )
    # Only routes that make *this* molecule are reference solutions for a fixed-target
    # task; a different product is a different task in this mode.
    matching = [
        solution.to_dict()
        for solution in task.private.reference_solutions
        if solution.inchikey_block == block
    ]
    # The variant keeps its source split: a fixed-target task is a different *mode* of the
    # same task, not a different held-out set, so scaffold and cluster isolation must
    # still hold for it.  Keeping the labels distinct also stops the public `mode` value
    # from doubling as a private split label.
    private = PrivateTask.from_dict(
        {
            **task.private.to_dict(),
            "target_inchikey_block": block,
            "reference_solutions": matching,
        }
    )
    return TaskRecord(task_id=public.task_id, public=public, private=private)
