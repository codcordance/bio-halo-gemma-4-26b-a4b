"""The verifier: run the six checks in order and produce one episode report.

Importable with no server, tool layer or Halo in the dependency graph.  Results are
cached by release version, manifest digest, task id and canonical submission, so the
same submission replays to identical gate decisions within and across processes.
"""

from __future__ import annotations

import json
import time
from typing import Any

from biosynthleadenv.assets.model_io import load_model
from biosynthleadenv.assets.release import AssetRelease, load_release
from biosynthleadenv.chem.smiles import inchikey_block
from biosynthleadenv.manifest import default_manifest, manifest_digest
from biosynthleadenv.pharmacology.surrogate import (
    PharmacologyError,
    Prediction,
    SurrogateOracle,
    TargetPanel,
)
from biosynthleadenv.reward.score import RewardBreakdown, score_episode
from biosynthleadenv.tasks.records import MODE_FIXED_TARGET, TaskRecord
from biosynthleadenv.verifier.checks import (
    check_balance_all,
    check_calibration,
    check_druglikeness,
    check_fba,
    check_graph,
    check_thermodynamics,
)
from biosynthleadenv.verifier.types import (
    CheckResult,
    Reason,
    Submission,
    VerifierReport,
    failed,
    not_run,
    skipped,
)

RUNG_WITHOUT_PHARMACOLOGY = frozenset({"C"})
CACHE_LIMIT = 4096


class VerifierError(RuntimeError):
    """Raised when the verifier cannot run at all (a release or model problem)."""


class Verifier:
    """Scores submissions against one asset release and one manifest."""

    def __init__(self, release: AssetRelease, manifest: Any):
        self.release = release
        self.manifest = manifest
        self.manifest_digest = manifest_digest(manifest)
        self._model = None
        self._oracle: SurrogateOracle | None = None
        self._native_index: dict[str, str] | None = None
        self._cache: dict[str, VerifierReport] = {}

    # ---------------------------------------------------------------- lazy resources
    @property
    def model(self):
        """The frozen metabolic model; loaded once per process and never mutated."""
        if self._model is None:
            self._model = load_model(self.release.model_path)
        return self._model

    @property
    def oracle(self) -> SurrogateOracle:
        """The pharmacology oracle for the active rung."""
        if self._oracle is None:
            self._oracle = SurrogateOracle(self.release.pharmacology, self.manifest)
        return self._oracle

    @property
    def native_index(self) -> dict[str, str]:
        """InChIKey first block -> cytosolic BiGG id, for native-pool reuse in FBA."""
        if self._native_index is None:
            index: dict[str, str] = {}
            for bigg_id, record in self.release.metabolites.items():
                if record["compartment"] != "c":
                    continue
                index.setdefault(str(record["inchikey_block"]), bigg_id)
            self._native_index = index
        return self._native_index

    @property
    def pharmacology_enabled(self) -> bool:
        """False under rung C, where checks 5 and 6 are disabled by design."""
        return str(self.manifest["rung"]) not in RUNG_WITHOUT_PHARMACOLOGY

    # ---------------------------------------------------------------------- scoring
    def verify(self, task: TaskRecord, submission: Submission | None) -> VerifierReport:
        """Score one submission against one task."""
        key = self._cache_key(task, submission)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        report = self._verify_uncached(task, submission)
        if len(self._cache) < CACHE_LIMIT:
            self._cache[key] = report
        return report

    def _cache_key(self, task: TaskRecord, submission: Submission | None) -> str:
        payload = {
            "release": self.release.release,
            "manifest": self.manifest_digest,
            "task": task.task_id,
            "submission": submission.to_dict() if submission else None,
        }
        return json.dumps(payload, sort_keys=True)

    def _verify_uncached(
        self, task: TaskRecord, submission: Submission | None
    ) -> VerifierReport:
        timings: dict[str, float] = {}
        diagnostics: dict[str, Any] = {"task_mode": task.mode, "rung": str(self.manifest["rung"])}
        fixed_target = task.mode == MODE_FIXED_TARGET
        use_pharmacology = self.pharmacology_enabled and not fixed_target

        started = time.perf_counter()
        result1, replay, reactions = check_graph(
            submission,
            self.release,
            self.manifest,
            max_foreign_enzymes=task.private.max_foreign_enzymes,
            allowed_starts=task.private.allowed_starts,
        )
        timings["check1"] = _elapsed_ms(started)

        if result1.passed and fixed_target:
            result1 = self._apply_fixed_target(result1, replay, task)

        if not result1.passed or replay is None or submission is None:
            checks = (result1, *(not_run(index, "check 1 failed") for index in range(2, 7)))
            return self._finalize(task, submission, checks, diagnostics, timings, None, None)

        started = time.perf_counter()
        result2 = check_balance_all(
            replay.steps,
            reactions,
            self.release,
            self.manifest,
            starting_protonation_delta_h=int(
                (self.release.metabolite(submission.starting_bigg_id) or {}).get(
                    "protonation_delta_h", 0
                )
            ),
        )
        timings["check2"] = _elapsed_ms(started)
        if not result2.passed:
            checks = (
                result1,
                result2,
                *(not_run(index, "check 2 failed") for index in range(3, 7)),
            )
            return self._finalize(task, submission, checks, diagnostics, timings, None, None)

        started = time.perf_counter()
        result3 = check_thermodynamics(reactions, self.manifest)
        timings["check3"] = _elapsed_ms(started)
        if not result3.passed:
            checks = (
                result1,
                result2,
                result3,
                *(not_run(index, "check 3 failed") for index in range(4, 7)),
            )
            return self._finalize(task, submission, checks, diagnostics, timings, None, None)

        started = time.perf_counter()
        result4, fba = check_fba(
            self.model,
            replay.steps,
            reactions,
            self.release,
            self.manifest,
            starting_bigg_id=submission.starting_bigg_id,
            native_index=self.native_index,
        )
        timings["check4"] = _elapsed_ms(started)
        if fba is not None:
            diagnostics["fba"] = fba.to_dict()
        if not result4.passed:
            checks = (
                result1,
                result2,
                result3,
                result4,
                *(not_run(index, "check 4 failed") for index in range(5, 7)),
            )
            return self._finalize(task, submission, checks, diagnostics, timings, fba, None)

        final_smiles = replay.final_product or submission.final_smiles
        if not use_pharmacology:
            why = (
                "fixed-target mode: score_pharmacology and checks 5-6 are disabled"
                if fixed_target
                else f"rung {self.manifest['rung']}: pharmacology assets unavailable"
            )
            checks = (result1, result2, result3, result4, skipped(5, why), skipped(6, why))
            return self._finalize(task, submission, checks, diagnostics, timings, fba, None)

        started = time.perf_counter()
        result5 = check_druglikeness(final_smiles, self.manifest)
        timings["check5"] = _elapsed_ms(started)

        on_target, off_targets = task.panel
        panel = TargetPanel(on_target=on_target, off_targets=off_targets)
        started = time.perf_counter()
        result6, predictions = check_calibration(final_smiles, panel, self.oracle, self.manifest)
        timings["check6"] = _elapsed_ms(started)
        if predictions:
            diagnostics["pharmacology"] = {
                target_id: prediction.to_dict() for target_id, prediction in predictions.items()
            }

        checks = (result1, result2, result3, result4, result5, result6)
        return self._finalize(task, submission, checks, diagnostics, timings, fba, predictions)

    def _apply_fixed_target(
        self,
        result1: CheckResult,
        replay: Any,
        task: TaskRecord,
    ) -> CheckResult:
        """In fixed-target mode the replayed product must be the requested molecule."""
        required = task.private.target_inchikey_block
        produced = inchikey_block(replay.final_product) if replay and replay.steps else None
        if required and produced != required:
            return failed(
                1,
                Reason.TARGET_MOLECULE_MISMATCH,
                required_target_block=required,
                produced_block=produced,
            )
        return result1

    # --------------------------------------------------------------------- assembly
    def _finalize(
        self,
        task: TaskRecord,
        submission: Submission | None,
        checks: tuple[CheckResult, ...],
        diagnostics: dict[str, Any],
        timings: dict[str, float],
        fba: Any,
        predictions: dict[str, Prediction] | None,
    ) -> VerifierReport:
        metabolic_pass = all(r.passed for r in checks if r.index <= 4)
        pharmacology_pass = all(r.passed for r in checks if r.index >= 5)
        infrastructure = any(
            r.reason in (Reason.INFRASTRUCTURE_FAILURE, Reason.MODEL_DIFF_UNEXPECTED)
            for r in checks
        )

        selectivity: float | None = None
        on_pki: float | None = None
        max_off_pki: float | None = None
        if predictions:
            on_target, off_targets = task.panel
            on_pki = predictions[on_target].pki
            if off_targets:
                max_off_pki = max(predictions[target].pki for target in off_targets)
                selectivity = on_pki - max_off_pki
            else:
                selectivity = on_pki
        elif metabolic_pass and pharmacology_pass:
            # Pharmacology is disabled for this task; the selectivity term drops out and
            # the artifact says so rather than implying a measured zero.
            selectivity = 0.0
            diagnostics["selectivity_source"] = "disabled_no_pharmacology"

        breakdown: RewardBreakdown = score_episode(
            metabolic_pass=metabolic_pass,
            pharmacology_pass=pharmacology_pass,
            infrastructure=infrastructure,
            selectivity=selectivity,
            demand_flux=(fba.demand_flux if fba is not None else None),
            enzyme_count=(len(submission.pathway) if submission else None),
            max_enzymes=task.private.max_foreign_enzymes,
            manifest=self.manifest,
        )

        therapeutic = False
        if predictions and metabolic_pass and pharmacology_pass:
            therapeutic = (
                on_pki is not None
                and on_pki >= task.private.target_pki_min
                and (max_off_pki is None or max_off_pki <= task.private.max_off_pki)
            )
        elif not predictions:
            diagnostics["therapeutic_success_note"] = (
                "undefined without the pharmacology oracle (fixed-target mode or rung C)"
            )

        diagnostics["thresholds_applied"] = {
            "target_pki_min": task.private.target_pki_min,
            "max_off_pki": task.private.max_off_pki,
            "max_foreign_enzymes": task.private.max_foreign_enzymes,
            "allowed_starts": list(task.private.allowed_starts),
            "source": "frozen_task_record",
        }
        diagnostics["underpowered_split"] = task.private.underpowered

        first_failure = next((r for r in checks if not r.passed), None)
        return VerifierReport(
            task_id=task.task_id,
            submission=submission,
            checks=checks,
            reward=breakdown.reward,
            bucket=breakdown.bucket,
            objective=breakdown.to_dict(),
            diagnostics=diagnostics,
            therapeutic_success=therapeutic,
            infrastructure_failure=infrastructure,
            reason=first_failure.reason if first_failure else None,
            rung=str(self.manifest["rung"]),
            release=self.release.release,
            timings_ms=timings,
        )


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 3)


def verify_submission(
    task: TaskRecord,
    submission: Submission | None,
    *,
    release: str = "v1",
    manifest: Any | None = None,
) -> VerifierReport:
    """Convenience entry point: load the release and score one submission."""
    try:
        asset_release = load_release(release)
    except Exception as exc:  # noqa: BLE001 - surfaced as a verifier error
        raise VerifierError(str(exc)) from exc
    return Verifier(asset_release, manifest or default_manifest()).verify(task, submission)


__all__ = ["PharmacologyError", "Verifier", "VerifierError", "verify_submission"]
