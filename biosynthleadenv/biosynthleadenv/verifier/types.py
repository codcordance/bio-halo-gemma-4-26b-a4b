"""Verifier data types and the closed set of failure reason codes.

The reason codes are part of the contract: CI asserts the exact
``(check_index, reason_code)`` pair for every known-broken golden case, so a check that
fails for the wrong reason is a test failure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Reason(StrEnum):
    """Every way a submission can fail, plus the infrastructure sentinel."""

    # check 1 — graph integrity
    NO_SUBMISSION = "no_submission"
    UNKNOWN_STARTING_METABOLITE = "unknown_starting_metabolite"
    STARTING_METABOLITE_NOT_CYTOSOLIC = "starting_metabolite_not_cytosolic"
    STARTING_METABOLITE_NOT_ALLOWED = "starting_metabolite_not_allowed"
    STARTING_METABOLITE_UNMAPPED = "starting_metabolite_unmapped"
    UNKNOWN_REACTION_ID = "unknown_reaction_id"
    PATHWAY_TOO_SHORT = "pathway_too_short"
    PATHWAY_TOO_LONG = "pathway_too_long"
    REPLAY_DEAD_END = "replay_dead_end"
    FINAL_SMILES_UNREACHABLE = "final_smiles_unreachable"
    STEP_PRODUCT_MISMATCH = "step_product_mismatch"
    UNPARSABLE_SMILES = "unparsable_smiles"
    STEREO_MISMATCH = "stereo_mismatch"

    # check 2 — atom and charge balance
    ELEMENT_IMBALANCE = "element_imbalance"
    CHARGE_IMBALANCE = "charge_imbalance"
    UNKNOWN_COFACTOR = "unknown_cofactor"

    # check 3 — thermodynamics
    UNCOVERED_ESTIMATE = "uncovered_estimate"
    NET_DG_NOT_NEGATIVE = "net_dg_not_negative"
    STEP_UPHILL_EXCEEDED = "step_uphill_exceeded"

    # check 4 — whole-cell FBA
    LP_NOT_OPTIMAL = "lp_not_optimal"
    BIOMASS_BELOW_FLOOR = "biomass_below_floor"
    DEMAND_FLUX_BELOW_FLOOR = "demand_flux_below_floor"
    MODEL_DIFF_UNEXPECTED = "model_diff_unexpected"

    # check 5 — drug-likeness
    UNSANITIZABLE_PRODUCT = "unsanitizable_product"
    PAINS_ALERT = "pains_alert"
    MW_OUT_OF_RANGE = "mw_out_of_range"
    QED_BELOW_MIN = "qed_below_min"
    LOGP_OUT_OF_RANGE = "logp_out_of_range"

    # check 6 — calibration
    OUT_OF_DISTRIBUTION = "out_of_distribution"
    CALIBRATION_ERROR_EXCEEDED = "calibration_error_exceeded"

    # fixed-target mode
    TARGET_MOLECULE_MISMATCH = "target_molecule_mismatch"

    # not a scientific result
    INFRASTRUCTURE_FAILURE = "infrastructure_failure"


CHECK_NAMES: dict[int, str] = {
    1: "graph_integrity",
    2: "atom_and_charge_balance",
    3: "thermodynamics",
    4: "whole_cell_fba",
    5: "druglikeness",
    6: "calibration",
}


@dataclass(frozen=True)
class Step:
    """One heterologous step of a submitted pathway."""

    rxn_id: str
    product_smiles: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"rxn_id": self.rxn_id}
        if self.product_smiles:
            payload["product_smiles"] = self.product_smiles
        return payload


@dataclass(frozen=True)
class Submission:
    """A terminal submission, exactly as ``emit_biosynthetic_lead`` receives it."""

    starting_bigg_id: str
    pathway: tuple[Step, ...]
    final_smiles: str

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Submission:
        """Build a submission from a tool-call payload, validating shapes only."""
        if not isinstance(payload, dict):
            raise ValueError("submission must be an object")
        steps_raw = payload.get("pathway")
        if not isinstance(steps_raw, list):
            raise ValueError("pathway must be a list of steps")
        steps: list[Step] = []
        for item in steps_raw:
            if isinstance(item, str):
                steps.append(Step(rxn_id=item))
                continue
            if not isinstance(item, dict) or "rxn_id" not in item:
                raise ValueError("each pathway step needs an rxn_id")
            steps.append(
                Step(
                    rxn_id=str(item["rxn_id"]),
                    product_smiles=(
                        str(item["product_smiles"]) if item.get("product_smiles") else None
                    ),
                )
            )
        return cls(
            starting_bigg_id=str(payload.get("starting_bigg_id", "")),
            pathway=tuple(steps),
            final_smiles=str(payload.get("final_smiles", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "starting_bigg_id": self.starting_bigg_id,
            "pathway": [step.to_dict() for step in self.pathway],
            "final_smiles": self.final_smiles,
        }


@dataclass(frozen=True)
class CheckResult:
    """The outcome of one of the six checks."""

    index: int
    passed: bool
    reason: Reason | None = None
    detail: dict[str, Any] = field(default_factory=dict)
    skipped: bool = False

    @property
    def name(self) -> str:
        return CHECK_NAMES[self.index]

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "passed": self.passed,
            "skipped": self.skipped,
            "reason": str(self.reason) if self.reason else None,
            "detail": self.detail,
        }


def passed(index: int, **detail: Any) -> CheckResult:
    """A passing check result."""
    return CheckResult(index=index, passed=True, detail=detail)


def failed(index: int, reason: Reason, **detail: Any) -> CheckResult:
    """A failing check result with its named reason."""
    return CheckResult(index=index, passed=False, reason=reason, detail=detail)


def skipped(index: int, why: str) -> CheckResult:
    """A check that is disabled by the active rung or by fixed-target mode.

    A disabled check passes so it cannot pull an episode into a failure bucket it has no
    opinion about; ``skipped`` marks it so no artifact reads it as evidence.
    """
    return CheckResult(index=index, passed=True, skipped=True, detail={"skipped_because": why})


def not_run(index: int, why: str) -> CheckResult:
    """A check that could not run because an earlier check failed.

    It does not pass — nothing was verified — and it is marked so that a reader can tell
    "did not hold" from "was never evaluated".
    """
    return CheckResult(index=index, passed=False, skipped=True, detail={"not_run_because": why})


@dataclass(frozen=True)
class ReplayStep:
    """One replayed step: what the verifier itself derived, not what was claimed."""

    index: int
    rxn_id: str
    substrate_smiles: str
    product_smiles: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "rxn_id": self.rxn_id,
            "substrate_smiles": self.substrate_smiles,
            "product_smiles": self.product_smiles,
        }


@dataclass(frozen=True)
class VerifierReport:
    """Everything the environment reports for one episode's submission."""

    task_id: str
    submission: Submission | None
    checks: tuple[CheckResult, ...]
    reward: float
    bucket: str
    objective: dict[str, Any]
    diagnostics: dict[str, Any]
    therapeutic_success: bool
    infrastructure_failure: bool
    reason: Reason | None
    rung: str
    release: str
    timings_ms: dict[str, float]

    @property
    def gates(self) -> dict[str, bool]:
        """The six gate booleans, keyed ``check1`` .. ``check6``."""
        return {f"check{result.index}": result.passed for result in self.checks}

    @property
    def metabolic_pass(self) -> bool:
        """Checks 1-4: the physical/metabolic gate."""
        return all(result.passed for result in self.checks if result.index <= 4)

    @property
    def pharmacology_pass(self) -> bool:
        """Checks 5-6: the drug-likeness and calibration gate."""
        return all(result.passed for result in self.checks if result.index >= 5)

    @property
    def first_failure(self) -> CheckResult | None:
        """The lowest-numbered failing check, which is the one that set the bucket."""
        for result in self.checks:
            if not result.passed:
                return result
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "submission": self.submission.to_dict() if self.submission else None,
            "checks": [result.to_dict() for result in self.checks],
            "gates": self.gates,
            "reward": self.reward,
            "bucket": self.bucket,
            "objective": self.objective,
            "diagnostics": self.diagnostics,
            "therapeutic_success": self.therapeutic_success,
            "infrastructure_failure": self.infrastructure_failure,
            "reason": str(self.reason) if self.reason else None,
            "rung": self.rung,
            "release": self.release,
            "timings_ms": self.timings_ms,
            # Plan section 11: pass@1 may never be emitted without its label.
            "pass_at_1_label": "validity_metric_not_therapeutic_success",
        }
