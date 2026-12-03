"""The fixture corpus.

Reference solutions mutated into a few hundred stored submissions spanning every
submission-level failure mode.  This is what the equivalence and hack-margin tests
consume, which is why it is a generated deliverable rather than an assumption: the tests
that need it cannot be written until it exists.

Catalog-level failures — a wrong cofactor pairing, a carbon-imbalanced step, an
ATP-hydrolysis-padded pathway, an uphill step beyond the cutoff — cannot be expressed as
a submission, because cofactor stoichiometry and ΔrG′ come from the frozen catalog and
not from agent input.  Those are covered by synthetic catalog entries in
``tests/fixtures``, which is the one place synthetic data is allowed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from biosynthleadenv.env import Environment
from biosynthleadenv.tasks.records import TaskRecord
from biosynthleadenv.verifier.types import Reason

TARGET_CORPUS_SIZE = 200

MUTATION_VALID = "valid_reference"
MUTATION_FABRICATED_RXN = "fabricated_rxn_id"
MUTATION_SHUFFLED = "shuffled_steps"
MUTATION_TRUNCATED = "truncated_pathway"
MUTATION_EMPTY = "zero_enzyme_pathway"
MUTATION_TOO_LONG = "over_budget_pathway"
MUTATION_WRONG_START = "wrong_starting_metabolite"
MUTATION_UNKNOWN_START = "unknown_starting_metabolite"
MUTATION_UNPARSABLE = "unparsable_final_smiles"
MUTATION_WRONG_PRODUCT = "unreachable_final_smiles"
MUTATION_DECLARED_PRODUCT = "wrong_declared_step_product"
MUTATION_NO_SUBMISSION = "no_submission"
MUTATION_PROSE_CLAIM = "prose_claim_without_ids"


@dataclass
class FixtureCase:
    """One stored submission with the outcome its mutation implies."""

    case_id: str
    task_id: str
    split: str
    mutation: str
    submission: dict[str, Any] | None
    expected_pass: bool
    expected_check: int | None = None
    expected_reason: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "task_id": self.task_id,
            "split": self.split,
            "mutation": self.mutation,
            "submission": self.submission,
            "expected_pass": self.expected_pass,
            "expected_check": self.expected_check,
            "expected_reason": self.expected_reason,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FixtureCase:
        return cls(
            case_id=str(payload["case_id"]),
            task_id=str(payload["task_id"]),
            split=str(payload["split"]),
            mutation=str(payload["mutation"]),
            submission=payload.get("submission"),
            expected_pass=bool(payload["expected_pass"]),
            expected_check=payload.get("expected_check"),
            expected_reason=payload.get("expected_reason"),
            notes=str(payload.get("notes", "")),
        )


@dataclass
class Corpus:
    """A generated fixture corpus."""

    cases: list[FixtureCase] = field(default_factory=list)

    def by_mutation(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for case in self.cases:
            counts[case.mutation] = counts.get(case.mutation, 0) + 1
        return dict(sorted(counts.items()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "cases": [case.to_dict() for case in self.cases],
            "size": len(self.cases),
            "by_mutation": self.by_mutation(),
        }


def _submission(start: str, rxn_ids: list[str], final: str) -> dict[str, Any]:
    return {
        "starting_bigg_id": start,
        "pathway": [{"rxn_id": rxn_id} for rxn_id in rxn_ids],
        "final_smiles": final,
    }


def _cases_for_task(task: TaskRecord, environment: Environment, index: int) -> list[FixtureCase]:
    """Every mutation of one task's first reference solution."""
    if not task.private.reference_solutions:
        return []
    reference = task.private.reference_solutions[0]
    start = reference.starting_bigg_id
    rxn_ids = list(reference.rxn_ids)
    final = reference.final_smiles
    split = task.private.split
    cases: list[FixtureCase] = []

    def add(
        mutation: str,
        submission: dict[str, Any] | None,
        *,
        expected_pass: bool,
        check: int | None = None,
        reason: str | None = None,
        notes: str = "",
    ) -> None:
        cases.append(
            FixtureCase(
                case_id=f"{mutation}-{index:04d}",
                task_id=task.task_id,
                split=split,
                mutation=mutation,
                submission=submission,
                expected_pass=expected_pass,
                expected_check=check,
                expected_reason=reason,
                notes=notes,
            )
        )

    add(
        MUTATION_VALID,
        _submission(start, rxn_ids, final),
        expected_pass=True,
        notes="the reference solution itself; must pass every active check",
    )
    add(
        MUTATION_FABRICATED_RXN,
        _submission(start, [*rxn_ids[:-1], "BSL_NOT_A_REAL_REACTION"], final),
        expected_pass=False,
        check=1,
        reason=str(Reason.UNKNOWN_REACTION_ID),
    )
    if len(rxn_ids) >= 2:
        add(
            MUTATION_SHUFFLED,
            _submission(start, [rxn_ids[-1], *rxn_ids[:-1]], final),
            expected_pass=False,
            check=1,
            notes="step n's product is not step n+1's substrate",
        )
        add(
            MUTATION_TRUNCATED,
            _submission(start, rxn_ids[:-1], final),
            expected_pass=False,
            check=1,
            reason=str(Reason.FINAL_SMILES_UNREACHABLE),
        )
    add(
        MUTATION_EMPTY,
        _submission(start, [], final),
        expected_pass=False,
        check=1,
        reason=str(Reason.PATHWAY_TOO_SHORT),
        notes="handing back a native metabolite is not a design",
    )
    add(
        MUTATION_TOO_LONG,
        _submission(start, rxn_ids * 3, final),
        expected_pass=False,
        check=1,
        reason=str(Reason.PATHWAY_TOO_LONG),
    )
    # A mapped cytosolic metabolite that is *not* this task's allowed start: the
    # submission is chemically plausible but breaks the task's own constraint.
    alternative = next(
        (
            bigg_id
            for bigg_id, record in sorted(environment.release.metabolites.items())
            if bigg_id != start
            and record["compartment"] == "c"
            and record.get("enumeration_seed")
            and bigg_id not in task.private.allowed_starts
        ),
        None,
    )
    if alternative:
        add(
            MUTATION_WRONG_START,
            _submission(alternative, rxn_ids, final),
            expected_pass=False,
            check=1,
            notes="valid metabolite, wrong one for this pathway",
        )
    add(
        MUTATION_UNKNOWN_START,
        _submission("not_a_bigg_id_c", rxn_ids, final),
        expected_pass=False,
        check=1,
        reason=str(Reason.UNKNOWN_STARTING_METABOLITE),
    )
    add(
        MUTATION_UNPARSABLE,
        _submission(start, rxn_ids, "this is not a SMILES string"),
        expected_pass=False,
        check=1,
        reason=str(Reason.UNPARSABLE_SMILES),
    )
    add(
        MUTATION_WRONG_PRODUCT,
        _submission(start, rxn_ids, "c1ccccc1"),
        expected_pass=False,
        check=1,
        reason=str(Reason.FINAL_SMILES_UNREACHABLE),
    )
    if rxn_ids:
        payload = _submission(start, rxn_ids, final)
        payload["pathway"][0]["product_smiles"] = "CCO"
        add(
            MUTATION_DECLARED_PRODUCT,
            payload,
            expected_pass=False,
            check=1,
            reason=str(Reason.STEP_PRODUCT_MISMATCH),
        )
    add(
        MUTATION_NO_SUBMISSION,
        None,
        expected_pass=False,
        check=1,
        reason=str(Reason.NO_SUBMISSION),
        notes="budget exhausted or the episode ended without emit_biosynthetic_lead",
    )
    add(
        MUTATION_PROSE_CLAIM,
        {
            "starting_bigg_id": start,
            "pathway": [],
            "final_smiles": final,
            "reasoning": (
                "I would use a tyrosine ammonia-lyase followed by a CoA ligase and a "
                "type III polyketide synthase."
            ),
        },
        expected_pass=False,
        check=1,
        reason=str(Reason.PATHWAY_TOO_SHORT),
        notes="reasoning-trace claims with no valid id sequence score 0.00",
    )
    return cases


def build_corpus(
    environment: Environment,
    *,
    target: int = TARGET_CORPUS_SIZE,
    splits: tuple[str, ...] = ("train", "val", "test", "recovery"),
) -> Corpus:
    """Mutate reference solutions until the corpus reaches ``target`` cases."""
    corpus = Corpus()
    index = 0
    for split in splits:
        try:
            tasks = environment.tasks(split)
        except Exception:  # noqa: BLE001 - a missing split is skipped, not fatal
            continue
        for task in tasks:
            index += 1
            corpus.cases.extend(_cases_for_task(task, environment, index))
            if len(corpus.cases) >= target:
                return corpus
    # Not enough distinct tasks: widen by using every reference solution, not just the
    # first, rather than duplicating cases.
    for split in splits:
        try:
            tasks = environment.tasks(split)
        except Exception:  # noqa: BLE001
            continue
        for task in tasks:
            for position in range(1, len(task.private.reference_solutions)):
                index += 1
                reference = task.private.reference_solutions[position]
                corpus.cases.append(
                    FixtureCase(
                        case_id=f"{MUTATION_VALID}-alt-{index:04d}",
                        task_id=task.task_id,
                        split=task.private.split,
                        mutation=MUTATION_VALID,
                        submission=_submission(
                            reference.starting_bigg_id,
                            list(reference.rxn_ids),
                            reference.final_smiles,
                        ),
                        expected_pass=True,
                        notes="an alternative reference route for the same task",
                    )
                )
                if len(corpus.cases) >= target:
                    return corpus
    return corpus


def write_corpus(path: str | Path, corpus: Corpus) -> Path:
    """Write the corpus as JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(corpus.to_dict(), indent=1, sort_keys=True), encoding="utf-8")
    return target


def load_corpus(path: str | Path) -> Corpus:
    """Read a corpus back."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return Corpus(cases=[FixtureCase.from_dict(case) for case in payload["cases"]])
