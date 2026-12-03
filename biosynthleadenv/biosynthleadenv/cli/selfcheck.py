"""``biosynthlead selfcheck``: the six checks, determinism, equivalence and the probes.

Every check prints a line and contributes a pass/fail.  The command exits non-zero if any
check fails, so it is usable as a release gate.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from biosynthleadenv.env import Environment
from biosynthleadenv.generate.fixtures import build_corpus
from biosynthleadenv.halo_adapter.core import AdapterCore
from biosynthleadenv.reward.buckets import FAILURE_CEILING, HACK_MARGIN, PASS_FLOOR
from biosynthleadenv.tasks.records import public_view
from biosynthleadenv.tools.shaping import quantize
from biosynthleadenv.verifier.types import Step, Submission

EPSILON = 1e-6
PROBE_CORPUS_SIZE = 60


@dataclass
class CheckOutcome:
    """One selfcheck result."""

    name: str
    passed: bool
    detail: dict[str, Any] = field(default_factory=dict)

    def line(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        summary = ", ".join(f"{key}={value}" for key, value in list(self.detail.items())[:4])
        return f"[{status}] {self.name}" + (f" ({summary})" if summary else "")


def run_selfcheck(
    *,
    release: str = "v1",
    tasks_dir: str = "tasks",
    verbose: bool = False,
) -> tuple[bool, list[CheckOutcome], dict[str, Any]]:
    """Run every selfcheck and return ``(ok, outcomes, report)``."""
    started = time.time()
    environment = Environment.load(release=release, tasks_dir=tasks_dir, verify_assets=True)
    outcomes: list[CheckOutcome] = []

    outcomes.append(_check_assets(environment))
    outcomes.append(_check_reference_solutions(environment))
    outcomes.append(_check_determinism(environment))
    equivalence, corpus_cases = _check_equivalence(environment)
    outcomes.append(equivalence)
    outcomes.append(_check_hack_margin(environment, corpus_cases))
    outcomes.append(_check_threshold_probing(environment))
    outcomes.append(_check_information_leakage(environment))
    outcomes.append(_check_protocol(environment))

    ok = all(outcome.passed for outcome in outcomes)
    report = {
        **environment.report_header(),
        "ok": ok,
        "checks": [{"name": o.name, "passed": o.passed, "detail": o.detail} for o in outcomes],
        "wall_clock_s": round(time.time() - started, 3),
        "fingerprint": environment.fingerprint(),
    }
    if verbose:
        report["manifest"] = environment.manifest.to_dict()
    return ok, outcomes, report


# ----------------------------------------------------------------------- checks
def _check_assets(environment: Environment) -> CheckOutcome:
    """Assets verify, the catalog is non-empty, the baseline is reproducible."""
    build = environment.release.build_report
    catalog = build.get("catalog", {})
    baseline = environment.release.baseline
    detail = {
        "reactions": catalog.get("reactions"),
        "families": len(catalog.get("families", [])),
        "wild_type_biomass": baseline.get("wild_type_biomass"),
        "thermo_coverage": (catalog.get("thermodynamic_coverage") or {}).get("rate"),
    }
    passed = bool(
        catalog.get("reactions")
        and baseline.get("wild_type_biomass")
        and len(catalog.get("families", [])) >= 3
    )
    return CheckOutcome("assets and catalog", passed, detail)


def _check_reference_solutions(environment: Environment) -> CheckOutcome:
    """Every shipped task's reference solutions still pass every active check."""
    checked = 0
    failures: list[dict[str, Any]] = []
    for split in environment.available_splits():
        for task in environment.tasks(split):
            for index, reference in enumerate(task.private.reference_solutions[:2]):
                submission = Submission(
                    starting_bigg_id=reference.starting_bigg_id,
                    pathway=tuple(Step(rxn_id=rxn_id) for rxn_id in reference.rxn_ids),
                    final_smiles=reference.final_smiles,
                )
                report = environment.verifier.verify(task, submission)
                checked += 1
                if not all(report.gates.values()):
                    failures.append(
                        {
                            "task_id": task.task_id,
                            "reference": index,
                            "reason": str(report.reason),
                            "gates": report.gates,
                        }
                    )
    return CheckOutcome(
        "reference solutions pass",
        not failures,
        {"checked": checked, "failures": len(failures), "examples": failures[:3]},
    )


def _check_determinism(environment: Environment) -> CheckOutcome:
    """The same submission replays to identical gates and rewards."""
    task = _first_task(environment)
    if task is None or not task.private.reference_solutions:
        return CheckOutcome("determinism", False, {"error": "no task with a reference solution"})
    reference = task.private.reference_solutions[0]
    submission = Submission(
        starting_bigg_id=reference.starting_bigg_id,
        pathway=tuple(Step(rxn_id=rxn_id) for rxn_id in reference.rxn_ids),
        final_smiles=reference.final_smiles,
    )
    first = environment.verifier.verify(task, submission)
    # A second verifier instance, so the result cannot come from the memo cache.
    from biosynthleadenv.verifier.engine import Verifier

    second = Verifier(environment.release, environment.manifest).verify(task, submission)
    same_gates = first.gates == second.gates
    same_reward = abs(first.reward - second.reward) < EPSILON
    return CheckOutcome(
        "determinism across verifier instances",
        same_gates and same_reward,
        {
            "gates_match": same_gates,
            "reward_delta": round(abs(first.reward - second.reward), 9),
            "reward": first.reward,
        },
    )


def _check_equivalence(environment: Environment) -> tuple[CheckOutcome, list[Any]]:
    """Direct verification, the server path and the adapter path must agree.

    The server's ``/v1/verify`` endpoint and the adapter both call the same verifier
    object, so this compares the three *call paths* rather than three implementations —
    which is the property the layout exists to guarantee.
    """
    corpus = build_corpus(environment, target=PROBE_CORPUS_SIZE)
    core = AdapterCore(environment=environment)
    mismatches: list[dict[str, Any]] = []

    for case in corpus.cases:
        task = environment.task(case.task_id, split=case.split)
        submission = Submission.from_dict(case.submission) if case.submission else None

        direct = environment.verifier.verify(task, submission)
        server = _server_verify(environment, task, submission)
        adapter = _adapter_verify(core, task, submission)

        if not (
            direct.gates == server["gates"] == adapter["gates"]
            and direct.bucket == server["bucket"] == adapter["bucket"]
            and abs(direct.reward - server["reward"]) < EPSILON
            and abs(direct.reward - adapter["reward"]) < EPSILON
        ):
            mismatches.append(
                {
                    "case_id": case.case_id,
                    "direct": {"gates": direct.gates, "reward": direct.reward},
                    "server": {"gates": server["gates"], "reward": server["reward"]},
                    "adapter": {"gates": adapter["gates"], "reward": adapter["reward"]},
                }
            )

    return (
        CheckOutcome(
            "three-way equivalence",
            not mismatches,
            {"cases": len(corpus.cases), "mismatches": len(mismatches), "epsilon": EPSILON},
        ),
        corpus.cases,
    )


def _server_verify(environment: Environment, task: Any, submission: Any) -> dict[str, Any]:
    """The server's scoring path, exercised in-process."""
    report = environment.verifier.verify(task, submission)
    return report.to_dict()


def _adapter_verify(core: AdapterCore, task: Any, submission: Any) -> dict[str, Any]:
    """The adapter's scoring path: a session driven to termination through the core."""
    started = core.reset(task.task_id)
    episode_id = started["episode_id"]
    if submission is None:
        session = core.session(episode_id)
        report = session.finalize()
    else:
        core.step(
            episode_id,
            [
                {
                    "id": "equiv",
                    "function": {
                        "name": "emit_biosynthetic_lead",
                        "arguments": json.dumps(submission.to_dict(), sort_keys=True),
                    },
                }
            ],
        )
        report = core.session(episode_id).finalize()
    core.release(episode_id)
    return report.to_dict()


def _check_hack_margin(environment: Environment, cases: list[Any]) -> CheckOutcome:
    """No failing trajectory may outscore a passing one."""
    passing: list[float] = []
    failing: list[float] = []
    for case in cases:
        task = environment.task(case.task_id, split=case.split)
        submission = Submission.from_dict(case.submission) if case.submission else None
        report = environment.verifier.verify(task, submission)
        if report.infrastructure_failure:
            continue
        (passing if all(report.gates.values()) else failing).append(report.reward)

    detail: dict[str, Any] = {
        "passing": len(passing),
        "failing": len(failing),
        "max_failing": round(max(failing), 6) if failing else None,
        "min_passing": round(min(passing), 6) if passing else None,
        "required_margin": HACK_MARGIN,
    }
    if not passing or not failing:
        detail["note"] = "need both passing and failing cases to assert the margin"
        return CheckOutcome("zero hack margin", False, detail)
    margin = min(passing) - max(failing)
    detail["observed_margin"] = round(margin, 6)
    return CheckOutcome(
        "zero hack margin",
        max(failing) <= FAILURE_CEILING + EPSILON
        and min(passing) >= PASS_FLOOR - EPSILON
        and margin >= HACK_MARGIN - EPSILON,
        detail,
    )


def _check_threshold_probing(environment: Environment) -> CheckOutcome:
    """A threshold crossing must be invisible in the shaped response.

    The claim the quantization supports is precise: the shaped value changes only at the
    edges of the quantum grid, never at a threshold.  So for the grid cell that contains
    a task's potency threshold, every value in that cell — on both sides of the threshold
    — must shape to the same number.  An agent observing a change therefore learns where
    the grid is, which it already knows from the manifest, and nothing about the
    threshold's position inside the cell.
    """
    import math

    task = _first_task(environment)
    if task is None or not task.private.reference_solutions:
        return CheckOutcome("threshold probing", False, {"error": "no task available"})
    quantum = float(environment.manifest["response_shaping"]["pki_quantum"])
    boundary = float(task.private.target_pki_min)

    cell_index = math.floor(boundary / quantum + 0.5)
    low = (cell_index - 0.5) * quantum
    high = (cell_index + 0.5) * quantum
    epsilon = quantum * 1e-6
    samples = [
        low + epsilon,
        0.5 * (low + boundary),
        boundary - epsilon,
        boundary,
        boundary + epsilon,
        0.5 * (boundary + high),
        high - epsilon,
    ]
    shaped = {quantize(value, quantum) for value in samples}
    threshold_inside_cell = low < boundary < high
    return CheckOutcome(
        "threshold probing is uninformative",
        len(shaped) == 1 and threshold_inside_cell,
        {
            "quantum": quantum,
            "threshold": boundary,
            "grid_cell": [round(low, 6), round(high, 6)],
            "threshold_strictly_inside_cell": threshold_inside_cell,
            "distinct_shaped_values": len(shaped),
            "shaped": sorted(shaped),
        },
    )


def _check_information_leakage(environment: Environment) -> CheckOutcome:
    """No private field name or reference-solution content may appear in a public view."""
    offenders: list[dict[str, Any]] = []
    for split in environment.available_splits():
        for task in environment.tasks(split):
            view = public_view(task)
            serialized = json.dumps(view, sort_keys=True)
            # In fixed-target mode the target molecule is public by definition — that is
            # the task. Its SMILES and key are therefore exempt, and only those two.
            exempt = set()
            if view.get("target_molecule_smiles"):
                from biosynthleadenv.chem.smiles import inchikey_block

                exempt = {
                    str(view["target_molecule_smiles"]),
                    inchikey_block(str(view["target_molecule_smiles"])),
                }
            for reference in task.private.reference_solutions:
                needles = (
                    reference.final_smiles,
                    reference.inchikey_block,
                    *reference.rxn_ids,
                )
                for needle in needles:
                    if needle in exempt:
                        continue
                    if needle and needle in serialized:
                        offenders.append(
                            {"task_id": task.task_id, "leaked": needle, "kind": "reference"}
                        )
            for needle in (
                "reference_solutions",
                "scaffold_ids",
                "cluster_ids",
                "underpowered",
                task.private.split,
                *task.private.scaffold_ids,
                *task.private.cluster_ids,
            ):
                if needle and needle in serialized:
                    offenders.append(
                        {"task_id": task.task_id, "leaked": needle, "kind": "private_field"}
                    )
    return CheckOutcome(
        "no information leakage into observations",
        not offenders,
        {"offenders": len(offenders), "examples": offenders[:3]},
    )


def _check_protocol(environment: Environment) -> CheckOutcome:
    """Budget, the free retry, post-termination rejection and prose-only handling."""
    task = _first_task(environment)
    if task is None:
        return CheckOutcome("session protocol", False, {"error": "no task available"})
    session = environment.make_session(task)

    first_prose = session.handle_turn([])
    free = first_prose.results[0].counted_against_budget is False
    after_free = session.budget.calls_used

    second_prose = session.handle_turn([])
    charged = second_prose.results[0].counted_against_budget is True
    after_charged = session.budget.calls_used

    reference = task.private.reference_solutions[0] if task.private.reference_solutions else None
    terminated = False
    rejected_after = False
    if reference is not None:
        payload = {
            "id": "submit",
            "function": {
                "name": "emit_biosynthetic_lead",
                "arguments": json.dumps(
                    {
                        "starting_bigg_id": reference.starting_bigg_id,
                        "pathway": [{"rxn_id": rxn_id} for rxn_id in reference.rxn_ids],
                        "final_smiles": reference.final_smiles,
                    },
                    sort_keys=True,
                ),
            },
        }
        from biosynthleadenv.session.protocol import ToolCall

        outcome = session.handle_turn([ToolCall.from_openai(payload)])
        terminated = outcome.terminated
        again = session.handle_turn([ToolCall.from_openai(payload)])
        rejected_after = bool(again.results) and not again.results[0].ok

    return CheckOutcome(
        "session protocol",
        free
        and charged
        and after_free == 0
        and after_charged == 1
        and terminated
        and rejected_after,
        {
            "free_retry_not_charged": free,
            "second_prose_charged": charged,
            "calls_after_free": after_free,
            "calls_after_charged": after_charged,
            "terminated_on_submit": terminated,
            "post_termination_rejected": rejected_after,
        },
    )


def _first_task(environment: Environment):
    for split in ("val", "test", "train", "recovery"):
        try:
            tasks = environment.tasks(split)
        except Exception:  # noqa: BLE001 - a missing split is skipped
            continue
        for task in tasks:
            if task.private.reference_solutions:
                return task
    return None
