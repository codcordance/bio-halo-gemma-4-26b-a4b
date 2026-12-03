"""Check 1 — graph integrity.

The starting metabolite must exist in iML1515 and be cytosolic and structurally mapped;
every ``rxn_id`` must exist in the frozen catalog; the pathway length must lie between
``min_pathway_length`` and the task's enzyme budget; and independent replay must
reproduce ``final_smiles``.  A zero-enzyme submission — handing back a native metabolite
— fails here, which is what pins it to the 0.00 reward tier.
"""

from __future__ import annotations

from typing import Any

from biosynthleadenv.assets.catalog_compile import CompiledReaction
from biosynthleadenv.assets.release import AssetRelease
from biosynthleadenv.chem.smiles import ChemError, sanitize_ok
from biosynthleadenv.verifier.replay import ReplayResult, replay_pathway
from biosynthleadenv.verifier.types import CheckResult, Reason, Submission, failed, passed


def check_graph(
    submission: Submission | None,
    release: AssetRelease,
    manifest: Any,
    *,
    max_foreign_enzymes: int,
    allowed_starts: tuple[str, ...] = (),
) -> tuple[CheckResult, ReplayResult | None, list[CompiledReaction]]:
    """Validate ids and lengths, then replay.  Returns the replay for later checks."""
    index = 1
    if submission is None:
        return failed(index, Reason.NO_SUBMISSION), None, []

    checks = manifest["checks"]
    minimum = int(checks["min_pathway_length"])

    record = release.metabolite(submission.starting_bigg_id)
    if record is None:
        if submission.starting_bigg_id in _all_model_ids(release):
            return (
                failed(
                    index,
                    Reason.STARTING_METABOLITE_UNMAPPED,
                    starting_bigg_id=submission.starting_bigg_id,
                    note="present in iML1515 but without a validated structure",
                ),
                None,
                [],
            )
        return (
            failed(
                index,
                Reason.UNKNOWN_STARTING_METABOLITE,
                starting_bigg_id=submission.starting_bigg_id,
            ),
            None,
            [],
        )
    # The starting constraint is read from the frozen task record, never from the agent's
    # own claim about what the task allows.
    if allowed_starts and submission.starting_bigg_id not in allowed_starts:
        return (
            failed(
                index,
                Reason.STARTING_METABOLITE_NOT_ALLOWED,
                starting_bigg_id=submission.starting_bigg_id,
                allowed_starts=list(allowed_starts),
            ),
            None,
            [],
        )
    if record["compartment"] != "c":
        return (
            failed(
                index,
                Reason.STARTING_METABOLITE_NOT_CYTOSOLIC,
                starting_bigg_id=submission.starting_bigg_id,
                compartment=record["compartment"],
            ),
            None,
            [],
        )

    if len(submission.pathway) < minimum:
        return (
            failed(
                index,
                Reason.PATHWAY_TOO_SHORT,
                length=len(submission.pathway),
                min_pathway_length=minimum,
                note="a native metabolite with no heterologous chemistry is not a design",
            ),
            None,
            [],
        )
    if len(submission.pathway) > max_foreign_enzymes:
        return (
            failed(
                index,
                Reason.PATHWAY_TOO_LONG,
                length=len(submission.pathway),
                max_foreign_enzymes=max_foreign_enzymes,
            ),
            None,
            [],
        )

    reactions: list[CompiledReaction] = []
    for step in submission.pathway:
        reaction = release.reaction(step.rxn_id)
        if reaction is None:
            return (
                failed(index, Reason.UNKNOWN_REACTION_ID, rxn_id=step.rxn_id),
                None,
                [],
            )
        reactions.append(reaction)

    if not submission.final_smiles or not sanitize_ok(submission.final_smiles):
        return (
            failed(index, Reason.UNPARSABLE_SMILES, final_smiles=submission.final_smiles),
            None,
            reactions,
        )
    for step in submission.pathway:
        if step.product_smiles and not sanitize_ok(step.product_smiles):
            return (
                failed(
                    index,
                    Reason.UNPARSABLE_SMILES,
                    rxn_id=step.rxn_id,
                    product_smiles=step.product_smiles,
                ),
                None,
                reactions,
            )

    try:
        replay = replay_pathway(
            record["smiles"],
            reactions,
            [step.product_smiles for step in submission.pathway],
            submission.final_smiles,
        )
    except ChemError as exc:
        return (
            failed(index, Reason.UNPARSABLE_SMILES, error=str(exc)),
            None,
            reactions,
        )

    if not replay.ok:
        return (
            failed(index, replay.reason or Reason.REPLAY_DEAD_END, **replay.detail),
            replay,
            reactions,
        )

    return (
        passed(
            index,
            length=len(submission.pathway),
            max_foreign_enzymes=max_foreign_enzymes,
            starting_bigg_id=submission.starting_bigg_id,
            allowed_starts=list(allowed_starts),
            replay=[step.to_dict() for step in replay.steps],
            stereo_gated_steps=[r.rxn_id for r in reactions if r.stereo_defined],
        ),
        replay,
        reactions,
    )


def _all_model_ids(release: AssetRelease) -> set[str]:
    """Metabolite ids the frozen model has, including structurally unmapped ones."""
    return set(release.baseline.get("all_metabolite_ids", ())) or set(release.metabolites)
