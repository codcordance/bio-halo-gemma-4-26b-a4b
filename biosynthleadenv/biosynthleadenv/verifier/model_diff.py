"""Episode-vs-baseline model diff.

Check 4 is only meaningful if the episode model differs from the frozen wild type by
*exactly* the submitted heterologous steps plus one standardized demand reaction.  Any
other difference — a new exchange, a changed bound, an extra metabolite — is an
infrastructure failure, not a science result, and is reported as such.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cobra


@dataclass(frozen=True)
class ModelSnapshot:
    """The identity of a model: its reactions, metabolites and exchange configuration."""

    reaction_ids: frozenset[str]
    metabolite_ids: frozenset[str]
    exchange_bounds: dict[str, tuple[float, float]] = field(default_factory=dict)

    @classmethod
    def of(cls, model: cobra.Model) -> ModelSnapshot:
        return cls(
            reaction_ids=frozenset(r.id for r in model.reactions),
            metabolite_ids=frozenset(m.id for m in model.metabolites),
            exchange_bounds={
                r.id: (float(r.lower_bound), float(r.upper_bound)) for r in model.exchanges
            },
        )


@dataclass(frozen=True)
class ModelDiff:
    """What changed between the frozen baseline and the episode model."""

    added_reactions: tuple[str, ...]
    removed_reactions: tuple[str, ...]
    added_metabolites: tuple[str, ...]
    removed_metabolites: tuple[str, ...]
    changed_exchanges: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "added_reactions": list(self.added_reactions),
            "removed_reactions": list(self.removed_reactions),
            "added_metabolites": list(self.added_metabolites),
            "removed_metabolites": list(self.removed_metabolites),
            "changed_exchanges": list(self.changed_exchanges),
        }


def diff_models(before: ModelSnapshot, after: ModelSnapshot) -> ModelDiff:
    """Compute the difference between two snapshots."""
    changed = tuple(
        sorted(
            reaction_id
            for reaction_id, bounds in after.exchange_bounds.items()
            if before.exchange_bounds.get(reaction_id) != bounds
        )
        + sorted(set(before.exchange_bounds) - set(after.exchange_bounds))
    )
    return ModelDiff(
        added_reactions=tuple(sorted(after.reaction_ids - before.reaction_ids)),
        removed_reactions=tuple(sorted(before.reaction_ids - after.reaction_ids)),
        added_metabolites=tuple(sorted(after.metabolite_ids - before.metabolite_ids)),
        removed_metabolites=tuple(sorted(before.metabolite_ids - after.metabolite_ids)),
        changed_exchanges=changed,
    )


def assert_expected(
    diff: ModelDiff,
    expected_reactions: set[str],
    expected_metabolites: set[str],
) -> list[str]:
    """Return the list of unexpected differences; empty means the diff is exactly right.

    "No unintended exchange reactions" is enforced literally: the episode model's
    exchange set must equal the frozen wild-type exchange set, bounds included.
    """
    problems: list[str] = []
    unexpected_reactions = set(diff.added_reactions) - expected_reactions
    missing_reactions = expected_reactions - set(diff.added_reactions)
    unexpected_metabolites = set(diff.added_metabolites) - expected_metabolites

    if unexpected_reactions:
        problems.append(f"unexpected added reactions: {sorted(unexpected_reactions)}")
    if missing_reactions:
        problems.append(f"expected reactions absent: {sorted(missing_reactions)}")
    if unexpected_metabolites:
        problems.append(f"unexpected added metabolites: {sorted(unexpected_metabolites)}")
    if diff.removed_reactions:
        problems.append(f"reactions removed from the baseline: {list(diff.removed_reactions)}")
    if diff.removed_metabolites:
        problems.append(f"metabolites removed from the baseline: {list(diff.removed_metabolites)}")
    if diff.changed_exchanges:
        problems.append(
            "exchange set changed, which the export policy forbids: "
            f"{list(diff.changed_exchanges)}"
        )
    return problems
