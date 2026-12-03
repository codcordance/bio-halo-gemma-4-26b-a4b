"""The task record: a structural separation between what the agent sees and what the
verifier knows.

The verifier reads thresholds and the enzyme budget from :class:`PrivateTask` and never
from agent input.  :class:`PublicTask` carries an *echo* of those numbers under
``advertised_*`` names so the Turn-0 payload can state the brief — information only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

MODE_DESIGN = "design"
MODE_FIXED_TARGET = "fixed_target"


@dataclass(frozen=True)
class ReferenceSolution:
    """A verified solution the task was generated from.

    Its existence is the task's solvability proof, which is why a zero score on a split
    is unambiguously a model or integration result and never an unsolvable-environment
    result.
    """

    starting_bigg_id: str
    rxn_ids: tuple[str, ...]
    final_smiles: str
    inchikey_block: str
    selectivity_margin: float
    on_target_pki: float
    max_off_target_pki: float
    demand_flux: float | None = None
    scaffold: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "starting_bigg_id": self.starting_bigg_id,
            "rxn_ids": list(self.rxn_ids),
            "final_smiles": self.final_smiles,
            "inchikey_block": self.inchikey_block,
            "selectivity_margin": self.selectivity_margin,
            "on_target_pki": self.on_target_pki,
            "max_off_target_pki": self.max_off_target_pki,
            "demand_flux": self.demand_flux,
            "scaffold": self.scaffold,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ReferenceSolution:
        return cls(
            starting_bigg_id=str(payload["starting_bigg_id"]),
            rxn_ids=tuple(str(x) for x in payload["rxn_ids"]),
            final_smiles=str(payload["final_smiles"]),
            inchikey_block=str(payload["inchikey_block"]),
            selectivity_margin=float(payload["selectivity_margin"]),
            on_target_pki=float(payload["on_target_pki"]),
            max_off_target_pki=float(payload["max_off_target_pki"]),
            demand_flux=(
                float(payload["demand_flux"]) if payload.get("demand_flux") is not None else None
            ),
            scaffold=payload.get("scaffold"),
        )


@dataclass(frozen=True)
class PublicTask:
    """Exactly the Turn-0 payload."""

    task_id: str
    mode: str
    on_target: dict[str, Any]
    off_targets: tuple[dict[str, Any], ...]
    advertised_target_pki_min: float
    advertised_max_off_pki: float
    advertised_max_foreign_enzymes: int
    starting_candidates: tuple[str, ...]
    max_tool_calls: int
    rung: str
    objective: str
    target_molecule_smiles: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "task_id": self.task_id,
            "mode": self.mode,
            "on_target": self.on_target,
            "off_targets": list(self.off_targets),
            "advertised_target_pki_min": self.advertised_target_pki_min,
            "advertised_max_off_pki": self.advertised_max_off_pki,
            "advertised_max_foreign_enzymes": self.advertised_max_foreign_enzymes,
            "starting_candidates": list(self.starting_candidates),
            "max_tool_calls": self.max_tool_calls,
            "rung": self.rung,
            "objective": self.objective,
        }
        if self.target_molecule_smiles:
            payload["target_molecule_smiles"] = self.target_molecule_smiles
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PublicTask:
        return cls(
            task_id=str(payload["task_id"]),
            mode=str(payload.get("mode", MODE_DESIGN)),
            on_target=dict(payload["on_target"]),
            off_targets=tuple(dict(x) for x in payload["off_targets"]),
            advertised_target_pki_min=float(payload["advertised_target_pki_min"]),
            advertised_max_off_pki=float(payload["advertised_max_off_pki"]),
            advertised_max_foreign_enzymes=int(payload["advertised_max_foreign_enzymes"]),
            starting_candidates=tuple(str(x) for x in payload["starting_candidates"]),
            max_tool_calls=int(payload["max_tool_calls"]),
            rung=str(payload["rung"]),
            objective=str(payload["objective"]),
            target_molecule_smiles=payload.get("target_molecule_smiles"),
        )


@dataclass(frozen=True)
class PrivateTask:
    """Verifier-authoritative task data.  Never serialized into an observation."""

    split: str
    pair_id: str
    target_pki_min: float
    max_off_pki: float
    max_foreign_enzymes: int
    reference_solutions: tuple[ReferenceSolution, ...]
    # Verifier-authoritative list of legal starting metabolites.  Empty means "any mapped
    # cytosolic metabolite", which is what a task with no starting constraint allows.
    allowed_starts: tuple[str, ...] = ()
    scaffold_ids: tuple[str, ...] = ()
    cluster_ids: tuple[str, ...] = ()
    underpowered: bool = False
    ood_fraction_at_generation: float | None = None
    oracle_leakage: dict[str, Any] = field(default_factory=dict)
    target_inchikey_block: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "pair_id": self.pair_id,
            "target_pki_min": self.target_pki_min,
            "max_off_pki": self.max_off_pki,
            "max_foreign_enzymes": self.max_foreign_enzymes,
            "reference_solutions": [s.to_dict() for s in self.reference_solutions],
            "allowed_starts": list(self.allowed_starts),
            "scaffold_ids": list(self.scaffold_ids),
            "cluster_ids": list(self.cluster_ids),
            "underpowered": self.underpowered,
            "ood_fraction_at_generation": self.ood_fraction_at_generation,
            "oracle_leakage": self.oracle_leakage,
            "target_inchikey_block": self.target_inchikey_block,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PrivateTask:
        return cls(
            split=str(payload["split"]),
            pair_id=str(payload["pair_id"]),
            target_pki_min=float(payload["target_pki_min"]),
            max_off_pki=float(payload["max_off_pki"]),
            max_foreign_enzymes=int(payload["max_foreign_enzymes"]),
            reference_solutions=tuple(
                ReferenceSolution.from_dict(x) for x in payload["reference_solutions"]
            ),
            allowed_starts=tuple(str(x) for x in payload.get("allowed_starts", ())),
            scaffold_ids=tuple(str(x) for x in payload.get("scaffold_ids", ())),
            cluster_ids=tuple(str(x) for x in payload.get("cluster_ids", ())),
            underpowered=bool(payload.get("underpowered", False)),
            ood_fraction_at_generation=payload.get("ood_fraction_at_generation"),
            oracle_leakage=dict(payload.get("oracle_leakage", {})),
            target_inchikey_block=payload.get("target_inchikey_block"),
        )


@dataclass(frozen=True)
class TaskRecord:
    """One task: its public brief and its private ground truth."""

    task_id: str
    public: PublicTask
    private: PrivateTask

    @property
    def mode(self) -> str:
        return self.public.mode

    @property
    def panel(self) -> tuple[str, tuple[str, ...]]:
        """``(on_target_id, off_target_ids)``."""
        return (
            str(self.public.on_target["target_id"]),
            tuple(str(x["target_id"]) for x in self.public.off_targets),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "public": self.public.to_dict(),
            "private": self.private.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TaskRecord:
        return cls(
            task_id=str(payload["task_id"]),
            public=PublicTask.from_dict(payload["public"]),
            private=PrivateTask.from_dict(payload["private"]),
        )


def public_view(task: TaskRecord) -> dict[str, Any]:
    """The only path from a task to an observation."""
    return task.public.to_dict()
