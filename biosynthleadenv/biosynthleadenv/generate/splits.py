"""Split assignment with scaffold and protein-cluster isolation.

Neither a Bemis-Murcko scaffold group nor a protein cluster may cross a split boundary,
so splits are assigned by greedy bin-packing over ``scaffold x protein-cluster`` groups.
Achieved sizes are reported against the manifest's targets and never padded; a split
below its floor is emitted with ``underpowered: true``, which the eval runner propagates
into every artifact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class SplitAssignment:
    """Which group goes to which split, and what that achieved."""

    group_to_split: dict[tuple[str, str], str]
    achieved: dict[str, int]
    underpowered: dict[str, bool]
    report: dict[str, Any]


def assign_splits(
    group_sizes: dict[tuple[str, str], int],
    manifest: Any,
) -> SplitAssignment:
    """Greedy bin-packing of ``(scaffold_group, protein_cluster)`` groups into splits.

    Groups are visited largest-first (ties broken by sorted key, so the result is
    deterministic) and placed into whichever split is furthest below its target share.
    """
    settings = manifest["generator"]
    targets = {split: int(settings["target_sizes"][split]) for split in SPLITS}
    total_target = sum(targets.values()) or 1
    shares = {split: targets[split] / total_target for split in SPLITS}

    assignment: dict[tuple[str, str], str] = {}
    achieved = dict.fromkeys(SPLITS, 0)

    ordered = sorted(group_sizes.items(), key=lambda item: (-item[1], item[0]))
    for group, size in ordered:
        placed = sum(achieved.values())
        deficits = {
            split: shares[split] * (placed + size) - achieved[split] for split in SPLITS
        }
        split = max(SPLITS, key=lambda name: (deficits[name], -targets[name], name))
        assignment[group] = split
        achieved[split] += size

    floors = {split: int(settings["floors"].get(split, 0)) for split in SPLITS}
    underpowered = {
        split: achieved[split] < floors.get(split, 0) for split in SPLITS
    }
    report = {
        "targets": targets,
        "achieved": dict(achieved),
        "floors": floors,
        "underpowered": underpowered,
        "groups": len(group_sizes),
        "policy": (
            "greedy bin-packing over scaffold x protein-cluster groups; neither crosses a "
            "split boundary. Achieved sizes are reported, never padded."
        ),
    }
    return SplitAssignment(
        group_to_split=assignment,
        achieved=dict(achieved),
        underpowered=underpowered,
        report=report,
    )


def audit_oracle_leakage(
    task_products: dict[str, list[str]],
    reference_ligand_blocks: dict[str, set[str]],
) -> dict[str, Any]:
    """Publish the overlap between task products and the oracle's own training ligands.

    Oracle-side leakage inflates pass rates by construction and is invisible to
    split-level auditing: a product that *is* a reference ligand gets a confident,
    well-calibrated prediction for the wrong reason.  This reports it rather than
    silently benefiting from it.
    """
    all_reference = (
        set().union(*reference_ligand_blocks.values()) if reference_ligand_blocks else set()
    )
    per_split: dict[str, Any] = {}
    for split, blocks in task_products.items():
        overlap = [block for block in blocks if block in all_reference]
        per_split[split] = {
            "products": len(blocks),
            "in_oracle_reference_set": len(overlap),
            "fraction": round(len(overlap) / len(blocks), 4) if blocks else None,
            "examples": sorted(overlap)[:10],
        }
    return {
        "method": "InChIKey first block against the frozen ChEMBL reference ligands",
        "per_split": per_split,
        "note": (
            "A product that is itself a reference ligand is predicted confidently because "
            "the oracle has seen it, not because the design is good. Reported so that any "
            "pass rate can be read with it in view."
        ),
    }
