"""Loading a built asset release.

A release is a directory of frozen JSON files plus the metabolic model.  Everything the
verifier needs at run time comes from here; nothing is fetched, computed or guessed at
verification time.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from biosynthleadenv.assets.catalog_compile import CompiledReaction
from biosynthleadenv.assets.paths import release_dir

CHECKSUMS_FILE = "CHECKSUMS.json"
MANIFEST_LOCK_FILE = "MANIFEST.lock"
BUILD_REPORT_FILE = "BUILD_REPORT.json"
MODEL_FILE = "iML1515.xml"
CATALOG_FILE = "catalog.json"
METABOLITES_FILE = "metabolites.json"
BASELINE_FILE = "model_baseline.json"
PROTEINS_FILE = "proteins.json"
PHARMACOLOGY_FILE = "pharmacology.json"


class ReleaseError(RuntimeError):
    """Raised when a release is missing, incomplete or fails checksum verification."""


def sha256_file(path: Path) -> str:
    """SHA256 of a file, streamed."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    """SHA256 of a string, UTF-8 encoded."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AssetRelease:
    """An immutable view of one built asset release."""

    release: str
    directory: Path
    manifest_lock: dict[str, Any]
    checksums: dict[str, str]
    build_report: dict[str, Any]
    metabolites: dict[str, dict[str, Any]]
    baseline: dict[str, Any]
    proteins: list[dict[str, Any]]
    pharmacology: dict[str, Any]
    reactions: dict[str, CompiledReaction]

    @property
    def model_path(self) -> Path:
        return self.directory / MODEL_FILE

    @property
    def rung(self) -> str:
        return str(self.manifest_lock.get("rung", "unknown"))

    def reaction(self, rxn_id: str) -> CompiledReaction | None:
        """A catalog reaction by id, or ``None`` when the id is not in the catalog."""
        return self.reactions.get(rxn_id)

    def metabolite(self, bigg_id: str) -> dict[str, Any] | None:
        """A metabolite record by BiGG id, or ``None``."""
        return self.metabolites.get(bigg_id)

    def precursors(self) -> dict[str, str]:
        """Cytosolic metabolites usable as pathway starting points: id -> SMILES."""
        return {
            bigg_id: record["smiles"]
            for bigg_id, record in self.metabolites.items()
            if record.get("precursor")
        }

    def fingerprint(self) -> dict[str, Any]:
        """The asset half of the resume fingerprint."""
        return {
            "release": self.release,
            "files": dict(sorted(self.checksums.items())),
            "versions": self.manifest_lock.get("versions", {}),
            "rung": self.rung,
        }


def _read_json(path: Path) -> Any:
    if not path.is_file():
        raise ReleaseError(
            f"asset release file missing: {path}. Run `biosynthlead assets build --release "
            f"{path.parent.name}` first; synthetic fixtures are confined to tests."
        )
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ReleaseError(f"asset release file {path} is not valid JSON: {exc}") from exc


def verify_release(directory: Path, *, strict: bool = True) -> list[str]:
    """Re-check every recorded checksum.  Returns the list of mismatching paths."""
    checksums = _read_json(directory / CHECKSUMS_FILE)
    mismatches: list[str] = []
    for relative, expected in sorted(checksums.items()):
        target = directory / relative
        if not target.is_file():
            mismatches.append(f"{relative}: missing")
            continue
        actual = sha256_file(target)
        if actual != expected:
            mismatches.append(f"{relative}: {actual} != {expected}")
    if mismatches and strict:
        raise ReleaseError(
            "asset release checksum verification failed:\n  " + "\n  ".join(mismatches)
        )
    return mismatches


@lru_cache(maxsize=4)
def load_release(release: str = "v1", *, verify: bool = False) -> AssetRelease:
    """Load a built release, optionally verifying every checksum first."""
    directory = release_dir(release)
    if not directory.is_dir():
        raise ReleaseError(
            f"no built asset release at {directory}. Run "
            f"`biosynthlead assets build --release {release}`."
        )
    if verify:
        verify_release(directory)

    catalog_payload = _read_json(directory / CATALOG_FILE)
    reactions = {
        record["rxn_id"]: CompiledReaction(
            rxn_id=record["rxn_id"],
            enzyme_name=record["enzyme_name"],
            ec_number=record["ec_number"],
            family=record["family"],
            reaction_class=record["reaction_class"],
            mode=record["mode"],
            smirks=record["smirks"],
            substrate_filter=record["substrate_filter"],
            lookup=dict(record["lookup"]),
            cofactors_in=dict(record["cofactors_in"]),
            cofactors_out=dict(record["cofactors_out"]),
            delta_g_kj_mol=float(record["delta_g_kj_mol"]),
            dg_uncertainty_kj_mol=float(record["dg_uncertainty_kj_mol"]),
            dg_source=record["dg_source"],
            dg_formula=record.get("dg_formula"),
            covered=bool(record["covered"]),
            covered_reason=record.get("covered_reason"),
            stereo_defined=bool(record["stereo_defined"]),
            examples=tuple(record.get("examples", ())),
            validated_pairs=tuple(tuple(pair) for pair in record.get("validated_pairs", ())),
        )
        for record in catalog_payload["reactions"]
    }

    return AssetRelease(
        release=release,
        directory=directory,
        manifest_lock=_read_json(directory / MANIFEST_LOCK_FILE),
        checksums=_read_json(directory / CHECKSUMS_FILE),
        build_report=_read_json(directory / BUILD_REPORT_FILE),
        metabolites=_read_json(directory / METABOLITES_FILE)["metabolites"],
        baseline=_read_json(directory / BASELINE_FILE),
        proteins=_read_json(directory / PROTEINS_FILE)["proteins"],
        pharmacology=_read_json(directory / PHARMACOLOGY_FILE),
        reactions=reactions,
    )
