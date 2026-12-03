"""Fetching upstream sources with checksum verification.

Every fetch is cached under :func:`biosynthleadenv.assets.paths.sources_dir` and, where a
checksum is known in advance, verified against it.  Nothing here is redistributed: the
recipes below plus the recorded checksums are what ship.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from biosynthleadenv.assets.paths import ensure_dir, sources_dir
from biosynthleadenv.assets.release import sha256_file

USER_AGENT = "biosynthleadenv-assets/0.1 (+asset build recipe)"
TIMEOUT = httpx.Timeout(60.0, read=300.0)

# iML1515 is fetched from a git-LFS mirror because bigg.ucsd.edu served an expired TLS
# certificate on 2026-12-02 (see AVAILABILITY.md).  An LFS object id *is* the SHA256 of
# the content, so this URL is content-addressed: a substituted file cannot verify.
IML1515_LFS_OID = "9c772d44ca43350e40dc7ee86c7aa148796856be1eea45e5406c6df8f7dcde28"
IML1515_LFS_SIZE = 11412293
IML1515_LFS_REPO = "https://github.com/EPFL-LCSB/remind.git"
IML1515_PRIMARY = "https://bigg.ucsd.edu/static/models/iML1515.xml.gz"

UNIPROT_URL = "https://rest.uniprot.org/uniprotkb/{accession}.fasta"
CHEMBL_URL = "https://www.ebi.ac.uk/chembl/api/data/activity.json"

CHEMBL_PAGE_SIZE = 200

# ChEMBL's `pchembl_value` is -log10(molar) for whichever endpoint was measured.  Ki
# alone is too sparse for several of the seed targets (COX-1 has none), so Kd and IC50
# are accepted as well and the type mix is recorded per target.  Mixing pKi with pIC50
# is an approximation; it is one of the documented limitations of the Rung-B surrogate.
CHEMBL_STANDARD_TYPES = ("Ki", "Kd", "IC50")


class FetchError(RuntimeError):
    """Raised when a source cannot be fetched or fails verification."""


@dataclass(frozen=True)
class SourceFile:
    """A fetched source file and its provenance."""

    name: str
    path: Path
    sha256: str
    source: str
    license: str
    redistributable: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path.name,
            "sha256": self.sha256,
            "source": self.source,
            "license": self.license,
            "redistributable": self.redistributable,
        }


def _client() -> httpx.Client:
    return httpx.Client(
        timeout=TIMEOUT,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    )


def fetch_iml1515(*, offline: bool = False) -> SourceFile:
    """Return the verified iML1515 SBML file, fetching it if the cache is cold."""
    target = sources_dir() / "iML1515.xml"
    if target.is_file():
        digest = sha256_file(target)
        if digest == IML1515_LFS_OID:
            return _iml1515_source(target, digest)
        raise FetchError(
            f"cached {target} has sha256 {digest}, expected {IML1515_LFS_OID}. "
            "Delete it and re-run the build."
        )
    if offline:
        raise FetchError(f"{target} is absent and --offline was requested")

    ensure_dir(sources_dir())
    payload = {
        "operation": "download",
        "transfers": ["basic"],
        "objects": [{"oid": IML1515_LFS_OID, "size": IML1515_LFS_SIZE}],
    }
    with _client() as client:
        try:
            batch = client.post(
                f"{IML1515_LFS_REPO}/info/lfs/objects/batch",
                json=payload,
                headers={
                    "Accept": "application/vnd.git-lfs+json",
                    "Content-Type": "application/vnd.git-lfs+json",
                },
            )
            batch.raise_for_status()
            href = batch.json()["objects"][0]["actions"]["download"]["href"]
            with client.stream("GET", href) as response:
                response.raise_for_status()
                with target.open("wb") as handle:
                    for chunk in response.iter_bytes(1 << 20):
                        handle.write(chunk)
        except (httpx.HTTPError, KeyError, IndexError) as exc:
            raise FetchError(f"could not fetch iML1515 from the LFS mirror: {exc}") from exc

    digest = sha256_file(target)
    if digest != IML1515_LFS_OID:
        target.unlink(missing_ok=True)
        raise FetchError(f"iML1515 checksum mismatch: {digest} != {IML1515_LFS_OID}")
    return _iml1515_source(target, digest)


def _iml1515_source(path: Path, digest: str) -> SourceFile:
    return SourceFile(
        name="iML1515",
        path=path,
        sha256=digest,
        source=f"{IML1515_LFS_REPO} (git-LFS object; identical to {IML1515_PRIMARY})",
        license="CC BY 4.0 (BiGG Models)",
        redistributable=True,
    )


def fetch_uniprot_sequence(accession: str, *, offline: bool = False) -> tuple[str, str]:
    """Return ``(sequence, sha256)`` for a UniProt accession, caching the FASTA."""
    target = sources_dir() / f"uniprot_{accession}.fasta"
    if not target.is_file():
        if offline:
            raise FetchError(f"{target} is absent and --offline was requested")
        ensure_dir(sources_dir())
        with _client() as client:
            try:
                response = client.get(UNIPROT_URL.format(accession=accession))
                response.raise_for_status()
            except httpx.HTTPError as exc:
                raise FetchError(f"could not fetch UniProt {accession}: {exc}") from exc
        target.write_text(response.text, encoding="utf-8")

    text = target.read_text(encoding="utf-8")
    sequence = "".join(
        line.strip() for line in text.splitlines() if line and not line.startswith(">")
    )
    if not sequence:
        raise FetchError(f"UniProt {accession} returned no sequence")
    return sequence, sha256_file(target)


def fetch_chembl_activities(
    chembl_id: str,
    *,
    max_records: int = 1000,
    offline: bool = False,
) -> list[dict[str, Any]]:
    """Fetch potency activities with a pChEMBL value for one target.

    Returns one record per distinct molecule, median-aggregated when a molecule has
    several measurements, so a heavily-assayed ligand cannot dominate the neighbourhood.
    """
    target = sources_dir() / f"chembl_{chembl_id}_ki.json"
    if target.is_file():
        return json.loads(target.read_text(encoding="utf-8"))["records"]
    if offline:
        raise FetchError(f"{target} is absent and --offline was requested")

    ensure_dir(sources_dir())
    rows: list[dict[str, Any]] = []
    offset = 0
    with _client() as client:
        while len(rows) < max_records:
            params = {
                "target_chembl_id": chembl_id,
                "standard_type__in": ",".join(CHEMBL_STANDARD_TYPES),
                "limit": CHEMBL_PAGE_SIZE,
                "offset": offset,
            }
            try:
                response = client.get(CHEMBL_URL, params=params)
                response.raise_for_status()
                payload = response.json()
            except (httpx.HTTPError, json.JSONDecodeError) as exc:
                raise FetchError(f"ChEMBL fetch failed for {chembl_id}: {exc}") from exc
            activities = payload.get("activities", [])
            if not activities:
                break
            rows.extend(activities)
            offset += CHEMBL_PAGE_SIZE
            if offset >= int(payload.get("page_meta", {}).get("total_count", 0)):
                break

    records = _aggregate_chembl(rows)
    target.write_text(
        json.dumps(
            {
                "target_chembl_id": chembl_id,
                "standard_types": list(CHEMBL_STANDARD_TYPES),
                "source": (
                    f"{CHEMBL_URL}?target_chembl_id={chembl_id}"
                    f"&standard_type__in={','.join(CHEMBL_STANDARD_TYPES)}"
                ),
                "license": "CC BY-SA 3.0 (ChEMBL, EMBL-EBI)",
                "records": records,
            },
            indent=1,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return records


def _aggregate_chembl(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One record per molecule: median pKi over its usable measurements."""
    by_molecule: dict[str, dict[str, Any]] = {}
    for row in rows:
        smiles = row.get("canonical_smiles")
        pchembl = row.get("pchembl_value")
        molecule = row.get("molecule_chembl_id")
        if not smiles or not pchembl or not molecule:
            continue
        try:
            value = float(pchembl)
        except (TypeError, ValueError):
            continue
        entry = by_molecule.setdefault(
            molecule,
            {"molecule_chembl_id": molecule, "smiles": smiles, "values": [], "types": []},
        )
        entry["values"].append(value)
        entry["types"].append(str(row.get("standard_type") or "unknown"))

    records: list[dict[str, Any]] = []
    for molecule, entry in sorted(by_molecule.items()):
        values = sorted(entry["values"])
        middle = len(values) // 2
        median = (
            values[middle]
            if len(values) % 2
            else 0.5 * (values[middle - 1] + values[middle])
        )
        records.append(
            {
                "molecule_chembl_id": molecule,
                "smiles": entry["smiles"],
                "pki": round(median, 4),
                "measurements": len(values),
                "standard_types": sorted(set(entry["types"])),
            }
        )
    return records


def chembl_cache_file(chembl_id: str) -> Path:
    """Path of the cached ChEMBL payload for a target."""
    return sources_dir() / f"chembl_{chembl_id}_ki.json"
