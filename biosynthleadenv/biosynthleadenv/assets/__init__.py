"""Frozen asset releases: build recipes, checksums, provenance and the release loader.

An asset that cannot be redistributed ships as a build recipe plus a SHA256 checksum;
``biosynthlead assets build`` fetches it from the primary source and verifies it.  See
``AVAILABILITY.md`` for the per-asset decision.
"""

from biosynthleadenv.assets.paths import (
    DATA_DIR,
    cache_dir,
    release_dir,
    sources_dir,
)
from biosynthleadenv.assets.release import (
    AssetRelease,
    ReleaseError,
    load_release,
)

__all__ = [
    "DATA_DIR",
    "AssetRelease",
    "ReleaseError",
    "cache_dir",
    "load_release",
    "release_dir",
    "sources_dir",
]
