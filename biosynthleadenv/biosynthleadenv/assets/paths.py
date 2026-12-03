"""Filesystem locations for sources, caches and built releases.

Every location is overridable by environment variable so that the same configuration
moves to another host or to a cloud runner without code changes (plan section 11).
"""

from __future__ import annotations

import os
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
_PACKAGE_RELEASES = Path(__file__).parent / "releases"

ENV_CACHE = "BIOSYNTHLEAD_CACHE"
ENV_RELEASES = "BIOSYNTHLEAD_RELEASES"


def cache_dir() -> Path:
    """Directory for fetched upstream sources (never redistributed)."""
    override = os.environ.get(ENV_CACHE)
    base = Path(override) if override else Path.home() / ".cache" / "biosynthleadenv"
    return base


def sources_dir() -> Path:
    """Where ``assets build`` looks for, and stores, fetched source files."""
    return cache_dir() / "sources"


def releases_root() -> Path:
    """Parent directory holding built releases."""
    override = os.environ.get(ENV_RELEASES)
    return Path(override) if override else _PACKAGE_RELEASES


def release_dir(release: str) -> Path:
    """Directory for one built release, e.g. ``v1``."""
    return releases_root() / release


def ensure_dir(path: Path) -> Path:
    """Create ``path`` (and parents) if needed and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path
