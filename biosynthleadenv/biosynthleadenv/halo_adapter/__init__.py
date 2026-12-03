"""Halo integration: native-tool environment registration plus an eval shim.

The adapter shares the verifier and the session objects with the server — nothing is
reimplemented — and advertises the same tool table.  Importing this package never
requires Halo: :class:`~biosynthleadenv.halo_adapter.core.AdapterCore` holds the logic
and the Halo subclass is built on demand.
"""

from biosynthleadenv.halo_adapter.core import GRADE_RANGE, AdapterCore
from biosynthleadenv.halo_adapter.environment import (
    ENVIRONMENT_NAME,
    HaloUnavailable,
    build_environment_class,
    make_environment,
)
from biosynthleadenv.halo_adapter.registration import (
    environment_factory,
    register,
    try_register,
)

__all__ = [
    "ENVIRONMENT_NAME",
    "GRADE_RANGE",
    "AdapterCore",
    "HaloUnavailable",
    "build_environment_class",
    "environment_factory",
    "make_environment",
    "register",
    "try_register",
]
