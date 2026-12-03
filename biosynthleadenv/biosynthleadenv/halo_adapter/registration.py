"""Registering the environment with Halo, for both the training and the eval path.

Halo resolves ``environment_type`` (YAML) and ``--env_type`` (the eval scripts) through
one factory registry.  The training process sends the factory it finds to each Ray actor,
while the eval scripts build the environment in their own process — so importing this
module is enough for the eval path, and a wrapper script that imports it is enough for
the Ray path.
"""

from __future__ import annotations

from typing import Any

from biosynthleadenv.halo_adapter.environment import (
    ENVIRONMENT_NAME,
    HaloUnavailable,
    build_environment_class,
)

_registered = False


def environment_factory(env_config: dict[str, Any] | None = None) -> Any:
    """Build the environment from a Halo ``env_config``.

    The whole config is forwarded, as Halo requires: an unbound keyword must raise rather
    than be silently dropped.
    """
    config = dict(env_config or {})
    return build_environment_class()(**config)


def register(name: str = ENVIRONMENT_NAME, *, force: bool = False) -> str:
    """Register the factory under ``name``.  Idempotent unless ``force``."""
    global _registered
    if _registered and not force:
        return name
    try:
        from halo.environments.registry import register_environment
    except ImportError as exc:  # pragma: no cover - only without Halo
        raise HaloUnavailable(
            "cannot register the environment because Halo is not importable; "
            f"underlying error: {exc}"
        ) from exc
    register_environment(name, environment_factory)
    _registered = True
    return name


def try_register(name: str = ENVIRONMENT_NAME) -> bool:
    """Register if Halo is available; return whether registration happened.

    Importing this package should never fail on a machine without Halo, which is why the
    module-level auto-registration below goes through this function.
    """
    try:
        register(name)
    except HaloUnavailable:
        return False
    return True


# Importing the module registers the environment when Halo is present.  That is exactly
# what Halo's eval path needs: `--env_type biosynthlead` resolves after the wrapper
# imports this module.
AUTO_REGISTERED = try_register()
