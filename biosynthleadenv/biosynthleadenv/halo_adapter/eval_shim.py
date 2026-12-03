"""The eval shim.

Halo's eval scripts build the environment in their own process and resolve
``--env_type`` through the same factory registry the trainer uses, so a module the eval
wrapper imports is enough.  This module *is* that wrapper: importing it registers the
environment, and running it as a script hands off to Halo's own eval entry point with
the registration already done.

    python -m biosynthleadenv.halo_adapter.eval_shim \\
        --env_type biosynthlead --split val --base_url http://localhost:1234/v1 \\
        --model <served-model> --num_examples 20 --save_trajectories runs/halo.jsonl

If Halo is absent the module still imports, and running it prints what is missing along
with the equivalent native command (`biosynthlead eval`).
"""

from __future__ import annotations

import sys
from typing import Any

from biosynthleadenv.halo_adapter.environment import ENVIRONMENT_NAME, HaloUnavailable
from biosynthleadenv.halo_adapter.registration import try_register

REGISTERED = try_register()

HALO_EVAL_MODULE = "scripts.environments.inference.eval_env"
HALO_TRAIN_MAIN = "scripts.training.grpo.environmental"


def registration_status() -> dict[str, Any]:
    """Whether the environment is registered, and under what name."""
    return {
        "environment_name": ENVIRONMENT_NAME,
        "registered": REGISTERED,
        "halo_available": REGISTERED,
        "eval_entry_point": HALO_EVAL_MODULE,
        "train_entry_point": HALO_TRAIN_MAIN,
        "note": (
            "The eval path builds the environment in-process, so importing this module is "
            "sufficient. For the Ray training path, import this module from the training "
            "wrapper script so every node registers the factory."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    """Register, then delegate to Halo's eval entry point."""
    arguments = list(argv if argv is not None else sys.argv[1:])
    if not REGISTERED:
        print(
            "Halo is not importable, so its eval entry point cannot be invoked.\n"
            "The environment server and `biosynthlead eval` need no Halo:\n"
            "    biosynthlead eval --split val --limit 20 "
            "--endpoint http://localhost:1234/v1\n",
            file=sys.stderr,
        )
        return 2

    try:
        module = __import__(HALO_EVAL_MODULE, fromlist=["main"])
    except ImportError as exc:
        raise HaloUnavailable(
            f"Halo is importable but {HALO_EVAL_MODULE} is not; check the pinned "
            f"revision. Underlying error: {exc}"
        ) from exc

    entry = getattr(module, "main", None)
    if entry is None:  # pragma: no cover - depends on Halo's layout
        raise HaloUnavailable(f"{HALO_EVAL_MODULE} has no main()")
    sys.argv = [HALO_EVAL_MODULE, *arguments]
    result = entry()
    return int(result or 0)


if __name__ == "__main__":  # pragma: no cover - script entry point
    raise SystemExit(main())
