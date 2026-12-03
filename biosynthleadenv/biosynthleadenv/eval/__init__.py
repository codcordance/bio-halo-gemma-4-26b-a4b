"""The eval suite runner, aggregation and run artifacts."""

from biosynthleadenv.eval.aggregate import PASS_AT_1_LABEL, aggregate
from biosynthleadenv.eval.artifacts import RunStore
from biosynthleadenv.eval.fingerprint import (
    FingerprintMismatch,
    diff_fingerprints,
    require_match,
)
from biosynthleadenv.eval.runner import (
    EvalConfig,
    build_client,
    replay_reference_solution,
    replay_submission,
    run_eval,
)

__all__ = [
    "PASS_AT_1_LABEL",
    "EvalConfig",
    "FingerprintMismatch",
    "RunStore",
    "aggregate",
    "build_client",
    "diff_fingerprints",
    "replay_reference_solution",
    "replay_submission",
    "require_match",
    "run_eval",
]
