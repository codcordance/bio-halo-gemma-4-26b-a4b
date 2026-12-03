"""The standalone verifier: the six checks, replay, model diff and the episode report.

Nothing in this package imports the server, the Halo adapter or the tool layer.  That is
what lets the three-way equivalence test compare direct verification against the server
and against Halo and mean something.
"""

from biosynthleadenv.verifier.engine import (
    Verifier,
    VerifierError,
    verify_submission,
)
from biosynthleadenv.verifier.types import (
    CHECK_NAMES,
    CheckResult,
    Reason,
    ReplayStep,
    Step,
    Submission,
    VerifierReport,
)

__all__ = [
    "CHECK_NAMES",
    "CheckResult",
    "Reason",
    "ReplayStep",
    "Step",
    "Submission",
    "Verifier",
    "VerifierError",
    "VerifierReport",
    "verify_submission",
]
