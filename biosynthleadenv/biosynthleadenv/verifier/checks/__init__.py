"""The six checks.

Numbering follows the specification for reporting.  The *generator* applies them
cheapest-first (1, 2, 3, 5, 6, 4) because FBA costs an order of magnitude more than the
rest; the verifier runs them in numeric order so the first failure is the lowest-numbered
one and the reward bucket is unambiguous.
"""

from biosynthleadenv.verifier.checks.check1_graph import check_graph
from biosynthleadenv.verifier.checks.check2_balance import check_balance_all
from biosynthleadenv.verifier.checks.check3_thermo import check_thermodynamics
from biosynthleadenv.verifier.checks.check4_fba import check_fba
from biosynthleadenv.verifier.checks.check5_druglikeness import check_druglikeness
from biosynthleadenv.verifier.checks.check6_calibration import check_calibration

__all__ = [
    "check_balance_all",
    "check_calibration",
    "check_druglikeness",
    "check_fba",
    "check_graph",
    "check_thermodynamics",
]
