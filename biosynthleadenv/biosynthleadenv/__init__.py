"""BioSynthLeadEnv: a verifiable environment for biosynthetic lead design.

The package is organised so that :mod:`biosynthleadenv.verifier` imports nothing from
the server, the Halo adapter or the tool layer.  That separation is what makes the
three-way equivalence test in ``tests/integration`` meaningful.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
