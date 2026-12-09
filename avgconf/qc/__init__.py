"""Standalone QC subprocess wrappers (xTB + ORCA).

The modules in this package are deliberately free of RPH imports and of the
project config machinery: a caller hands in absolute binary paths, a charge /
multiplicity and a working directory, and every failure - non-zero return code,
timeout, missing output file, inconsistent energy ledger - comes back as a
*result object* (``success=False`` plus an ``error`` string) instead of an
exception, so a batch job can record it and continue.
"""

from avgconf.qc.orca import OrcaResult, single_point
from avgconf.qc.xtb import BOHR_TO_ANGSTROM, XtbOptResult, XtbThermoResult, enso_thermo, optimize

__all__ = [
    "BOHR_TO_ANGSTROM",
    "OrcaResult",
    "XtbOptResult",
    "XtbThermoResult",
    "enso_thermo",
    "optimize",
    "single_point",
]
