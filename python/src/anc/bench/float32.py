"""float32 vs float64: do the C++ filters perform the same in single precision?

Both precisions run on the same noise realizations, and the ensemble-averaged
curves are compared with the Milestone 1 metrics (steady state and convergence
time). Curves: misalignment for cases A, D, E; excess MSE for B and C.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .. import cpp
from . import config
from .metrics import convergence_index, steady_state, to_db
from .runner import EnsembleResult, run_ensemble
from .scenarios import case_a, case_b, case_c, case_d, case_e

STEADY_TOL_DB = 0.5       # decision log, numerical conventions
CONVERGENCE_TOL = 0.10

CASES = {
    "A": lambda s: case_a(s, n=config.RUN_LENGTH["A"]),
    "B": lambda s: case_b(s, n=config.RUN_LENGTH["B"]),
    "C": lambda s: case_c(s, n=config.RUN_LENGTH["C"]),
    "D (a=0.5)": lambda s: case_d(s, n=config.RUN_LENGTH["D"], a=0.5),
    "D (a=0.9)": lambda s: case_d(s, n=config.RUN_LENGTH["D"], a=0.9),
    "E": lambda s: case_e(s, n=config.RUN_LENGTH["E"]),
}
REF_POWER = {"C": 1.5}    # three unit-amplitude sinusoids


@dataclass
class Comparison:
    """One curve (or one segment of case E) in both precisions."""

    case: str
    alg: str
    steady_db_64: float
    steady_db_32: float
    conv_64: Optional[int]    # samples; None if the curve never settles
    conv_32: Optional[int]

    @property
    def steady_diff_db(self) -> float:
        return self.steady_db_32 - self.steady_db_64

    @property
    def conv_change(self) -> float:
        """Relative change in convergence time (NaN if a curve never settles)."""
        if self.conv_64 is None or self.conv_32 is None:
            return float("nan")
        return (self.conv_32 - self.conv_64) / max(self.conv_64, config.BLOCK)

    @property
    def passed(self) -> bool:
        return (abs(self.steady_diff_db) <= STEADY_TOL_DB
                and abs(self.conv_change) <= CONVERGENCE_TOL)    # NaN fails


def ensemble(make_scenario, alg: str, dtype: str, runs: int,
             ref_power: float = 1.0) -> EnsembleResult:
    make = config.make_filters(ref_power=ref_power, lib=cpp)[alg]
    return run_ensemble(make_scenario, lambda **kw: make(dtype=dtype, **kw),
                        runs, block=config.BLOCK)


def _segments(case: str, res: EnsembleResult) -> dict:
    curve = res.excess_mse if case in ("B", "C") else res.misalignment
    if case != "E":
        return {case: curve}
    before = res.index < config.RUN_LENGTH["E"] // 2
    return {"E, before change": curve[before], "E, after change": curve[~before]}


def _convergence_samples(curve: np.ndarray) -> Optional[int]:
    i = convergence_index(curve)
    return None if i is None else i * config.BLOCK


def compare(case: str, alg: str, runs: int) -> List[Comparison]:
    """Run ``case`` in both precisions. One result, or two for case E."""
    r64, r32 = (_segments(case, ensemble(CASES[case], alg, dtype, runs, REF_POWER.get(case, 1.0)))
                for dtype in ("float64", "float32"))
    return [Comparison(label, alg,
                       float(to_db(steady_state(r64[label]))),
                       float(to_db(steady_state(r32[label]))),
                       _convergence_samples(r64[label]), _convergence_samples(r32[label]))
            for label in r64]


def precision_floor_db(alg: str, dtype: str, runs: int, n: int = 30000) -> float:
    """Steady-state misalignment of case A without measurement noise [dB].

    With nothing left to disturb the weights, only rounding stops the filter
    from converging further, so this is the limit set by the precision."""
    res = ensemble(lambda s: case_a(s, n=n, floor_db=-np.inf), alg, dtype, runs)
    return float(to_db(steady_state(res.misalignment)))