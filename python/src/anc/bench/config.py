"""One filter parameter set for every case (decision log, test bench)."""

from __future__ import annotations

from typing import Callable, Dict

from .. import reference
from ..reference import AdaptiveFilter

LMS_MU = 0.005
NLMS_MU = 0.5
NLMS_EPS = 1e-8
RLS_LAM = 0.999
RLS_DELTA_FACTOR = 0.01      # delta = 0.01 * var(x)

BLOCK = 10                   # curve resolution in samples

RUN_LENGTH = {"A": 5000, "B": 5000, "C": 8000, "D": 30000, "E": 20000}


def make_filters(n_taps: int = 32, ref_power: float = 1.0,
                 rls_lam: float = RLS_LAM, lib=reference) -> Dict[str, Callable[..., AdaptiveFilter]]:
    """Factories ``name -> make(**kwargs)``; kwargs such as ``record_every``
    are passed through to the filter constructor. ``lib`` is the filter module:
    ``anc.reference`` (default) or ``anc.cpp``."""
    return {
        "LMS": lambda **kw: lib.LMS(n_taps, mu=LMS_MU, **kw),
        "NLMS": lambda **kw: lib.NLMS(n_taps, mu=NLMS_MU, eps=NLMS_EPS, **kw),
        "RLS": lambda **kw: lib.RLS(n_taps, lam=rls_lam,
                                    delta=RLS_DELTA_FACTOR * ref_power, **kw),
    }