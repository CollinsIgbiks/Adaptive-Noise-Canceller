"""Exponentially weighted RLS reference filter."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .base import AdaptiveFilter


class RLS(AdaptiveFilter):
    """Recursive least squares with forgetting factor ``lam``.

    Minimizes ``sum_i lam**(n-i) * e(i)**2``. Per sample (a-priori error e):

        k = P u / (lam + u' P u)
        w <- w + k e
        P <- (P - k u' P) / lam
        P <- (P + P') / 2          # forced symmetry (decision log, question 4)

    ``P(0) = I / delta``. The decision log sets ``delta = 0.01 * var(x)``;
    the default 0.01 assumes a unit-power reference, so pass ``delta``
    explicitly for other reference levels.
    Effective memory is about ``1 / (1 - lam)`` samples.

    Without excitation in some direction (silence, pure tones) P grows there as
    ``lam**-n`` until rounding destroys it. ``regularize=True`` prevents this:
    each update also adds ``c = (1 - lam) * delta * L`` to one diagonal element
    of the correlation matrix ``inv(P)``, cycling through the taps:

        q = P[:, m],  m = n mod L
        P <- P - c / (1 + c q[m]) * q q'

    This keeps about ``delta`` on the whole diagonal, so P stays near or below
    its initial size. It does not pull the weights toward zero.
    """

    def __init__(self, n_taps: int, lam: float = 0.999, delta: float = 0.01,
                 record_every: Optional[int] = None, *, regularize: bool = False):
        if not 0 < lam <= 1:
            raise ValueError(f"lam must be in (0, 1], got {lam!r}")
        if not delta > 0:
            raise ValueError(f"delta must be > 0, got {delta!r}")
        self.lam = float(lam)
        self.delta = float(delta)
        self.regularize = bool(regularize)
        self._reg = (1.0 - self.lam) * self.delta * n_taps   # energy added per sample
        super().__init__(n_taps, record_every)

    def _reset_state(self) -> None:
        self._P = np.eye(self.n_taps, dtype=np.float64) / self.delta

    def _update(self, e: float) -> None:
        P, u = self._P, self._u
        Pu = P @ u
        k = Pu / (self.lam + float(u @ Pu))
        self._w += k * e
        P = (P - np.outer(k, Pu)) / self.lam   # P is symmetric, so u'P = (Pu)'
        self._P = 0.5 * (P + P.T)
        if self.regularize:
            m = self._n % self.n_taps
            q = self._P[:, m].copy()
            self._P -= self._reg / (1.0 + self._reg * q[m]) * np.outer(q, q)