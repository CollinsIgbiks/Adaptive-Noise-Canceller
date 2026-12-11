"""LMS and NLMS reference filters."""

from __future__ import annotations

from typing import Optional

from .base import AdaptiveFilter


class LMS(AdaptiveFilter):
    """Least mean squares: ``w <- w + mu * e * u``.

    There is no default step size on purpose: every bench case sets ``mu``
    explicitly. Stability (white input) needs roughly ``0 < mu < 2 / (L * var(x))``.
    """

    def __init__(self, n_taps: int, mu: float, record_every: Optional[int] = None):
        if not mu > 0:
            raise ValueError(f"mu must be > 0, got {mu!r}")
        self.mu = float(mu)
        super().__init__(n_taps, record_every)

    def _update(self, e: float) -> None:
        self._w += (self.mu * e) * self._u


class NLMS(AdaptiveFilter):
    """Normalized LMS: ``w <- w + mu / (eps + u.u) * e * u``.

    ``mu`` is the normalized step size; stable for ``0 < mu < 2``.
    ``eps`` prevents division by zero during silence.
    """

    def __init__(self, n_taps: int, mu: float, eps: float = 1e-8,
                 record_every: Optional[int] = None):
        if not mu > 0:
            raise ValueError(f"mu must be > 0, got {mu!r}")
        if not eps > 0:
            raise ValueError(f"eps must be > 0, got {eps!r}")
        self.mu = float(mu)
        self.eps = float(eps)
        super().__init__(n_taps, record_every)

    def _update(self, e: float) -> None:
        norm = self.eps + float(self._u @ self._u)
        self._w += (self.mu * e / norm) * self._u