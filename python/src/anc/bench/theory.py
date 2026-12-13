"""Theoretical predictions used by the pass criteria (decision log, calibration).

All are standard small-step-size / independence-assumption results for a
stationary white or Gaussian reference; they are what the measured curves are
checked against.
"""

from __future__ import annotations

import numpy as np


def lms_misadjustment(mu: float, n_taps: int, ref_power: float) -> float:
    """LMS: M = (mu tr R / 2) / (1 - mu tr R / 2), with tr R = L * var(x)."""
    a = mu * n_taps * ref_power / 2.0
    if a >= 1.0:
        raise ValueError("step size too large: mu * L * var(x) / 2 >= 1")
    return a / (1.0 - a)


def nlms_misadjustment(mu: float) -> float:
    """NLMS: M = mu / (2 - mu)."""
    return mu / (2.0 - mu)


def rls_misadjustment(lam: float, n_taps: int) -> float:
    """Exponentially weighted RLS: M = L (1 - lam) / (1 + lam)."""
    return n_taps * (1.0 - lam) / (1.0 + lam)


def widrow_noise_reduction(M: float, v_power: float, s_power: float,
                           m_power: float) -> float:
    """Noise reduction (linear) of an adaptive noise canceller whose primary
    contains an uncorrelated wanted signal: power of v divided by the power of
    the residual (e - s) = (v - y) + m, where the excess (v - y) has power
    M * (s_power + m_power)."""
    return v_power / (M * (s_power + m_power) + m_power)


def undermodelled_floor(h: np.ndarray, n_taps: int, M: float, m_power: float,
                        ref_power: float = 1.0) -> float:
    """Excess-MSE floor when the filter is shorter than the plant (white reference):
    the unmodelled tail, plus misadjustment acting on tail + measurement noise."""
    tail = ref_power * float(np.sum(h[n_taps:] ** 2))
    return tail + M * (tail + m_power)


def rls_reconvergence(M0: float, steady: float, lam: float) -> float:
    """Samples for RLS to come back to within 3 dB of ``steady`` after a plant change.

    Old data keeps a fraction lam**m of the weight, so the weight error decays
    as lam**m and misalignment (a power) as lam**(2m): solving
    M0 * lam**(2m) = steady gives m = ln(M0/steady) / (2 (1 - lam)).
    """
    return float(np.log(M0 / steady) / (2.0 * (1.0 - lam)))