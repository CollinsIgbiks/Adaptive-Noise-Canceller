"""Metrics: misalignment, excess MSE, convergence time, tone amplitude."""

from __future__ import annotations

from typing import Optional

import numpy as np

STEADY_FRACTION = 0.2    # steady state = mean over the last 20% of a curve
CONVERGED_DB = 3.0       # converged = within 3 dB of steady state, and stays there


def to_db(p) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(np.asarray(p, dtype=np.float64), 1e-300))


def misalignment(w: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Normalized misalignment ||w - h||^2 / ||h||^2 (linear), row-wise.

    ``w`` and ``h`` are ``(rows, L)``; if the filter is shorter than the plant,
    the missing taps of ``w`` count as zeros.
    """
    w = np.atleast_2d(w)
    h = np.atleast_2d(h)
    if w.shape[1] < h.shape[1]:
        w = np.pad(w, ((0, 0), (0, h.shape[1] - w.shape[1])))
    return np.sum((w - h) ** 2, axis=1) / np.sum(h ** 2, axis=1)


def block_power(r: np.ndarray, block: int) -> np.ndarray:
    """Mean of ``r**2`` over consecutive blocks; block k covers samples
    ``[k*block, (k+1)*block)``. A trailing partial block is dropped."""
    nb = r.shape[0] // block
    return np.mean(r[: nb * block].reshape(nb, block) ** 2, axis=1)


def steady_state(curve: np.ndarray, fraction: float = STEADY_FRACTION) -> float:
    """Mean (linear) of the last ``fraction`` of a linear-power curve."""
    k = max(1, int(round(curve.shape[0] * fraction)))
    return float(np.mean(curve[-k:]))


def convergence_index(curve: np.ndarray, tol_db: float = CONVERGED_DB,
                      fraction: float = STEADY_FRACTION) -> Optional[int]:
    """First index after which a linear-power curve stays within ``tol_db`` of
    its steady state. Returns ``None`` if the last point is still outside."""
    c_db = to_db(curve)
    ss_db = to_db(steady_state(curve, fraction))
    outside = np.flatnonzero(np.abs(c_db - ss_db) > tol_db)
    if outside.size == 0:
        return 0
    i = int(outside[-1]) + 1
    return None if i >= curve.shape[0] else i


def tone_amplitude(x: np.ndarray, f: float, fs: float) -> float:
    """Amplitude of the sinusoid at ``f`` in ``x`` (least-squares fit of sin + cos)."""
    t = np.arange(x.shape[0]) / fs
    A = np.column_stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)])
    coef, *_ = np.linalg.lstsq(A, x, rcond=None)
    return float(np.hypot(*coef))