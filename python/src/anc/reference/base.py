"""Shared base class for the NumPy reference adaptive filters.

Conventions (fixed in the Milestone 1 decision log; the C++ port must match):

* Arguments are always primary ``d`` first, reference ``x`` second.
* Regressor is newest-first: ``u = [x[n], x[n-1], ..., x[n-L+1]]``, so the
  weights line up with the plant impulse response ``h``.
* Samples before the start of the signal are zeros.
* A-priori error: ``y = w @ u`` uses the weights *before* the update,
  ``e = d - y``, then the weights are updated.
* The weight history records the weights *after* the update at sample n.
* All arithmetic is float64.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


class AdaptiveFilter:
    """Base class: regressor buffer, step/process/reset, weights and history.

    Subclasses implement ``_update(e)`` (the weight-update rule, reading
    ``self._u`` and writing ``self._w``) and may extend ``_reset_state()``.
    """

    def __init__(self, n_taps: int, record_every: Optional[int] = None):
        if int(n_taps) != n_taps or n_taps < 1:
            raise ValueError(f"n_taps must be a positive integer, got {n_taps!r}")
        if record_every is not None and (int(record_every) != record_every or record_every < 1):
            raise ValueError(f"record_every must be None or a positive integer, got {record_every!r}")
        self.n_taps = int(n_taps)
        self.record_every = None if record_every is None else int(record_every)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Return the filter to its initial state."""
        self._w = np.zeros(self.n_taps, dtype=np.float64)
        self._u = np.zeros(self.n_taps, dtype=np.float64)
        self._n = 0                      # global sample counter, persists across process() calls
        self._hist_w: list = []
        self._hist_n: list = []
        self._reset_state()

    def _reset_state(self) -> None:
        """Hook for algorithm-specific state (e.g. RLS P). Default: nothing."""

    def _update(self, e: float) -> None:
        raise NotImplementedError

    # ------------------------------------------------------------- processing
    def step(self, d_n: float, x_n: float) -> Tuple[float, float]:
        """Process one sample. Returns ``(e_n, y_n)``."""
        # Shift the new reference sample into the newest-first regressor.
        self._u[1:] = self._u[:-1]
        self._u[0] = x_n

        y = float(self._w @ self._u)     # a-priori output (old weights)
        e = float(d_n) - y
        self._update(e)

        if self.record_every is not None and self._n % self.record_every == 0:
            self._hist_w.append(self._w.copy())
            self._hist_n.append(self._n)
        self._n += 1
        return e, y

    def process(self, d, x) -> Tuple[np.ndarray, np.ndarray]:
        """Process a block. Returns ``(e, y)``; state carries over between calls."""
        d = np.asarray(d, dtype=np.float64)
        x = np.asarray(x, dtype=np.float64)
        if d.ndim != 1 or x.ndim != 1:
            raise ValueError("d and x must be 1-D arrays")
        if d.shape != x.shape:
            raise ValueError(f"d and x must have the same length, got {d.shape[0]} and {x.shape[0]}")

        e = np.empty_like(d)
        y = np.empty_like(d)
        for n in range(d.shape[0]):
            e[n], y[n] = self.step(d[n], x[n])
        return e, y

    # ------------------------------------------------------------- inspection
    @property
    def weights(self) -> np.ndarray:
        """Copy of the current weights (changing it does not affect the filter)."""
        return self._w.copy()

    @property
    def weight_history(self) -> np.ndarray:
        """Recorded weights, shape ``(rows, n_taps)``; empty if recording is off."""
        if not self._hist_w:
            return np.empty((0, self.n_taps), dtype=np.float64)
        return np.array(self._hist_w)

    @property
    def history_index(self) -> np.ndarray:
        """Sample index of each row of ``weight_history`` (for the x-axis of plots)."""
        return np.array(self._hist_n, dtype=np.int64)

    @property
    def samples_processed(self) -> int:
        return self._n