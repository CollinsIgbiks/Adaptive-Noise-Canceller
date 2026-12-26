"""C++ filters with the same interface as ``anc.reference``.

``LMS``, ``NLMS`` and ``RLS`` take the same arguments as the NumPy versions,
plus ``dtype`` ("float64", the default, or "float32"). Conventions are the same
too: primary ``d`` first, reference ``x`` second, newest-first weights.

Inputs that already have the filter's dtype and are contiguous are used without
a copy; anything else is converted first. Outputs have the filter's dtype.

``process()`` releases the GIL, so *different* filters can run in parallel
threads. A single filter must not be used from two threads at the same time.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from . import _core

__all__ = ["AdaptiveFilter", "LMS", "NLMS", "RLS", "core_version"]


def core_version() -> str:
    """Version of the compiled C++ library."""
    return _core.version()


class AdaptiveFilter:
    """Base class: dtype handling and weight history around a C++ filter."""

    def __init__(self, n_taps: int, params: tuple, record_every: Optional[int], dtype):
        if int(n_taps) != n_taps or n_taps < 1:
            raise ValueError(f"n_taps must be a positive integer, got {n_taps!r}")
        if record_every is not None and (int(record_every) != record_every or record_every < 1):
            raise ValueError(f"record_every must be None or a positive integer, got {record_every!r}")
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError(f"dtype must be float32 or float64, got {dtype!r}")
        self.n_taps = int(n_taps)
        self.record_every = None if record_every is None else int(record_every)
        # The C++ constructor checks the algorithm parameters (ValueError).
        cls = getattr(_core, f"{type(self)._core_name}_{self.dtype.name}")
        self._f = cls(self.n_taps, *params)
        self._clear_history()

    def _clear_history(self) -> None:
        self._hist_w: list = []
        self._hist_n: list = []

    def reset(self) -> None:
        """Return the filter to its initial state."""
        self._f.reset()
        self._clear_history()

    # ------------------------------------------------------------- processing
    def step(self, d_n: float, x_n: float) -> Tuple[float, float]:
        """Process one sample. Returns ``(e_n, y_n)``."""
        n = self.samples_processed
        out = self._f.step(d_n, x_n)
        if self.record_every is not None and n % self.record_every == 0:
            self._record(n)
        return out

    def process(self, d, x) -> Tuple[np.ndarray, np.ndarray]:
        """Process a block. Returns ``(e, y)``; state carries over between calls."""
        d = np.asarray(d, dtype=self.dtype, order="C")
        x = np.asarray(x, dtype=self.dtype, order="C")
        if d.ndim != 1 or x.ndim != 1:
            raise ValueError("d and x must be 1-D arrays")
        if d.shape != x.shape:
            raise ValueError(f"d and x must have the same length, got {d.shape[0]} and {x.shape[0]}")

        e = np.empty_like(d)
        y = np.empty_like(d)
        if self.record_every is None:
            self._f.process_into(d, x, e, y)
            return e, y

        # Weights are recorded after samples 0, R, 2R, ... of the whole stream,
        # so cut the block right after each of those samples. The block size
        # does not change the output.
        size, start, n = d.shape[0], 0, self.samples_processed
        while start < size:
            to_next = -n % self.record_every      # samples before the next recorded one
            stop = start + to_next + 1
            record = stop <= size
            stop = min(stop, size)
            self._f.process_into(d[start:stop], x[start:stop], e[start:stop], y[start:stop])
            n += stop - start
            start = stop
            if record:
                self._record(n - 1)
        return e, y

    def _record(self, n: int) -> None:
        self._hist_w.append(self._f.weights())
        self._hist_n.append(n)

    # ------------------------------------------------------------- inspection
    @property
    def weights(self) -> np.ndarray:
        """Copy of the current weights (changing it does not affect the filter)."""
        return self._f.weights()

    @property
    def weight_history(self) -> np.ndarray:
        """Recorded weights, shape ``(rows, n_taps)``; empty if recording is off."""
        if not self._hist_w:
            return np.empty((0, self.n_taps), dtype=self.dtype)
        return np.array(self._hist_w)

    @property
    def history_index(self) -> np.ndarray:
        """Sample index of each row of ``weight_history`` (for the x-axis of plots)."""
        return np.array(self._hist_n, dtype=np.int64)

    @property
    def samples_processed(self) -> int:
        return self._f.samples_processed()


class LMS(AdaptiveFilter):
    """Least mean squares: ``w <- w + mu * e * u``. No default step size."""

    _core_name = "LMS"

    def __init__(self, n_taps: int, mu: float, record_every: Optional[int] = None,
                 *, dtype="float64"):
        self.mu = float(mu)
        super().__init__(n_taps, (self.mu,), record_every, dtype)


class NLMS(AdaptiveFilter):
    """Normalized LMS: ``w <- w + mu / (eps + u.u) * e * u``."""

    _core_name = "NLMS"

    def __init__(self, n_taps: int, mu: float, eps: float = 1e-8,
                 record_every: Optional[int] = None, *, dtype="float64"):
        self.mu = float(mu)
        self.eps = float(eps)
        super().__init__(n_taps, (self.mu, self.eps), record_every, dtype)


class RLS(AdaptiveFilter):
    """Exponentially weighted RLS, ``P(0) = I / delta``.

    ``regularize=True`` keeps P bounded when the reference is silent or contains
    only a few tones (see ``anc.reference.RLS``). Use float64: RLS in float32 is
    experimental (see ``cpp/include/anc/rls.hpp``).
    """

    _core_name = "RLS"

    def __init__(self, n_taps: int, lam: float = 0.999, delta: float = 0.01,
                 record_every: Optional[int] = None, *, regularize: bool = False,
                 dtype="float64"):
        self.lam = float(lam)
        self.delta = float(delta)
        self.regularize = bool(regularize)
        super().__init__(n_taps, (self.lam, self.delta, self.regularize), record_every, dtype)

    @property
    def inverse_correlation(self) -> np.ndarray:
        """Copy of the inverse correlation estimate P, shape ``(n_taps, n_taps)``."""
        return self._f.inverse_correlation()