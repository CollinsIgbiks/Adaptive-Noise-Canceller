"""Synthetic test-bench scenarios (cases A-E from the decision log).

Every scenario uses the noise-canceller structure

    x  reference noise (what the filter sees)
    v  noise reaching the primary input (v = h * x for cases A, B, D, E)
    d  = s + v + m     primary input: wanted signal s, noise v, measurement noise m

and keeps ``s``, ``v`` and ``m`` separately, so metrics can use the true
residual ``v - y`` instead of estimating it.

Each generator takes a ``seed`` for the noise realization; the plant is fixed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .plant import PLANT_SEED_AFTER, make_plant

FS = 8000.0              # sample rate for the synthetic cases [Hz]
FS_HUM = 1000.0          # case C sample rate (see decision log, calibration 1)
NOISE_FLOOR_DB = -40.0   # measurement noise power relative to v
SINE_POWER_DB = -20.0    # case B: wanted sine power relative to v (calibration 2)


@dataclass
class Scenario:
    name: str
    d: np.ndarray                    # primary input
    x: np.ndarray                    # reference input
    s: np.ndarray                    # wanted signal
    v: np.ndarray                    # noise component of d (what the filter should cancel)
    m: np.ndarray                    # measurement noise
    plants: List[Tuple[int, np.ndarray]] = field(default_factory=list)
    """``[(start_sample, h), ...]``; empty when no FIR plant applies (case C)."""
    info: dict = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return self.d.shape[0]

    def plant_at(self, n: np.ndarray) -> np.ndarray:
        """True plant for each sample index in ``n``, shape ``(len(n), L)``."""
        if not self.plants:
            raise ValueError(f"scenario {self.name!r} has no FIR plant")
        n = np.asarray(n)
        starts = np.array([p[0] for p in self.plants])
        which = np.searchsorted(starts, n, side="right") - 1
        H = np.stack([p[1] for p in self.plants])
        return H[which]


# ------------------------------------------------------------------ helpers
def _filter(h: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Causal FIR filtering, zeros before the start (same convention as the filters)."""
    return np.convolve(x, h)[: x.shape[0]]


def _measurement_noise(rng, v: np.ndarray, floor_db: float) -> np.ndarray:
    sigma = np.sqrt(np.mean(v ** 2) * 10 ** (floor_db / 10))
    return sigma * rng.standard_normal(v.shape[0])


def _ar1(rng, n: int, a: float) -> np.ndarray:
    """Unit-variance AR(1): x[n] = a x[n-1] + sqrt(1-a^2) w[n], started in steady state."""
    w = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = w[0]
    g = np.sqrt(1.0 - a * a)
    for i in range(1, n):
        x[i] = a * x[i - 1] + g * w[i]
    return x


def _assemble(name, s, v, x, rng, plants, floor_db, info):
    m = _measurement_noise(rng, v, floor_db)
    return Scenario(name=name, d=s + v + m, x=x, s=s, v=v, m=m, plants=plants, info=info)


# -------------------------------------------------------------------- cases
def case_a(seed: int, n: int = 5000, h: Optional[np.ndarray] = None,
           floor_db: float = NOISE_FLOOR_DB) -> Scenario:
    """A: white reference, no wanted signal: pure system identification."""
    rng = np.random.default_rng(seed)
    h = make_plant() if h is None else h
    x = rng.standard_normal(n)
    v = _filter(h, x)
    return _assemble("A", np.zeros(n), v, x, rng, [(0, h)], floor_db, {})


def case_b(seed: int, n: int = 5000, f0: float = 440.0, amp: Optional[float] = None,
           floor_db: float = NOISE_FLOOR_DB) -> Scenario:
    """B: weak sine as the wanted signal, white reference noise.
    The canceller must remove v and leave the sine untouched. By default the
    sine power is ``SINE_POWER_DB`` relative to v (v has unit power)."""
    rng = np.random.default_rng(seed)
    h = make_plant()
    x = rng.standard_normal(n)
    v = _filter(h, x)
    if amp is None:
        amp = np.sqrt(2.0 * 10 ** (SINE_POWER_DB / 10))
    phase = rng.uniform(0, 2 * np.pi)
    s = amp * np.sin(2 * np.pi * f0 * np.arange(n) / FS + phase)
    return _assemble("B", s, v, x, rng, [(0, h)], floor_db, {"f0": f0, "amp": amp})


HUM_AMPS = (1.0, 0.5, 0.25)    # amplitudes of 50, 100, 150 Hz in the primary input


def case_c(seed: int, n: int = 8000, f_mains: float = 50.0, ref_offset: float = 0.0,
           fs: float = FS_HUM, floor_db: float = NOISE_FLOOR_DB) -> Scenario:
    """C: mains hum with harmonics; reference is a sum of sinusoids.

    The hum in the primary has fixed amplitudes ``HUM_AMPS`` and random phases.
    The reference has unit-amplitude harmonics at ``k * (f_mains + ref_offset)``
    with independent random phases. With ``ref_offset = 0`` an FIR filter can
    cancel the hum exactly; with an offset it has to keep rotating its phase.
    No wanted signal (s = 0); no FIR plant, so misalignment does not apply.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n) / fs
    ks = np.arange(1, len(HUM_AMPS) + 1)
    ph_v = rng.uniform(0, 2 * np.pi, len(ks))
    ph_x = rng.uniform(0, 2 * np.pi, len(ks))
    v = sum(a * np.sin(2 * np.pi * k * f_mains * t + p) for a, k, p in zip(HUM_AMPS, ks, ph_v))
    f_ref = f_mains + ref_offset
    x = sum(np.sin(2 * np.pi * k * f_ref * t + p) for k, p in zip(ks, ph_x))
    info = {"f_mains": f_mains, "ref_offset": ref_offset, "fs": fs,
            "harmonics": tuple(ks * f_mains)}
    return _assemble("C", np.zeros(n), v, x, rng, [], floor_db, info)


def case_d(seed: int, n: int = 30000, a: float = 0.9,
           floor_db: float = NOISE_FLOOR_DB) -> Scenario:
    """D: coloured AR(1) reference. Eigenvalue spread approx ((1+a)/(1-a))**2."""
    rng = np.random.default_rng(seed)
    h = make_plant()
    x = _ar1(rng, n, a)
    v = _filter(h, x)
    spread = ((1 + a) / (1 - a)) ** 2
    return _assemble("D", np.zeros(n), v, x, rng, [(0, h)], floor_db,
                     {"a": a, "eigen_spread_approx": spread})


def case_e(seed: int, n: int = 20000, n_change: Optional[int] = None,
           floor_db: float = NOISE_FLOOR_DB) -> Scenario:
    """E: white reference; the plant switches from h1 to h2 at ``n_change``."""
    rng = np.random.default_rng(seed)
    n_change = n // 2 if n_change is None else n_change
    h1 = make_plant()
    h2 = make_plant(seed=PLANT_SEED_AFTER)
    x = rng.standard_normal(n)
    v = np.concatenate([_filter(h1, x)[:n_change], _filter(h2, x)[n_change:]])
    return _assemble("E", np.zeros(n), v, x, rng, [(0, h1), (n_change, h2)], floor_db,
                     {"n_change": n_change})