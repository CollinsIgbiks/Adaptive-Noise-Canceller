"""Known plant (noise path) used by the synthetic test bench."""

from __future__ import annotations

import numpy as np

PLANT_TAPS = 32
PLANT_TAU = 8.0          # decay constant in taps
PLANT_SEED = 1234        # fixed: same h in every run (decision log, question 3)
PLANT_SEED_AFTER = 5678  # second plant for case E (the sudden change)


def make_plant(n_taps: int = PLANT_TAPS, tau: float = PLANT_TAU,
               seed: int = PLANT_SEED) -> np.ndarray:
    """Decaying random FIR ``h[k] ~ N(0,1) * exp(-k/tau)``, normalized to unit energy."""
    rng = np.random.default_rng(seed)
    h = rng.standard_normal(n_taps) * np.exp(-np.arange(n_taps) / tau)
    return h / np.linalg.norm(h)