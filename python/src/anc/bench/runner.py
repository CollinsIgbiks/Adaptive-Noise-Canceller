"""Ensemble runner: run one filter on R independent realizations of a scenario
and average the learning curves (decision log, question 5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from ..reference import AdaptiveFilter
from . import metrics
from .scenarios import Scenario


@dataclass
class EnsembleResult:
    runs: int
    block: int                         # curve resolution in samples
    index: np.ndarray                  # sample index of each curve point
    excess_mse: np.ndarray             # mean over runs of block power of (v - y)
    misalignment: Optional[np.ndarray] # mean over runs of ||w - h||^2/||h||^2 (None: no plant)
    noise_floor: float                 # mean measurement-noise power
    final_weights: np.ndarray          # mean over runs
    example_history: np.ndarray        # weight history of the first run (for trajectory plots)
    scenarios: List[Scenario] = field(default_factory=list)   # kept only if keep_scenarios
    outputs: List[tuple] = field(default_factory=list)        # (e, y) per run, if kept

    @property
    def misadjustment(self) -> float:
        """Steady-state excess MSE divided by the measurement-noise power."""
        return metrics.steady_state(self.excess_mse) / self.noise_floor


def run_ensemble(make_scenario: Callable[[int], Scenario],
                 make_filter: Callable[..., AdaptiveFilter],
                 runs: int, block: int = 10, seed0: int = 0,
                 keep_scenarios: bool = False) -> EnsembleResult:
    """Average learning curves over ``runs`` realizations (seeds ``seed0 .. seed0+runs-1``).

    ``make_filter(record_every=block)`` must return a fresh filter. Weights are
    recorded every ``block`` samples (after the update at the first sample of
    each block); the excess MSE is averaged over the same blocks.
    """
    exc_sum = mis_sum = None
    noise = 0.0
    w_sum = None
    example = None
    kept_s, kept_o = [], []

    for r in range(runs):
        sc = make_scenario(seed0 + r)
        f = make_filter(record_every=block)
        e, y = f.process(sc.d, sc.x)

        exc = metrics.block_power(sc.v - y, block)
        nb = exc.shape[0]
        idx = f.history_index[:nb]
        exc_sum = exc if exc_sum is None else exc_sum + exc

        if sc.plants:
            mis = metrics.misalignment(f.weight_history[:nb], sc.plant_at(idx))
            mis_sum = mis if mis_sum is None else mis_sum + mis

        noise += float(np.mean(sc.m ** 2))
        w_sum = f.weights if w_sum is None else w_sum + f.weights
        if example is None:
            example = f.weight_history
        if keep_scenarios:
            kept_s.append(sc)
            kept_o.append((e, y))

    return EnsembleResult(
        runs=runs, block=block, index=idx,
        excess_mse=exc_sum / runs,
        misalignment=None if mis_sum is None else mis_sum / runs,
        noise_floor=noise / runs,
        final_weights=w_sum / runs,
        example_history=example,
        scenarios=kept_s, outputs=kept_o,
    )