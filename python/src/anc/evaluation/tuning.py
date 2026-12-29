"""Which settings should each filter use? Try candidates on the tuning mixes.

All candidates are defined for ``BASE_TAPS`` taps. ``Setting.make`` scales them
to other lengths, so that the misadjustment (Milestone 1) stays about the same.
The reference has unit power, so one step size fits every noise.
"""

from __future__ import annotations

import itertools
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence

import numpy as np

from .. import cpp
from .metrics import Scores, score
from .mixes import Mix

BASE_TAPS = 256


@dataclass(frozen=True)
class Setting:
    """A filter with its parameters: LMS (mu), NLMS (mu, eps) or RLS (lam, delta).

    ``eps`` is given per tap, i.e. relative to the power of the reference. RLS is
    always regularized."""

    alg: str
    first: float                       # mu, mu, lam
    second: Optional[float] = None     # -, eps per tap, delta

    def make(self, n_taps: int = BASE_TAPS) -> cpp.AdaptiveFilter:
        scale = n_taps / BASE_TAPS
        if self.alg == "LMS":
            return cpp.LMS(n_taps, mu=self.first / scale)
        if self.alg == "NLMS":
            return cpp.NLMS(n_taps, mu=self.first, eps=self.second * n_taps)
        if self.alg == "RLS":
            return cpp.RLS(n_taps, lam=1 - (1 - self.first) / scale,
                           delta=self.second * scale, regularize=True)
        raise ValueError(f"unknown filter {self.alg!r}")

    def __str__(self) -> str:
        names = {"LMS": ("mu",), "NLMS": ("mu", "eps/tap"), "RLS": ("lam", "delta")}[self.alg]
        return ", ".join(f"{n} = {v:g}" for n, v in zip(names, (self.first, self.second)))


def _grid(alg: str, first: Iterable[float], second: Iterable[Optional[float]] = (None,)):
    return [Setting(alg, a, b) for b, a in itertools.product(second, first)]


CANDIDATES = {
    "LMS": _grid("LMS", (1e-5, 3e-5, 1e-4, 3e-4, 1e-3)),
    "NLMS": _grid("NLMS", (0.003, 0.01, 0.03, 0.1, 0.3, 1.0), (0.01, 0.1, 1.0)),
    "RLS": _grid("RLS", (0.9997, 0.9999, 0.99997, 0.99999), (1.0, 100.0, 1000.0)),
}

# Chosen from docs/tuning.md on 2026-12-29, before the comparison was run. Frozen:
# changing them after seeing the comparison would make it unfair.
#   LMS   highest average gain.
#   NLMS  0.03 dB below the highest average, but a better worst mix.
#   RLS   0.07 dB below the highest average, with a memory of 4 s instead of 12.5 s.
#         Nothing moves in the simulated rooms, so they cannot show what a long
#         memory costs in a real one.
CHOSEN = {
    "LMS": Setting("LMS", 1e-4),
    "NLMS": Setting("NLMS", 0.03, 0.1),
    "RLS": Setting("RLS", 0.99997, 100.0),
}

@dataclass(frozen=True)
class Result:
    """Scores of one setting, averaged over the mixes."""

    setting: Setting
    full: Scores                       # whole recordings
    settled: Scores                    # last 5 s
    worst_gain: float                  # lowest full-recording SNR gain of any mix [dB]


def _mean(scores: Sequence[Scores]) -> Scores:
    return Scores(*(float(np.mean([getattr(s, name) for s in scores]))
                    for name in ("snr_gain", "pesq", "stoi")))


def evaluate(settings: Sequence[Setting], mixes: Sequence[Mix], n_taps: int = BASE_TAPS,
             workers: Optional[int] = None,
             progress: Callable[[int, int], None] = lambda done, total: None) -> List[Result]:
    """Run every setting on every mix. The filters release the GIL, so plain
    threads use all CPU cores."""
    def run(job):
        setting, mix = job
        e, _ = setting.make(n_taps).process(mix.d, mix.x)
        return score(mix, e), score(mix, e, settled=True)

    jobs = list(itertools.product(settings, mixes))
    scores = []
    with ThreadPoolExecutor(workers or os.cpu_count()) as pool:
        for pair in pool.map(run, jobs):
            scores.append(pair)
            progress(len(scores), len(jobs))

    results = []
    for i, setting in enumerate(settings):
        full, settled = zip(*scores[i * len(mixes):(i + 1) * len(mixes)])
        results.append(Result(setting, _mean(full), _mean(settled),
                              min(s.snr_gain for s in full)))
    return results


def best(results: Sequence[Result]) -> Result:
    """Highest mean SNR gain over the whole recordings: rewards learning fast as
    well as a low final error."""
    return max(results, key=lambda r: r.full.snr_gain)


def on_edge(result: Result, results: Sequence[Result]) -> bool:
    """True if the main parameter is the smallest or largest one tried, so an even
    better value may lie outside the range."""
    values = [r.setting.first for r in results]
    return result.setting.first in (min(values), max(values))