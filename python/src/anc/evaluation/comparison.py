"""The final comparison: LMS, NLMS and RLS with the frozen settings.

Four studies. Every filter runs on every mix of a study.

    main     all 96 comparison mixes, 256 taps
    length   16 of these mixes with 128 and 512 taps
    white    white noise instead of a recording (4 mixes)
    distant  48 of the mixes with the reference 1.0 m from the noise source, so
             that more speech leaks into it (known weak spot)

Two extra "methods" put the results into perspective: the unprocessed recording
and the best filter that does not adapt (``metrics.best_fixed_filter``).
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from .metrics import Scores, best_fixed_filter, convergence_seconds, gain_curve, score
from .mixes import WHITE, Mix, MixSpec, comparison_set, load_mix
from .tuning import BASE_TAPS, CHOSEN

FILTERS = tuple(CHOSEN)                # LMS, NLMS, RLS
UNPROCESSED = "Unprocessed"
BEST_FIXED = "Best fixed filter"
METHODS = (UNPROCESSED, *FILTERS, BEST_FIXED)
DISTANT = 1.0                          # reference to noise source [m]


@dataclass(frozen=True)
class Job:
    study: str
    spec: MixSpec
    taps: Tuple[int, ...] = (BASE_TAPS,)


@dataclass(frozen=True)
class Record:
    """Result of one method on one mix."""

    study: str
    spec: MixSpec
    method: str
    taps: int
    full: Scores                       # whole recording
    settled: Scores                    # last 5 s
    curve: np.ndarray                  # SNR gain every 250 ms [dB]


def plan(specs: Sequence[MixSpec]) -> List[Job]:
    """All jobs, given the 96 comparison mixes."""
    speakers = list(dict.fromkeys(s.speaker for s in specs))      # two women, two men
    few = [s for s in specs if s.speaker in (speakers[0], speakers[-1])]
    few_0db = [s for s in few if s.snr_db == 0]
    white = {(s.speaker, s.room): replace(s, noise=WHITE, noise_start=int(s.speaker))
             for s in few_0db}
    return ([Job("main", s) for s in specs]
            + [Job("length", s, (128, 512)) for s in few_0db]
            + [Job("white", s) for s in white.values()]
            + [Job("distant", replace(s, ref_distance=DISTANT)) for s in few])


def clean(method: str, mix: Mix, taps: int) -> np.ndarray:
    """Output of one method."""
    if method == UNPROCESSED:
        return mix.d
    if method == BEST_FIXED:
        return best_fixed_filter(mix, taps)
    return CHOSEN[method].make(taps).process(mix.d, mix.x)[0]


def _run_job(job: Job, data_dir: Path) -> List[Record]:
    mix = load_mix(job.spec, data_dir)
    records = []
    for taps in job.taps:
        for method in METHODS:
            e = clean(method, mix, taps)
            records.append(Record(job.study, job.spec, method, taps, score(mix, e),
                                  score(mix, e, settled=True), gain_curve(mix, e)))
    return records


def run(jobs: Sequence[Job], data_dir: Path, workers: Optional[int] = None,
        progress: Callable[[int, int], None] = lambda done, total: None) -> List[Record]:
    records: List[Record] = []
    with ThreadPoolExecutor(workers or os.cpu_count()) as pool:
        for done, result in enumerate(pool.map(lambda j: _run_job(j, data_dir), jobs), 1):
            records += result
            progress(done, len(jobs))
    return records


# --------------------------------------------------------------------- summary
def select(records: Sequence[Record], study: str, method: str, taps: int = BASE_TAPS,
           **spec) -> List[Record]:
    """Records of a study, e.g. ``select(r, "main", "RLS", room="treated")``."""
    return [r for r in records if (r.study, r.method, r.taps) == (study, method, taps)
            and all(getattr(r.spec, k) == v for k, v in spec.items())]


def mean(records: Sequence[Record], name: str = "snr_gain", settled: bool = False) -> float:
    if not records:
        raise ValueError("no records match")
    return float(np.mean([getattr(r.settled if settled else r.full, name) for r in records]))


def mean_curve(records: Sequence[Record]) -> np.ndarray:
    return np.mean([r.curve for r in records], axis=0)


def convergence(records: Sequence[Record]) -> Optional[float]:
    """Convergence time of the average curve [s]. Loud speech pushes the gain down
    for a moment; a running median over 5 blocks (1.25 s) ignores such dips."""
    curve = np.pad(mean_curve(records), 2, mode="edge")
    return convergence_seconds(np.median(np.lib.stride_tricks.sliding_window_view(curve, 5), axis=1))


def same_mixes(records: Sequence[Record], as_in: Sequence[Record]) -> List[Record]:
    """The records whose mix, apart from the reference distance, is in ``as_in``."""
    names = {r.spec.name for r in as_in}
    return [r for r in records if r.spec.name in names]