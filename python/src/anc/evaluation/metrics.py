"""How good is the output of a filter? Scores for one mix, and convergence curves.

``e`` is the filter output (cleaned main microphone). Perfect would be ``e = s``,
the clean speech at the main microphone, so everything else in ``e`` counts as
error: noise that is left over and speech that was removed by mistake.

    SNR gain   output SNR minus input SNR [dB]
    PESQ       predicted listening quality, narrowband, about 1 (bad) to 4.5
    STOI       predicted intelligibility, 0 to 1
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from pesq import pesq
from pystoi import stoi
from scipy.linalg import solve, toeplitz
from scipy.signal import fftconvolve, lfilter

from .mixes import Mix
from .rooms import FS

SETTLED_SECONDS = 5                    # "settled" scores use the last 5 s of a mix
CURVE_BLOCK = FS // 4                  # convergence curves: one value per 250 ms


@dataclass(frozen=True)
class Scores:
    snr_gain: float
    pesq: float
    stoi: float


FAILED = Scores(-np.inf, float("nan"), float("nan"))


def _db(ratio):
    return 10 * np.log10(ratio)


def _power(a: np.ndarray) -> float:
    return float(np.mean(a ** 2))


def snr_gain_db(mix: Mix, e: np.ndarray, part: slice = slice(None)) -> float:
    """SNR improvement over the unprocessed microphone, within ``part``."""
    return float(_db(_power(mix.v[part]) / _power((e - mix.s)[part])))


def score(mix: Mix, e: np.ndarray, settled: bool = False) -> Scores:
    """Scores over the whole mix, or over its last 5 s if ``settled``.
    ``score(mix, mix.d)`` gives the unprocessed recording. A filter that blew up
    gets ``FAILED``."""
    e = np.asarray(e, dtype=np.float64)
    if e.shape != mix.d.shape:
        raise ValueError(f"expected {mix.d.shape[0]} samples, got shape {e.shape}")
    if not np.all(np.isfinite(e)) or np.max(np.abs(e)) > 100 * np.max(np.abs(mix.d)):
        return FAILED
    part = slice(-SETTLED_SECONDS * FS, None) if settled else slice(None)
    s, out = mix.s[part], e[part]
    return Scores(snr_gain_db(mix, e, part),
                  float(pesq(FS, s, out, "nb")),
                  float(stoi(s, out, FS)))


# ----------------------------------------------------------------- convergence
def gain_curve(mix: Mix, e: np.ndarray) -> np.ndarray:
    """SNR gain in every 250 ms block [dB]. Average it over several mixes before
    ``convergence_seconds``: a single curve follows the pauses of the speech."""
    n = mix.d.shape[0] // CURVE_BLOCK
    blocks = (n, CURVE_BLOCK)
    v, error = (a[:n * CURVE_BLOCK].reshape(blocks) for a in (mix.v, e - mix.s))
    return _db(np.mean(v ** 2, axis=1) / np.mean(error ** 2, axis=1))


def convergence_seconds(curve: np.ndarray) -> Optional[float]:
    """Time after which the gain stays within 3 dB of its final value (mean of the
    last 20 %), as in Milestone 1. None if it never settles."""
    final = np.mean(curve[-max(1, curve.shape[0] // 5):])
    below = np.flatnonzero(~(curve >= final - 3.0))       # NaN counts as below
    first = 0 if below.size == 0 else below[-1] + 1
    return None if first >= curve.shape[0] else first * CURVE_BLOCK / FS


# ----------------------------------------------------------- best fixed filter
def best_fixed_filter(mix: Mix, n_taps: int) -> np.ndarray:
    """Output ``e`` of the best filter that does not adapt (Wiener filter).

    It is computed from the noise ``v`` itself, which no real filter knows, and
    shows what room, filter length and speech leakage allow. A slowly adapting
    filter stays below it. It is not a strict limit: on narrowband noise a fast
    filter can beat it, because its weights follow the noise all the time."""
    n = mix.x.shape[0]
    # Correlations for lags 0 ... n_taps - 1: r = x*x, p = v*x.
    r, p = (fftconvolve(a, mix.x[::-1])[n - 1:n - 1 + n_taps] for a in (mix.x, mix.v))
    r[0] *= 1 + 1e-9                   # keeps the equations solvable
    w = solve(toeplitz(r), p, assume_a="pos")
    return mix.d - lfilter(w, 1.0, mix.x)