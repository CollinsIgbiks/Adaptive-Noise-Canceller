"""Scores with known answers."""

import numpy as np
import pytest

for package in ("pesq", "pystoi", "pyroomacoustics", "soundfile"):
    pytest.importorskip(package)

from pesq import pesq                                                 # noqa: E402
from pystoi import stoi                                               # noqa: E402

from anc.cpp import RLS                                               # noqa: E402
from anc.evaluation.metrics import (CURVE_BLOCK, FAILED, best_fixed_filter,  # noqa: E402
                                    convergence_seconds, gain_curve, score, snr_gain_db)
from anc.evaluation.mixes import Mix                                  # noqa: E402
from anc.evaluation.rooms import FS                                   # noqa: E402

N = 10 * FS
H = np.array([0.0, 0.8, -0.5, 0.3, 0.2, -0.1, 0.05, 0.02])           # noise path


@pytest.fixture(scope="module")
def mix():
    """Speech-like bursts at 0 dB SNR; white reference, 8-tap noise path."""
    rng = np.random.default_rng(0)
    s = rng.standard_normal(N) * (np.sin(2 * np.pi * 2 * np.arange(N) / FS) > 0)
    s = np.convolve(s, np.ones(4) / 4)[:N]
    x = rng.standard_normal(N)
    v = np.convolve(x, H)[:N]
    v *= np.sqrt(np.mean(s ** 2) / np.mean(v ** 2))
    return Mix(None, s + v, x, s, v)


# -------------------------------------------------------------------- SNR gain
def test_unprocessed_recording_has_no_gain(mix):
    assert snr_gain_db(mix, mix.d) == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("left, gain", [(0.1, 20.0), (0.5, 6.0206), (2.0, -6.0206)])
def test_gain_for_remaining_noise(mix, left, gain):
    assert snr_gain_db(mix, mix.s + left * mix.v) == pytest.approx(gain, abs=1e-3)


def test_removed_speech_counts_as_error(mix):
    """No noise left, but half of the speech is gone too: error = s / 2."""
    assert snr_gain_db(mix, 0.5 * mix.s) == pytest.approx(6.0206, abs=1e-3)


def test_settled_scores_ignore_the_start(mix):
    e = mix.d.copy()
    e[N // 2:] = (mix.s + 0.1 * mix.v)[N // 2:]
    assert score(mix, e, settled=True).snr_gain == pytest.approx(20.0, abs=1e-6)
    assert score(mix, e).snr_gain == pytest.approx(3.0, abs=0.2)     # half the noise power


# ---------------------------------------------------------------- PESQ and STOI
def test_clean_speech_gets_the_best_scores(mix):
    best = score(mix, mix.s + 1e-9 * mix.v)
    assert best.pesq == pytest.approx(4.549, abs=0.01)
    assert best.stoi == pytest.approx(1.0, abs=1e-3)


def test_less_noise_scores_higher(mix):
    results = [score(mix, mix.s + left * mix.v) for left in (2.0, 1.0, 0.3, 0.05)]
    for name in ("snr_gain", "pesq", "stoi"):
        values = [getattr(r, name) for r in results]
        assert values == sorted(values) and values[0] < values[-1], name


def test_clean_speech_is_the_reference_signal(mix):
    """PESQ and STOI are not symmetric: the clean signal comes first."""
    e = mix.s + 0.5 * mix.v
    r = score(mix, e)
    assert r.pesq == pesq(FS, mix.s, e, "nb") != pesq(FS, e, mix.s, "nb")
    assert r.stoi == stoi(mix.s, e, FS) != stoi(e, mix.s, FS)


# --------------------------------------------------------------------- failure
@pytest.mark.parametrize("bad", [np.nan, np.inf, 1e6])
def test_filter_that_blew_up(mix, bad):
    e = mix.d.copy()
    e[N // 2] = bad
    assert score(mix, e) is FAILED


def test_wrong_length_is_rejected(mix):
    with pytest.raises(ValueError):
        score(mix, mix.d[:-1])


# ----------------------------------------------------------------- convergence
def test_gain_curve(mix):
    left = np.ones(N)
    left[4 * CURVE_BLOCK:] = 0.1                                      # 20 dB from 1 s on
    curve = gain_curve(mix, mix.s + left * mix.v)
    assert curve.shape == (40,)
    np.testing.assert_allclose(curve[:4], 0.0, atol=1e-9)
    np.testing.assert_allclose(curve[4:], 20.0, atol=1e-9)
    assert convergence_seconds(curve) == 1.0


def test_convergence_time():
    t = np.arange(40) * 0.25
    ramp = np.minimum(20.0, 4 * t)                       # reaches 17 dB at 4.25 s
    assert convergence_seconds(ramp) == 4.25
    dip = ramp.copy()
    dip[24] = 10.0                                       # drops out again at 6 s
    assert convergence_seconds(dip) == 6.25
    assert convergence_seconds(np.full(40, 5.0)) == 0.0  # settled from the start
    assert convergence_seconds(np.full(40, np.nan)) is None


# ----------------------------------------------------------- best fixed filter
def test_best_fixed_filter_with_enough_taps(mix):
    assert snr_gain_db(mix, best_fixed_filter(mix, 8)) > 60


def test_short_fixed_filter_leaves_the_missing_tail(mix):
    """White reference: 3 taps can remove exactly the first 3 taps of the path."""
    expected = 10 * np.log10(np.sum(H ** 2) / np.sum(H[3:] ** 2))
    assert snr_gain_db(mix, best_fixed_filter(mix, 3)) == pytest.approx(expected, abs=0.1)


def test_adaptive_filter_stays_below_the_best_fixed_filter(mix):
    """True for white noise; not for narrowband noise, see best_fixed_filter."""
    e, _ = RLS(3, lam=0.9999, delta=0.01).process(mix.d, mix.x)
    best = snr_gain_db(mix, best_fixed_filter(mix, 3))
    assert best - 0.5 < snr_gain_db(mix, e) < best