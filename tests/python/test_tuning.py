"""Filter settings and the parameter sweep, on two short synthetic mixes."""

import numpy as np
import pytest

for package in ("pesq", "pystoi", "pyroomacoustics", "soundfile"):
    pytest.importorskip(package)

from anc.evaluation.metrics import FAILED, score                      # noqa: E402
from anc.evaluation.mixes import Mix                                  # noqa: E402
from anc.evaluation.rooms import FS                                   # noqa: E402
from anc.evaluation.tuning import (BASE_TAPS, CANDIDATES, CHOSEN, Setting, best,  # noqa: E402
                                   evaluate, on_edge)

TAPS = 8


def make_mix(seed):
    n = 6 * FS
    rng = np.random.default_rng(seed)
    s = rng.standard_normal(n) * (np.sin(2 * np.pi * 2 * np.arange(n) / FS) > 0)
    x = rng.standard_normal(n)
    v = np.convolve(x, [0.0, 0.8, -0.5, 0.3])[:n]
    return Mix(None, s + v, x, s, v)


@pytest.fixture(scope="module")
def mixes():
    return [make_mix(0), make_mix(1)]


@pytest.mark.parametrize("alg", ["LMS", "NLMS", "RLS"])
def test_all_candidates_are_valid(alg):
    settings = CANDIDATES[alg]
    assert len(set(settings)) == len(settings) == len({str(s) for s in settings})
    for s in settings:
        for taps in (128, BASE_TAPS, 512):
            assert s.make(taps).n_taps == taps

def test_chosen_settings_are_frozen():
    assert {alg: str(s) for alg, s in CHOSEN.items()} == {
        "LMS": "mu = 0.0001",
        "NLMS": "mu = 0.03, eps/tap = 0.1",
        "RLS": "lam = 0.99997, delta = 100",
    }
    assert all(s in CANDIDATES[alg] for alg, s in CHOSEN.items())
    
def test_scaling_keeps_the_misadjustment():
    """LMS: mu * L, RLS: (1 - lam) * L and NLMS: mu stay the same (Milestone 1)."""
    lms, nlms, rls = Setting("LMS", 1e-4), Setting("NLMS", 0.1, 0.01), Setting("RLS", 0.9999, 100.0)
    for taps in (128, 512):
        assert lms.make(taps).mu * taps == pytest.approx(1e-4 * BASE_TAPS)
        assert nlms.make(taps).mu == 0.1
        assert nlms.make(taps).eps == pytest.approx(0.01 * taps)
        f = rls.make(taps)
        assert (1 - f.lam) * taps == pytest.approx(1e-4 * BASE_TAPS)
        assert f.delta * (1 - f.lam) == pytest.approx(100.0 * 1e-4)
        assert f.regularize


def test_unknown_filter_is_rejected():
    with pytest.raises(ValueError):
        Setting("XYZ", 0.1).make()


def test_evaluate_averages_over_the_mixes(mixes):
    settings = [Setting("NLMS", 0.01, 0.01), Setting("RLS", 0.9999, 1.0)]
    results = evaluate(settings, mixes, TAPS, workers=3)
    assert [r.setting for r in results] == settings
    for r in results:
        expected = []
        for m in mixes:
            e, _ = r.setting.make(TAPS).process(m.d, m.x)
            expected.append((score(m, e), score(m, e, settled=True)))
        assert r.full.snr_gain == pytest.approx(np.mean([a.snr_gain for a, _ in expected]))
        assert r.full.pesq == pytest.approx(np.mean([a.pesq for a, _ in expected]))
        assert r.settled.stoi == pytest.approx(np.mean([b.stoi for _, b in expected]))
        assert r.worst_gain == min(a.snr_gain for a, _ in expected)


def test_a_setting_that_blows_up_never_wins(mixes):
    unstable, stable = Setting("LMS", 1.0), Setting("LMS", 1e-4)
    results = evaluate([unstable, stable], mixes, TAPS)
    assert results[0].full.snr_gain == FAILED.snr_gain
    assert best(results).setting == stable


def test_progress_and_edge(mixes):
    seen = []
    settings = [Setting("NLMS", mu, 0.01) for mu in (0.001, 0.01, 1.0)]
    results = evaluate(settings, mixes, TAPS, progress=lambda done, total: seen.append((done, total)))
    assert seen == [(i, 6) for i in range(1, 7)]
    assert [on_edge(r, results) for r in results] == [True, False, True]