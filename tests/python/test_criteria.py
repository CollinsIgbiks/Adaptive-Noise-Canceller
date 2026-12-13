"""Pass criteria per bench case (plan step 5; decision log, test bench).

Every test runs at R = 20 (CI) and again at R = 100 when run with
``pytest -m slow``. Ensembles are cached, so each (case, filter, R) runs once.
"""

from functools import lru_cache

import numpy as np
import pytest

from anc.bench import (FS, FS_HUM, case_a, case_b, case_c, case_d, case_e, config,
                       convergence_index, make_plant, misalignment, run_ensemble,
                       steady_state, theory, to_db, tone_amplitude)
from anc.bench.plant import PLANT_SEED_AFTER

ALGS = ("LMS", "NLMS", "RLS")
L = 32
BLOCK = config.BLOCK
R_VALUES = [20, pytest.param(100, marks=pytest.mark.slow)]

CASES = {
    "A": lambda s: case_a(s, n=config.RUN_LENGTH["A"]),
    "B": lambda s: case_b(s, n=config.RUN_LENGTH["B"]),
    "C": lambda s: case_c(s, n=config.RUN_LENGTH["C"]),
    "D_low": lambda s: case_d(s, n=config.RUN_LENGTH["D"], a=0.5),
    "D_high": lambda s: case_d(s, n=config.RUN_LENGTH["D"], a=0.9),
    "E": lambda s: case_e(s, n=config.RUN_LENGTH["E"]),
}
KEEP = {"B", "C"}                       # cases whose outputs the criteria inspect
REF_POWER = {"C": 1.5}                  # three unit-amplitude sinusoids


@lru_cache(maxsize=None)
def ensemble(case, alg, runs, n_taps=L, rls_lam=config.RLS_LAM):
    make = config.make_filters(n_taps, REF_POWER.get(case, 1.0), rls_lam)[alg]
    return run_ensemble(CASES[case], make, runs, block=BLOCK, keep_scenarios=case in KEEP)


def misadjustment_theory(alg, n_taps=L, ref_power=1.0):
    if alg == "LMS":
        return theory.lms_misadjustment(config.LMS_MU, n_taps, ref_power)
    if alg == "NLMS":
        return theory.nlms_misadjustment(config.NLMS_MU)
    return theory.rls_misadjustment(config.RLS_LAM, n_taps)


def conv_samples(res, curve):
    """Convergence time in samples, measured from the start of ``curve``."""
    i = convergence_index(curve)
    assert i is not None, "curve never settles"
    return i * res.block


def last_fifth(x):
    return x[int(0.8 * x.shape[0]):]


# ------------------------------------------------------------------ all cases
@pytest.mark.parametrize("runs", R_VALUES)
@pytest.mark.parametrize("alg", ALGS)
@pytest.mark.parametrize("case", list(CASES))
def test_all_finite_and_no_divergence(case, alg, runs):
    res = ensemble(case, alg, runs)
    assert np.all(np.isfinite(res.excess_mse))
    assert np.all(np.isfinite(res.final_weights))
    if res.misalignment is None:
        return
    assert np.all(np.isfinite(res.misalignment))
    if case == "E":
        # The plant change itself makes misalignment jump to M0 = ||h1-h2||^2/||h2||^2
        # (+1.28 dB). No divergence: <= 0 dB before the change, <= M0 after it.
        m1, m2 = split_at_change(res)
        assert np.max(to_db(m1[L // BLOCK:])) <= 0.0
        M0 = float(misalignment(make_plant(), make_plant(seed=PLANT_SEED_AFTER))[0])
        assert np.max(m2) <= M0
    else:
        assert np.max(to_db(res.misalignment[res.index >= L])) <= 0.0


# ---------------------------------------------------------------------- case A
@pytest.mark.parametrize("runs", R_VALUES)
@pytest.mark.parametrize("alg", ALGS)
def test_a_steady_state_misalignment(alg, runs):
    res = ensemble("A", alg, runs)
    assert to_db(steady_state(res.misalignment)) <= -35.0


@pytest.mark.parametrize("runs", R_VALUES)
def test_a_nlms_misadjustment_matches_theory(runs):
    res = ensemble("A", "NLMS", runs)
    measured = to_db(res.misadjustment)
    predicted = to_db(theory.nlms_misadjustment(config.NLMS_MU))
    assert abs(measured - predicted) <= 1.5, (measured, predicted)


@pytest.mark.parametrize("runs", R_VALUES)
@pytest.mark.parametrize("alg", ALGS)
def test_a_undermodelled_floor(alg, runs):
    n_taps = 16
    res = ensemble("A", alg, runs, n_taps=n_taps)
    M = misadjustment_theory(alg, n_taps)
    predicted = theory.undermodelled_floor(make_plant(), n_taps, M, res.noise_floor)
    measured = steady_state(res.excess_mse)
    assert abs(to_db(measured) - to_db(predicted)) <= 1.0, (to_db(measured), to_db(predicted))


# ---------------------------------------------------------------------- case B
@pytest.mark.parametrize("runs", R_VALUES)
@pytest.mark.parametrize("alg", ALGS)
def test_b_noise_reduction_matches_widrow(alg, runs):
    res = ensemble("B", alg, runs)
    v_pow = np.mean([np.mean(last_fifth(sc.v) ** 2) for sc in res.scenarios])
    resid = np.mean([np.mean(last_fifth(e - sc.s) ** 2)
                     for sc, (e, _) in zip(res.scenarios, res.outputs)])
    s_pow = res.scenarios[0].info["amp"] ** 2 / 2
    predicted = theory.widrow_noise_reduction(misadjustment_theory(alg), v_pow, s_pow,
                                              res.noise_floor)
    measured = v_pow / resid
    assert abs(to_db(measured) - to_db(predicted)) <= 1.5, (to_db(measured), to_db(predicted))


@pytest.mark.parametrize("runs", R_VALUES)
@pytest.mark.parametrize("alg", ALGS)
def test_b_sine_preserved(alg, runs):
    res = ensemble("B", alg, runs)
    ratios = [tone_amplitude(last_fifth(e), sc.info["f0"], FS) / sc.info["amp"]
              for sc, (e, _) in zip(res.scenarios, res.outputs)]
    assert abs(20 * np.log10(np.mean(ratios))) <= 0.1


# ---------------------------------------------------------------------- case C
@pytest.mark.parametrize("runs", R_VALUES)
@pytest.mark.parametrize("alg", ALGS)
def test_c_hum_attenuation(alg, runs):
    res = ensemble("C", alg, runs)
    for sc, (e, _) in zip(res.scenarios, res.outputs):
        for f in sc.info["harmonics"]:
            att = 20 * np.log10(tone_amplitude(last_fifth(sc.v), f, FS_HUM)
                                / tone_amplitude(last_fifth(e), f, FS_HUM))
            assert att >= 40.0, (f, att)


# ---------------------------------------------------------------------- case D
@pytest.mark.parametrize("runs", R_VALUES)
def test_d_order_at_high_spread(runs):
    t = {alg: conv_samples(r, r.misalignment)
         for alg in ALGS for r in [ensemble("D_high", alg, runs)]}
    assert t["RLS"] < t["NLMS"] < t["LMS"], t


@pytest.mark.parametrize("runs", R_VALUES)
def test_d_rls_fast_start(runs):
    res = ensemble("D_high", "RLS", runs)
    below = np.flatnonzero(to_db(res.misalignment) <= -30.0)
    assert below.size and res.index[below[0]] <= 4 * L


@pytest.mark.parametrize("runs", R_VALUES)
def test_d_lms_slows_with_spread(runs):
    low = ensemble("D_low", "LMS", runs)
    high = ensemble("D_high", "LMS", runs)
    assert conv_samples(high, high.misalignment) > conv_samples(low, low.misalignment)


# ---------------------------------------------------------------------- case E
def split_at_change(res):
    n_change = config.RUN_LENGTH["E"] // 2
    before = res.index < n_change
    return res.misalignment[before], res.misalignment[~before]


@pytest.mark.parametrize("runs", R_VALUES)
@pytest.mark.parametrize("alg", ALGS)
def test_e_same_steady_state_after_change(alg, runs):
    m1, m2 = split_at_change(ensemble("E", alg, runs))
    assert abs(to_db(steady_state(m1)) - to_db(steady_state(m2))) <= 1.0


@pytest.mark.parametrize("runs", R_VALUES)
@pytest.mark.parametrize("alg", ["LMS", "NLMS"])
def test_e_lms_family_reconverges(alg, runs):
    res = ensemble("E", alg, runs)
    m1, m2 = split_at_change(res)
    t1, t2 = conv_samples(res, m1), conv_samples(res, m2)
    assert t2 <= 1.5 * t1, (t1, t2)


@pytest.mark.parametrize("runs", R_VALUES)
def test_e_rls_reconverges_as_predicted(runs):
    res = ensemble("E", "RLS", runs)
    _, m2 = split_at_change(res)
    h1, h2 = make_plant(), make_plant(seed=PLANT_SEED_AFTER)
    M0 = float(misalignment(h1, h2)[0])
    predicted = theory.rls_reconvergence(M0, steady_state(m2), config.RLS_LAM)
    measured = conv_samples(res, m2)
    assert abs(measured - predicted) <= 0.2 * predicted, (measured, predicted)


@pytest.mark.parametrize("runs", R_VALUES)
def test_e_rls_without_forgetting_gets_stuck(runs):
    """Documented failure case: with lam = 1, RLS averages old and new plant."""
    res = ensemble("E", "RLS", runs, rls_lam=1.0)
    _, m2 = split_at_change(res)
    assert to_db(steady_state(m2)) > -10.0