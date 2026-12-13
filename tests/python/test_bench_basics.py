"""Unit tests for the bench building blocks (plan step 4).
The pass criteria per case come in step 5."""

import numpy as np
import pytest

from anc.bench import (FS, FS_HUM, block_power, case_a, case_b, case_c, case_d, case_e,
                       config, convergence_index, make_plant, misalignment,
                       run_ensemble, steady_state, theory, to_db, tone_amplitude)
from anc.reference import NLMS


# --------------------------------------------------------------------- plant
def test_plant_unit_energy_and_deterministic():
    h = make_plant()
    assert h.shape == (32,)
    assert np.isclose(np.sum(h ** 2), 1.0)
    np.testing.assert_array_equal(h, make_plant())
    assert not np.allclose(h, make_plant(seed=5678))


# ----------------------------------------------------------------- scenarios
@pytest.mark.parametrize("make", [case_a, case_b, case_c, case_d, case_e])
def test_scenario_parts_add_up_and_are_reproducible(make):
    sc = make(seed=3, n=2000)
    np.testing.assert_allclose(sc.d, sc.s + sc.v + sc.m, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(sc.d, make(seed=3, n=2000).d)
    assert not np.array_equal(sc.d, make(seed=4, n=2000).d)


@pytest.mark.parametrize("make", [case_a, case_b, case_c, case_d, case_e])
def test_noise_floor_is_minus_40_db(make):
    sc = make(seed=0, n=4000)
    ratio_db = to_db(np.mean(sc.m ** 2) / np.mean(sc.v ** 2))
    assert abs(ratio_db - (-40.0)) < 0.5


def test_case_a_v_is_plant_filtered_reference():
    sc = case_a(seed=1, n=500)
    h = sc.plants[0][1]
    np.testing.assert_allclose(sc.v, np.convolve(sc.x, h)[:500], atol=1e-12)


def test_case_b_sine_is_minus_20_db():
    sc = case_b(seed=0, n=5000)
    assert abs(to_db(np.mean(sc.s ** 2) / np.mean(sc.v ** 2)) - (-20.0)) < 0.5


def test_case_c_hum_frequencies_and_rate():
    sc = case_c(seed=0)
    assert sc.info["fs"] == FS_HUM
    assert sc.info["harmonics"] == (50.0, 100.0, 150.0)
    for f, a in zip(sc.info["harmonics"], (1.0, 0.5, 0.25)):
        assert np.isclose(tone_amplitude(sc.v, f, FS_HUM), a, rtol=1e-6)


def test_case_d_unit_variance():
    assert abs(np.var(case_d(seed=0, n=30000, a=0.9).x) - 1.0) < 0.15


def test_case_e_plant_switches():
    sc = case_e(seed=0, n=2000, n_change=1000)
    H = sc.plant_at(np.array([0, 999, 1000, 1999]))
    np.testing.assert_array_equal(H[0], H[1])
    np.testing.assert_array_equal(H[2], H[3])
    assert not np.array_equal(H[1], H[2])
    h2 = sc.plants[1][1]
    np.testing.assert_allclose(sc.v[1000:], np.convolve(sc.x, h2)[1000:2000], atol=1e-12)


# ------------------------------------------------------------------- metrics
def test_misalignment_basic_and_padding():
    h = make_plant()
    assert misalignment(h, h)[0] == 0.0
    assert np.isclose(misalignment(np.zeros(32), h)[0], 1.0)
    assert np.isclose(misalignment(h[:16], h)[0], np.sum(h[16:] ** 2))


def test_block_power():
    r = np.array([1.0, 1.0, 2.0, 2.0, 3.0])
    np.testing.assert_array_equal(block_power(r, 2), [1.0, 4.0])


def test_convergence_index_on_known_curve():
    n = np.arange(1000)
    curve = np.exp(-n / 50.0) + 1e-4            # decays to a floor of -40 dB
    i = convergence_index(curve)
    # within 3 dB of 1e-4 when exp(-n/50) <= 1e-4 (curve <= 2e-4)
    assert abs(i - 50 * np.log(1e4)) <= 1.5
    assert convergence_index(np.full(100, 0.3)) == 0


def test_convergence_index_none_if_not_settled():
    curve = np.ones(100)
    curve[-1] = 100.0
    assert convergence_index(curve) is None


def test_tone_amplitude_exact():
    t = np.arange(4000) / FS
    x = 0.37 * np.sin(2 * np.pi * 440 * t + 1.1)
    assert np.isclose(tone_amplitude(x, 440, FS), 0.37, rtol=1e-9)


# -------------------------------------------------------------------- theory
def test_theory_values():
    assert np.isclose(theory.nlms_misadjustment(0.5), 1 / 3)
    assert np.isclose(theory.lms_misadjustment(0.005, 32, 1.0), 0.08 / 0.92)
    assert np.isclose(theory.rls_misadjustment(0.999, 32), 32 * 0.001 / 1.999)
    assert np.isclose(theory.rls_reconvergence(1.0, np.exp(-2.0), 0.999), 1000.0)
    with pytest.raises(ValueError):
        theory.lms_misadjustment(1.0, 32, 1.0)


# -------------------------------------------------------------------- runner
def test_runner_single_run_matches_direct_processing():
    make = lambda **kw: NLMS(32, mu=0.5, **kw)
    res = run_ensemble(lambda s: case_a(s, n=1000), make, runs=1, block=10, seed0=7)
    sc = case_a(7, n=1000)
    f = make(record_every=10)
    e, y = f.process(sc.d, sc.x)
    np.testing.assert_allclose(res.excess_mse, block_power(sc.v - y, 10))
    np.testing.assert_allclose(res.misalignment, misalignment(f.weight_history, sc.plants[0][1]))
    np.testing.assert_array_equal(res.final_weights, f.weights)
    np.testing.assert_array_equal(res.index, np.arange(0, 1000, 10))


def test_runner_converges_on_case_a():
    """Smoke test only; the real pass criteria come in step 5."""
    filters = config.make_filters()
    res = run_ensemble(lambda s: case_a(s, n=3000), filters["NLMS"], runs=5)
    assert to_db(steady_state(res.misalignment)) < -35
    assert res.misalignment[0] > 0.5            # starts near 0 dB


def test_case_c_has_no_misalignment():
    filters = config.make_filters(ref_power=1.5)
    res = run_ensemble(lambda s: case_c(s, n=1000), filters["NLMS"], runs=2)
    assert res.misalignment is None