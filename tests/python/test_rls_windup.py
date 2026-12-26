"""RLS covariance wind-up, and the option that prevents it (regularize=True).

Silence and pure tones leave directions of the filter without excitation. There
plain RLS forgets without learning, so P grows as lam**-n until rounding ruins
the output. Long runs use the C++ filter, which must match the reference.
"""

import numpy as np
import pytest

from anc import cpp, reference
from anc.bench import (FS_HUM, case_a, case_c, case_d, case_e, config, convergence_index,
                       run_ensemble, steady_state, to_db, tone_amplitude)
from anc.bench.float32 import CONVERGENCE_TOL, STEADY_TOL_DB

L = 32
HUM_DELTA = 0.01 * 1.5            # 0.01 * power of three unit sinusoids
ATTENUATION_DB = 40.0             # hum criterion of case C


def hum_attenuation(v, y, fs=FS_HUM):
    """Smallest attenuation over the three harmonics [dB]; -inf if not finite."""
    if not np.all(np.isfinite(y)):
        return -np.inf
    return min(20 * np.log10(tone_amplitude(v, f, fs) / tone_amplitude(v - y, f, fs))
               for f in (50.0, 100.0, 150.0))


# ------------------------------------------------------------------ definition
@pytest.mark.parametrize("lib", [reference, cpp], ids=["numpy", "cpp"])
def test_p_is_the_inverse_of_the_regularized_correlation(lib):
    """Independent check: accumulate inv(P) directly and invert it."""
    taps, lam, delta = 8, 0.98, 0.1
    x = np.random.default_rng(0).standard_normal(300)
    f = lib.RLS(taps, lam=lam, delta=delta, regularize=True)
    f.process(x, x)

    R = delta * np.eye(taps)
    for n in range(x.shape[0]):
        u = np.array([x[n - k] if n >= k else 0.0 for k in range(taps)])
        R = lam * R + np.outer(u, u)
        R[n % taps, n % taps] += (1 - lam) * delta * taps
    P = f._P if lib is reference else f.inverse_correlation
    np.testing.assert_allclose(P, np.linalg.inv(R), rtol=0, atol=1e-10 * np.max(np.abs(P)))


@pytest.mark.parametrize("make", [case_a, case_c, lambda s, n: case_d(s, n=n, a=0.9)],
                         ids=["white", "hum", "coloured"])
def test_cpp_matches_reference(make):
    sc = make(3, n=8000)
    f, r = (lib.RLS(L, delta=HUM_DELTA, regularize=True) for lib in (cpp, reference))
    e_cpp, _ = f.process(sc.d, sc.x)
    e_ref, _ = r.process(sc.d, sc.x)
    np.testing.assert_allclose(e_cpp, e_ref, rtol=0, atol=1e-9 * np.max(np.abs(sc.d)))


# ------------------------------------------------------------ wind-up prevented
@pytest.mark.parametrize("dtype, silence", [("float32", 120_000), ("float64", 800_000)])
def test_survives_long_silence(dtype, silence):
    """Longer than plain RLS survives (float32 overflows near 84,000 samples,
    float64 near 705,000). Afterwards the filter must still work."""
    f = cpp.RLS(L, regularize=True, dtype=dtype)
    sc = case_a(1)
    f.process(sc.d, sc.x)
    f.process(np.zeros(silence), np.zeros(silence))
    P = f.inverse_correlation.astype(np.float64)
    assert np.linalg.eigvalsh(P)[0] > 0                 # still positive definite
    assert np.linalg.eigvalsh(P)[-1] <= 1.5 / f.delta   # about its initial size 1/delta

    sc = case_a(2)
    _, y = f.process(sc.d, sc.x)
    assert to_db(np.mean((sc.v - y)[-1000:] ** 2)) <= -35.0     # case A criterion


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_long_hum_and_change(dtype):
    """Hum for 60,000 samples, then new amplitudes and phases in the primary.
    Both parts must reach the case C criterion."""
    n = 60_000
    a, b = case_c(0, n=2 * n), case_c(100, n=2 * n)
    v = np.concatenate([a.v[:n], b.v[n:]])
    f = cpp.RLS(L, delta=HUM_DELTA, regularize=True, dtype=dtype)
    _, y = f.process(v + a.m, a.x)
    y = y.astype(np.float64)
    assert hum_attenuation(v[n - 2000:n], y[n - 2000:n]) >= ATTENUATION_DB
    after = slice(n + 8000, n + 10_000)                 # 8,000 samples to re-adapt
    assert hum_attenuation(v[after], y[after]) >= ATTENUATION_DB


def test_plain_rls_fails_on_long_hum():
    """Documented failure, also in float64: ruined within 60,000 samples."""
    sc = case_c(0, n=60_000)
    _, y = cpp.RLS(L, delta=HUM_DELTA).process(sc.d, sc.x)
    assert hum_attenuation(sc.v[-2000:], y[-2000:]) < ATTENUATION_DB


# ----------------------------------------------------- no cost where not needed
@pytest.mark.parametrize("case", ["A", "D", "E"])
def test_ordinary_cases_are_unchanged(case):
    make = {"A": case_a, "D": lambda s: case_d(s, a=0.9), "E": case_e}[case]
    curves = []
    for reg in (False, True):
        factory = config.make_filters(lib=cpp)["RLS"]
        res = run_ensemble(make, lambda **kw: factory(regularize=reg, **kw), 20,
                           block=config.BLOCK)
        m = res.misalignment
        curves.append(m[m.shape[0] // 2:] if case == "E" else m)    # E: after the change
    plain, reg = curves
    assert abs(to_db(steady_state(reg)) - to_db(steady_state(plain))) <= STEADY_TOL_DB
    t_plain, t_reg = convergence_index(plain), convergence_index(reg)
    assert abs(t_reg - t_plain) <= CONVERGENCE_TOL * t_plain