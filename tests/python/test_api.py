"""API and convention tests for the reference filters (plan step 3)."""

import numpy as np
import pytest

from anc.reference import LMS, NLMS, RLS

L = 8
N = 600


def make_signals(seed=0, n=N):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    h = rng.standard_normal(L) * np.exp(-np.arange(L) / 3.0)
    d = np.convolve(x, h)[:n] + 0.01 * rng.standard_normal(n)
    return d, x


FACTORIES = {
    "LMS": lambda **kw: LMS(L, mu=0.02, **kw),
    "NLMS": lambda **kw: NLMS(L, mu=0.5, **kw),
    "RLS": lambda **kw: RLS(L, lam=0.99, delta=0.01, **kw),
}


@pytest.fixture(params=list(FACTORIES))
def make(request):
    return FACTORIES[request.param]


# ---------------------------------------------------------------- equivalence
def test_step_equals_process(make):
    d, x = make_signals()
    f1, f2 = make(), make()
    e1, y1 = f1.process(d, x)
    out = np.array([f2.step(dn, xn) for dn, xn in zip(d, x)])
    np.testing.assert_array_equal(e1, out[:, 0])
    np.testing.assert_array_equal(y1, out[:, 1])
    np.testing.assert_array_equal(f1.weights, f2.weights)


@pytest.mark.parametrize("block", [1, 7, 256])
def test_block_size_invariance(make, block):
    d, x = make_signals()
    whole = make(record_every=5)
    e_ref, y_ref = whole.process(d, x)

    f = make(record_every=5)
    parts = [f.process(d[i:i + block], x[i:i + block]) for i in range(0, N, block)]
    e = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])

    np.testing.assert_array_equal(e, e_ref)
    np.testing.assert_array_equal(y, y_ref)
    np.testing.assert_array_equal(f.weights, whole.weights)
    np.testing.assert_array_equal(f.weight_history, whole.weight_history)
    np.testing.assert_array_equal(f.history_index, whole.history_index)


def test_e_equals_d_minus_y(make):
    d, x = make_signals()
    e, y = make().process(d, x)
    np.testing.assert_array_equal(e, d - y)


# --------------------------------------------------------------------- state
def test_reset_restores_initial_state(make):
    d, x = make_signals()
    f = make(record_every=3)
    e1, y1 = f.process(d, x)
    f.reset()
    assert f.samples_processed == 0
    assert f.weight_history.shape == (0, L)
    np.testing.assert_array_equal(f.weights, np.zeros(L))
    e2, y2 = f.process(d, x)
    np.testing.assert_array_equal(e1, e2)
    np.testing.assert_array_equal(y1, y2)


def test_weights_returns_copy(make):
    d, x = make_signals()
    f = make()
    f.process(d, x)
    w = f.weights
    w[:] = 123.0
    assert not np.any(f.weights == 123.0)


def test_history_shape_and_index(make):
    d, x = make_signals()
    f = make(record_every=100)
    f.process(d[:250], x[:250])
    f.process(d[250:], x[250:])
    np.testing.assert_array_equal(f.history_index, np.arange(0, N, 100))
    assert f.weight_history.shape == (len(range(0, N, 100)), L)


def test_history_off_by_default(make):
    d, x = make_signals()
    f = make()
    f.process(d, x)
    assert f.weight_history.shape == (0, L)


def test_history_records_weights_after_update(make):
    d, x = make_signals()
    f, g = make(record_every=1), make()
    f.process(d[:50], x[:50])
    for n in range(50):
        g.step(d[n], x[n])
        np.testing.assert_array_equal(f.weight_history[n], g.weights)


# -------------------------------------------------- conventions (independent)
def _naive_lms_family(d, x, mu, normalized, eps=1e-8):
    """Independent implementation: builds u from x directly, zeros before start."""
    w = np.zeros(L)
    e = np.zeros(len(d))
    y = np.zeros(len(d))
    for n in range(len(d)):
        u = np.array([x[n - k] if n - k >= 0 else 0.0 for k in range(L)])  # newest first
        y[n] = w @ u                       # a-priori
        e[n] = d[n] - y[n]
        step = mu / (eps + u @ u) if normalized else mu
        w = w + step * e[n] * u
    return e, y, w


def test_lms_matches_independent_implementation():
    d, x = make_signals()
    e, y = LMS(L, mu=0.02).process(d, x)
    e_ref, y_ref, _ = _naive_lms_family(d, x, 0.02, normalized=False)
    np.testing.assert_allclose(e, e_ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(y, y_ref, rtol=0, atol=1e-12)


def test_nlms_matches_independent_implementation():
    d, x = make_signals()
    e, y = NLMS(L, mu=0.5).process(d, x)
    e_ref, y_ref, _ = _naive_lms_family(d, x, 0.5, normalized=True)
    np.testing.assert_allclose(e, e_ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(y, y_ref, rtol=0, atol=1e-12)


@pytest.mark.parametrize("lam", [1.0, 0.99])
def test_rls_matches_batch_weighted_least_squares(lam):
    """After samples 0..n, RLS weights equal the exact regularized LS solution:
    w = (lam^(n+1) delta I + sum lam^(n-i) u_i u_i')^-1 sum lam^(n-i) u_i d_i."""
    d, x = make_signals(n=200)
    delta = 0.01
    f = RLS(L, lam=lam, delta=delta)
    f.process(d, x)

    n = len(d) - 1
    U = np.array([[x[i - k] if i - k >= 0 else 0.0 for k in range(L)] for i in range(n + 1)])
    wts = lam ** (n - np.arange(n + 1))
    R = lam ** (n + 1) * delta * np.eye(L) + (U * wts[:, None]).T @ U
    z = (U * wts[:, None]).T @ d
    w_exact = np.linalg.solve(R, z)
    np.testing.assert_allclose(f.weights, w_exact, rtol=1e-8, atol=1e-10)


def test_first_output_is_zero(make):
    """Zero initial weights: y[0] = 0 and e[0] = d[0]."""
    d, x = make_signals()
    e, y = make().process(d, x)
    assert y[0] == 0.0 and e[0] == d[0]


# ---------------------------------------------------------------- validation
def test_rejects_mismatched_lengths(make):
    with pytest.raises(ValueError):
        make().process(np.zeros(10), np.zeros(11))


def test_rejects_2d_input(make):
    with pytest.raises(ValueError):
        make().process(np.zeros((2, 5)), np.zeros((2, 5)))


@pytest.mark.parametrize("bad", [
    lambda: LMS(0, mu=0.1),
    lambda: LMS(4, mu=0.0),
    lambda: NLMS(4, mu=0.5, eps=0.0),
    lambda: RLS(4, lam=0.0),
    lambda: RLS(4, lam=1.01),
    lambda: RLS(4, delta=0.0),
    lambda: LMS(4, mu=0.1, record_every=0),
])
def test_rejects_bad_parameters(bad):
    with pytest.raises(ValueError):
        bad()