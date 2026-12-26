"""The C++ filters (anc.cpp) behave exactly like the NumPy reference.

Golden vectors use the tolerance of the C++ test suite (1e-9, relative). The
rest checks what the bindings add: dtypes, copies, weight history, errors and
the released GIL.
"""

import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from anc import _core, cpp, reference
from anc.bench import case_a, run_ensemble

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "golden"
MANIFEST = json.loads((GOLDEN / "manifest.json").read_text(encoding="utf-8"))
REL_TOL = 1e-9

L = 8
N = 600
PARAMS = {
    "LMS": dict(mu=0.02),
    "NLMS": dict(mu=0.5),
    "RLS": dict(lam=0.99, delta=0.01),
}


def make_signals(n=N, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    h = rng.standard_normal(L) * np.exp(-np.arange(L) / 3.0)
    d = np.convolve(x, h)[:n] + 0.01 * rng.standard_normal(n)
    return d, x


@pytest.fixture(params=list(PARAMS))
def name(request):
    return request.param


@pytest.fixture(params=["float32", "float64"])
def dtype(request):
    return request.param


def make(name, dtype="float64", module=cpp, **kw):
    if module is cpp:
        kw["dtype"] = dtype
    return getattr(module, name)(L, **PARAMS[name], **kw)


# ------------------------------------------------------- matches the reference
@pytest.mark.parametrize("case", MANIFEST["cases"],
                         ids=lambda c: f"{c['signal']}-{c['filter']}")
def test_matches_golden(case):
    sig = MANIFEST["signals"][case["signal"]]
    params = dict(MANIFEST["filters"][case["filter"]])
    f = getattr(cpp, params.pop("class"))(**params)
    d, x = np.load(GOLDEN / sig["d"]), np.load(GOLDEN / sig["x"])
    e, y = f.process(d, x)

    tol = REL_TOL * np.max(np.abs(d))
    np.testing.assert_allclose(e, np.load(GOLDEN / case["e"]), rtol=0, atol=tol)
    np.testing.assert_allclose(y, np.load(GOLDEN / case["y"]), rtol=0, atol=tol)
    w = np.load(GOLDEN / case["w_final"])
    np.testing.assert_allclose(f.weights, w, rtol=0, atol=REL_TOL * np.max(np.abs(w)))


@pytest.mark.parametrize("record_every", [1, 7, 100, N + 1])
def test_history_matches_reference(name, record_every):
    d, x = make_signals()
    f = make(name, record_every=record_every)
    r = make(name, module=reference, record_every=record_every)
    for a, b in [(0, 1), (1, 250), (250, 250), (250, N)]:   # uneven blocks, one empty
        f.process(d[a:b], x[a:b])
        r.process(d[a:b], x[a:b])
    np.testing.assert_array_equal(f.history_index, r.history_index)
    assert f.weight_history.shape == r.weight_history.shape
    np.testing.assert_allclose(f.weight_history, r.weight_history, rtol=0, atol=1e-9)


def test_inverse_correlation_matches_reference():
    d, x = make_signals()
    f, r = make("RLS"), make("RLS", module=reference)
    f.process(d, x)
    r.process(d, x)
    assert f.inverse_correlation.shape == (L, L)
    np.testing.assert_allclose(f.inverse_correlation, r._P, rtol=0,
                               atol=1e-9 * np.max(np.abs(r._P)))


def test_works_in_the_bench_runner(name):
    """anc.cpp filters are drop-in replacements in the Milestone 1 bench."""
    def run(module):
        cls = getattr(module, name)
        return run_ensemble(lambda seed: case_a(seed, n=N),
                            lambda **kw: cls(32, **PARAMS[name], **kw), runs=2)

    a, b = run(cpp), run(reference)
    np.testing.assert_allclose(a.excess_mse, b.excess_mse, rtol=1e-6)
    np.testing.assert_allclose(a.misalignment, b.misalignment, rtol=1e-6)


# ------------------------------------------------------------------- streaming
@pytest.mark.parametrize("block", [1, 7, 256])
def test_block_size_and_history_do_not_change_output(name, dtype, block):
    d, x = make_signals()
    whole = make(name, dtype)
    e_ref, y_ref = whole.process(d, x)
    f = make(name, dtype, record_every=5)
    parts = [f.process(d[i:i + block], x[i:i + block]) for i in range(0, N, block)]
    np.testing.assert_array_equal(np.concatenate([p[0] for p in parts]), e_ref)
    np.testing.assert_array_equal(np.concatenate([p[1] for p in parts]), y_ref)
    np.testing.assert_array_equal(f.weights, whole.weights)
    assert f.samples_processed == N


def test_step_equals_process(name, dtype):
    d, x = make_signals()
    f, g = make(name, dtype, record_every=3), make(name, dtype, record_every=3)
    e, y = f.process(d, x)
    out = np.array([g.step(dn, xn) for dn, xn in zip(d, x)])
    np.testing.assert_array_equal(e, out[:, 0])
    np.testing.assert_array_equal(y, out[:, 1])
    np.testing.assert_array_equal(f.weight_history, g.weight_history)
    np.testing.assert_array_equal(f.history_index, g.history_index)


def test_reset(name, dtype):
    d, x = make_signals()
    f = make(name, dtype, record_every=3)
    e1, _ = f.process(d, x)
    f.reset()
    assert f.samples_processed == 0
    assert f.weight_history.shape == (0, L)
    assert not np.any(f.weights)
    e2, _ = f.process(d, x)
    np.testing.assert_array_equal(e1, e2)


# -------------------------------------------------------------- dtypes, copies
def test_outputs_have_filter_dtype(name, dtype):
    d, x = make_signals()
    f = make(name, dtype, record_every=100)
    e, y = f.process(d, x)                    # float64 input in both cases
    for a in (e, y, f.weights, f.weight_history):
        assert a.dtype == np.dtype(dtype)


def test_float32_is_really_single_precision(name):
    d, x = make_signals()
    e32, _ = make(name, "float32").process(d, x)
    e64, _ = make(name, "float64").process(d, x)
    err = np.max(np.abs(e32 - e64))
    assert 0 < err < 1e-3


def test_converts_other_inputs(name, dtype):
    """Lists, strided views and other byte orders give the same result."""
    d, x = make_signals()
    ref = make(name, dtype).process(d, x)[0]
    stacked = np.stack([d, x], axis=1)        # columns are not contiguous
    for a, b in [(d.tolist(), x.tolist()), (stacked[:, 0], stacked[:, 1]),
                 (d.astype(">f8"), x.astype(">f8"))]:
        np.testing.assert_array_equal(make(name, dtype).process(a, b)[0], ref)


def test_inputs_are_not_modified(name, dtype):
    d, x = (a.astype(dtype) for a in make_signals())
    d0, x0 = d.copy(), x.copy()
    d.flags.writeable = x.flags.writeable = False     # read-only input is fine
    make(name, dtype).process(d, x)
    np.testing.assert_array_equal(d, d0)
    np.testing.assert_array_equal(x, x0)


def test_weights_is_a_copy(name):
    d, x = make_signals()
    f = make(name)
    f.process(d, x)
    f.weights[:] = 123.0
    assert not np.any(f.weights == 123.0)


def test_core_never_converts_silently():
    """The compiled layer refuses wrong dtypes, strides and read-only outputs,
    so a hidden copy cannot swallow the output."""
    f = _core.LMS_float32(L, 0.1)
    good = [np.zeros(10, np.float32) for _ in range(4)]
    f.process_into(*good)
    for i in range(4):
        for bad in (np.zeros(10), np.zeros(20, np.float32)[::2]):
            args = list(good)
            args[i] = bad
            with pytest.raises(TypeError):
                f.process_into(*args)
        args = list(good)
        args[i] = np.zeros(11, np.float32)
        with pytest.raises(ValueError):
            f.process_into(*args)
    read_only = np.zeros(10, np.float32)
    read_only.flags.writeable = False
    with pytest.raises(ValueError):
        f.process_into(good[0], good[1], read_only, good[3])


# ------------------------------------------------------------------------- GIL
def test_process_releases_the_gil():
    """The main thread keeps running while a worker is inside process()."""
    f = cpp.RLS(256)
    x = np.random.default_rng(0).standard_normal(2000)    # well over 100 ms of work
    done = []
    worker = threading.Thread(target=lambda: (f.process(x, x), done.append(time.perf_counter())))
    worker.start()
    ticks = 0
    while worker.is_alive():
        time.sleep(0.001)
        ticks += 1
    worker.join()
    assert done
    assert ticks >= 10


# ------------------------------------------------------------------ validation
@pytest.mark.parametrize("bad", [
    lambda: cpp.LMS(0, mu=0.1),
    lambda: cpp.LMS(-1, mu=0.1),
    lambda: cpp.LMS(4.5, mu=0.1),
    lambda: cpp.LMS(4, mu=0.0),
    lambda: cpp.LMS(4, mu=float("nan")),
    lambda: cpp.NLMS(4, mu=0.5, eps=0.0),
    lambda: cpp.RLS(4, lam=0.0),
    lambda: cpp.RLS(4, lam=1.01),
    lambda: cpp.RLS(4, delta=0.0),
    lambda: cpp.LMS(4, mu=0.1, record_every=0),
    lambda: cpp.LMS(4, mu=0.1, dtype="float16"),
    lambda: cpp.LMS(4, mu=0.1, dtype="int32"),
])
def test_rejects_bad_parameters(bad):
    with pytest.raises(ValueError):
        bad()


def test_rejects_bad_shapes(name):
    with pytest.raises(ValueError):
        make(name).process(np.zeros(10), np.zeros(11))
    with pytest.raises(ValueError):
        make(name).process(np.zeros((2, 5)), np.zeros((2, 5)))


def test_core_version():
    assert cpp.core_version() == "0.2.0"