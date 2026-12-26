"""float32 vs float64 on the Milestone 1 bench (decision log criteria).

LMS and NLMS must have the same steady state (0.5 dB) and convergence time
(10%) in both precisions. RLS in float32 is experimental: its numbers are in
docs/float32_check.md, and only its known failure is tested here.
"""

import pytest

from anc.bench.float32 import CASES, Comparison, compare

R_VALUES = [20, pytest.param(100, marks=pytest.mark.slow)]


@pytest.mark.parametrize("runs", R_VALUES)
@pytest.mark.parametrize("alg", ["LMS", "NLMS"])
@pytest.mark.parametrize("case", list(CASES))
def test_float32_performs_like_float64(case, alg, runs):
    for r in compare(case, alg, runs):
        assert r.passed, r
        assert r.steady_diff_db != 0.0, "identical curves: was float32 really used?"


def test_rls_float32_fails_on_pure_tones():
    """Documented failure: hum excites only 6 of 32 directions, so P winds up
    in the others and single precision breaks down within 8,000 samples."""
    (r,) = compare("C", "RLS", 20)
    assert r.steady_diff_db > 3.0, r


@pytest.mark.parametrize("steady_32, conv_32, expected", [
    (-50.0, 1000, True),
    (-49.6, 1090, True),
    (-49.4, 1000, False),     # steady state 0.6 dB worse
    (-50.6, 1000, False),     # or 0.6 dB better: still a difference
    (-50.0, 1110, False),     # 11% slower
    (-50.0, None, False),     # never settles
    (float("nan"), 1000, False),
])
def test_criteria(steady_32, conv_32, expected):
    assert Comparison("A", "LMS", -50.0, steady_32, 1000, conv_32).passed is expected