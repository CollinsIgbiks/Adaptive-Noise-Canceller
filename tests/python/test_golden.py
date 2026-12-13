"""The committed golden vectors must still match the reference filters.

If this fails, a change to the reference filters altered their output. Either
the change is a bug, or it is intended: then regenerate with
``python scripts/make_golden.py`` and explain why in the commit message,
because the C++ port is tested against these files.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from anc.reference import LMS, NLMS, RLS

GOLDEN = Path(__file__).resolve().parents[1] / "data" / "golden"
CLASSES = {"LMS": LMS, "NLMS": NLMS, "RLS": RLS}


def manifest():
    path = GOLDEN / "manifest.json"
    if not path.exists():
        pytest.fail("golden vectors missing: run python scripts/make_golden.py")
    return json.loads(path.read_text(encoding="utf-8"))


def load(name):
    a = np.load(GOLDEN / name, allow_pickle=False)
    assert a.dtype == np.dtype("<f8") and a.ndim == 1
    return a


def case_ids():
    path = GOLDEN / "manifest.json"
    if not path.exists():
        return ["missing"]
    return [f"{c['signal']}-{c['filter']}" for c in json.loads(path.read_text())["cases"]]


@pytest.mark.parametrize("case_id", case_ids())
def test_golden_matches_reference(case_id):
    m = manifest()
    case = next(c for c in m["cases"] if f"{c['signal']}-{c['filter']}" == case_id)
    sig = m["signals"][case["signal"]]
    params = dict(m["filters"][case["filter"]])
    f = CLASSES[params.pop("class")](**params)

    d, x = load(sig["d"]), load(sig["x"])
    assert d.shape == x.shape == (sig["n_samples"],)
    e, y = f.process(d, x)

    np.testing.assert_allclose(e, load(case["e"]), rtol=0, atol=1e-12)
    np.testing.assert_allclose(y, load(case["y"]), rtol=0, atol=1e-12)
    np.testing.assert_allclose(f.weights, load(case["w_final"]), rtol=0, atol=1e-12)