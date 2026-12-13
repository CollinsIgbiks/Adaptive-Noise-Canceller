"""Write golden input/output vectors for the Milestone 2 C++ tests.

Usage (from the repo root):

    python scripts/make_golden.py

Writes small .npy files and a manifest.json to tests/data/golden/. The C++
port must reproduce every output file from the matching inputs and parameters
(float64: max |e_cpp - e_np| <= 1e-9 * max|d|; decision log, question 4).

File format: NumPy .npy version 1.0, little-endian float64 ('<f8'), 1-D,
C order. Only regenerate these files if the reference filters change on
purpose, and say why in the commit message.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from anc.bench import case_a, case_d, config
from anc.reference import LMS, NLMS, RLS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "data" / "golden"

N = 2000                 # samples per signal
SEED = 2026
N_TAPS = 32

SIGNALS = {
    # name: (generator, description)
    "white": (lambda: case_a(SEED, n=N), "case A: white reference, plant h, noise at -40 dB"),
    "coloured": (lambda: case_d(SEED, n=N, a=0.9), "case D: AR(1) reference a = 0.9, plant h"),
}

FILTERS = {
    "lms": (LMS, {"n_taps": N_TAPS, "mu": config.LMS_MU}),
    "nlms": (NLMS, {"n_taps": N_TAPS, "mu": config.NLMS_MU, "eps": config.NLMS_EPS}),
    "rls": (RLS, {"n_taps": N_TAPS, "lam": config.RLS_LAM,
                  "delta": config.RLS_DELTA_FACTOR * 1.0}),   # unit-power reference
}


def save(name: str, a: np.ndarray) -> str:
    a = np.ascontiguousarray(a, dtype="<f8")
    np.save(OUT / f"{name}.npy", a, allow_pickle=False)
    return f"{name}.npy"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": "npy v1.0, little-endian float64, 1-D, C order",
        "generated_by": "scripts/make_golden.py",
        "numpy_version": np.__version__,
        "conventions": {
            "arguments": "process(d, x): primary d first, reference x second",
            "regressor": "newest first: u = [x[n], x[n-1], ..., x[n-L+1]], zeros before the start",
            "error": "a-priori: y = w.u with weights before the update, e = d - y, then update",
            "initial_state": "zero weights; RLS P(0) = I / delta",
            "rls_update": "k = P u / (lam + u'P u); w += k e; P = (P - k (P u)') / lam; P = (P + P') / 2",
            "nlms_update": "w += mu * e / (eps + u.u) * u",
            "lms_update": "w += mu * e * u",
        },
        "tolerance": {
            "float64": "max |out_cpp - out_np| <= 1e-9 * max|d|, every sample",
            "float32": "metrics only (steady-state misalignment within 0.5 dB, convergence time within 10%)",
        },
        "signals": {},
        "filters": {k: {"class": cls.__name__, **params} for k, (cls, params) in FILTERS.items()},
        "cases": [],
    }

    for sig, (make, desc) in SIGNALS.items():
        sc = make()
        manifest["signals"][sig] = {
            "description": desc, "seed": SEED, "n_samples": N,
            "d": save(f"{sig}_d", sc.d), "x": save(f"{sig}_x", sc.x),
        }
        for flt, (cls, params) in FILTERS.items():
            f = cls(**params)
            e, y = f.process(sc.d, sc.x)
            tag = f"{sig}_{flt}"
            manifest["cases"].append({
                "signal": sig, "filter": flt,
                "e": save(f"{tag}_e", e), "y": save(f"{tag}_y", y),
                "w_final": save(f"{tag}_w", f.weights),
            })
            print(f"{tag:14s} e[-1] = {e[-1]:+.6e}   |w| = {np.linalg.norm(f.weights):.6f}")

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    files = sorted(OUT.glob("*"))
    size_kb = sum(p.stat().st_size for p in files) / 1024
    print(f"\nwrote {len(files)} files ({size_kb:.0f} KB) to {OUT}")


if __name__ == "__main__":
    main()