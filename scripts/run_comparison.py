"""Compare LMS, NLMS and RLS on real speech and noise and write the report.

Usage (from the repo root, after scripts/download_data.py):

    python scripts/run_comparison.py
    python scripts/run_comparison.py --data-dir D:/anc-data

Writes docs/comparison.md, four figures in docs/figures/ and, to listen to,
cleaned examples in <data-dir>/preview/. Uses all CPU cores; about 10 minutes
on a laptop.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from anc.evaluation.comparison import FILTERS, UNPROCESSED, clean, plan, run
from anc.evaluation.mixes import comparison_set, load_mix
from anc.evaluation.report import cpu_microseconds, write_figures, write_report
from anc.evaluation.rooms import FS
from anc.evaluation.tuning import BASE_TAPS

ROOT = Path(__file__).resolve().parents[1]


def write_examples(specs, data_dir: Path) -> Path:
    """Before and after, for the first speaker at 0 dB in the treated room."""
    folder = data_dir / "preview"
    folder.mkdir(exist_ok=True)
    for spec in specs:
        if (spec.speaker, spec.snr_db, spec.room) != (specs[0].speaker, 0, "treated"):
            continue
        mix = load_mix(spec, data_dir)
        for method in (UNPROCESSED, *FILTERS):
            e = clean(method, mix, BASE_TAPS)
            sf.write(folder / f"{spec.noise}_{method}.wav", np.clip(3 * e, -1, 1), FS)
    return folder


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--docs", type=Path, default=ROOT / "docs")
    args = ap.parse_args()
    data_dir, docs = args.data_dir.resolve(), args.docs.resolve()

    start = time.perf_counter()
    specs = comparison_set(data_dir)

    def progress(done, total):
        print(f"\r{done}/{total} mixes, {time.perf_counter() - start:.0f} s", end="", flush=True)

    records = run(plan(specs), data_dir, progress=progress)
    print()
    write_figures(records, docs / "figures")
    write_report(records, docs / "comparison.md", cpu_microseconds(ROOT / "docs" / "cpu_benchmark.md"))
    print(f"wrote {docs / 'comparison.md'}")
    print(f"wrote examples to {write_examples(specs, data_dir)}")


if __name__ == "__main__":
    main()