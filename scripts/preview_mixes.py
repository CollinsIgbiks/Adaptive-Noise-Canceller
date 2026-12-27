"""Check the mixes on the real datasets and write a few of them as WAV files.

Usage (from the repo root, after scripts/download_data.py):

    python scripts/preview_mixes.py
    python scripts/preview_mixes.py --data-dir D:/anc-data

Loads all 120 mixes, prints the chosen speakers and writes one example per noise
to <data-dir>/preview/: the noisy recording, the reference and the clean speech.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

from anc.evaluation.mixes import comparison_set, load_mix, tuning_set
from anc.evaluation.rooms import FS, ROOMS, room_responses

ROOT = Path(__file__).resolve().parents[1]


def write(path: Path, signal: np.ndarray) -> None:
    peak = np.max(np.abs(signal))
    sf.write(path, signal * min(1.0, 0.9 / peak), FS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    data_dir = ap.parse_args().data_dir.resolve()
    out = data_dir / "preview"
    out.mkdir(exist_ok=True)

    for room in ROOMS:
        r = room_responses(room)
        print(f"room {room}: RT60 {r.rt60:.2f} s, reference delayed by {r.ref_delay} samples")

    for name, specs in (("tuning", tuning_set(data_dir)), ("comparison", comparison_set(data_dir))):
        error = 0.0
        for spec in specs:
            m = load_mix(spec, data_dir)
            assert all(np.all(np.isfinite(a)) for a in (m.d, m.x))
            snr = 10 * np.log10(np.mean(m.s ** 2) / np.mean(m.v ** 2))
            error = max(error, abs(snr - spec.snr_db))
        print(f"{name}: {len(specs)} mixes, largest SNR error {error:.1e} dB")
        for speaker, clip in sorted({(s.speaker, s.speech_file) for s in specs}):
            print(f"  speaker {speaker}: {clip}")

    first_speaker = comparison_set(data_dir)[0].speaker
    for spec in comparison_set(data_dir):
        if (spec.speaker, spec.snr_db, spec.room) == (first_speaker, 0, "treated"):
            m = load_mix(spec, data_dir)
            write(out / f"{spec.noise}_noisy.wav", m.d)
            write(out / f"{spec.noise}_reference.wav", 0.1 * m.x)
            write(out / f"{spec.noise}_clean.wav", m.s)
    print(f"wrote examples to {out}")


if __name__ == "__main__":
    main()