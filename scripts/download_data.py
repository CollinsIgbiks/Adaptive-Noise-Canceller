"""Download the evaluation datasets (about 0.8 GB) into data/, which git ignores.

Usage (from the repo root, with the package installed):

    python scripts/download_data.py
    python scripts/download_data.py --data-dir D:/anc-data    # another place

Datasets that are already installed are skipped, so it is safe to run again
after an interruption. Licenses and credits: docs/datasets.md.
"""

from __future__ import annotations

import argparse
import sys
import tarfile
import zipfile
from pathlib import Path

from anc.evaluation.datasets import DATASETS, DownloadError, install

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    data_dir = ap.parse_args().data_dir.resolve()

    failed = []
    for ds in DATASETS:
        try:
            install(ds, data_dir)
        except (DownloadError, OSError, tarfile.TarError, zipfile.BadZipFile) as err:
            print(f"ERROR: {err}", file=sys.stderr)
            failed.append(ds.name)
    if failed:
        print(f"\nNot installed: {', '.join(failed)}. Run the script again to retry.",
              file=sys.stderr)
        return 1

    speakers = [p for p in (data_dir / "LibriSpeech" / "dev-clean").iterdir() if p.is_dir()]
    clips = list((data_dir / "LibriSpeech" / "dev-clean").rglob("*.flac"))
    noises = sorted(p.parent.name for p in (data_dir / "DEMAND").glob("*/ch01.wav"))
    print(f"\nAll datasets are in {data_dir}")
    print(f"  speech: {len(clips)} clips from {len(speakers)} speakers")
    print(f"  noise:  {', '.join(noises)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())