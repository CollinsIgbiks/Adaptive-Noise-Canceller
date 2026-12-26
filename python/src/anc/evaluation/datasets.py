"""Download the evaluation datasets, check them and unpack what we need.

Checksums are the MD5 sums published by the dataset hosts. A dataset counts as
installed only when its marker file exists. The marker is written last, so an
interrupted run is simply repeated. Licenses and credits: docs/datasets.md.
"""

from __future__ import annotations

import hashlib
import http.client
import shutil
import tarfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

CHUNK = 1 << 20             # 1 MiB
TIMEOUT = 60                # seconds without any data
USER_AGENT = "adaptive-noise-canceller (dataset download script)"


@dataclass(frozen=True)
class Dataset:
    name: str               # shown to the user
    folder: str             # installed here, relative to the data folder
    archive: str            # file name of the download
    md5: str
    urls: Tuple[str, ...]   # tried in this order


def _demand(code: str, md5: str) -> Dataset:
    archive = f"{code}_16k.zip"
    return Dataset(f"DEMAND {code}", f"DEMAND/{code}", archive, md5,
                   (f"https://zenodo.org/records/1227121/files/{archive}?download=1",))


DATASETS = (
    Dataset("LibriSpeech dev-clean", "LibriSpeech", "dev-clean.tar.gz",
            "42e2234ba48799c1f50f24a7926300a1",
            ("https://www.openslr.org/resources/12/dev-clean.tar.gz",
             "https://openslr.trmal.net/resources/12/dev-clean.tar.gz",
             "https://openslr.elda.org/resources/12/dev-clean.tar.gz")),
    _demand("TCAR", "4d930012796bd298932245a26189f973"),         # inside a car
    _demand("DWASHING", "7e5ee9437ce9409c5f9a779b6212a240"),     # washing room
    _demand("PCAFETER", "99927d148128254141a9417d051510bb"),     # cafeteria
    _demand("STRAFFIC", "2efa87262f272bbf9ba578088e81939c"),     # street traffic
)


class DownloadError(RuntimeError):
    pass


def _marker(ds: Dataset, data_dir: Path) -> Path:
    return data_dir / ds.folder / ".complete"


def is_installed(ds: Dataset, data_dir: Path) -> bool:
    marker = _marker(ds, data_dir)
    return marker.is_file() and marker.read_text(encoding="utf-8").strip() == ds.md5


def _fetch(url: str, dest: Path) -> str:
    """Download ``url`` to ``dest`` and return the MD5 of the received bytes."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    md5 = hashlib.md5(usedforsecurity=False)
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response, open(dest, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while chunk := response.read(CHUNK):
            out.write(chunk)
            md5.update(chunk)
            done += len(chunk)
            percent = f" ({100 * done // total}%)" if total else ""
            print(f"\r  {done / 1e6:.0f} MB{percent}   ", end="", flush=True)
    print()
    return md5.hexdigest()


def _download(ds: Dataset, dest: Path) -> None:
    """Try every address until one delivers the file with the right checksum."""
    problems = []
    for url in ds.urls:
        print(f"  from {url}")
        try:
            received = _fetch(url, dest)
        except (OSError, http.client.HTTPException) as err:    # network errors, timeouts
            problems.append(f"{url}: {err}")
        else:
            if received == ds.md5:
                return
            problems.append(f"{url}: wrong checksum {received}, expected {ds.md5}")
        print(f"  failed: {problems[-1]}")
        dest.unlink(missing_ok=True)
    raise DownloadError(f"could not download {ds.name}:\n  " + "\n  ".join(problems))


def _unpack(ds: Dataset, archive: Path, data_dir: Path) -> None:
    if ds.archive.endswith(".tar.gz"):
        # The archive contains the top folder LibriSpeech/. The "data" filter
        # refuses paths outside the target folder.
        with tarfile.open(archive) as tar:
            tar.extractall(data_dir, filter="data")
        return
    # DEMAND: 16 microphones of one array. We need a single channel.
    with zipfile.ZipFile(archive) as z:
        members = [m for m in z.namelist() if m.rsplit("/", 1)[-1] == "ch01.wav"]
        if len(members) != 1:
            raise DownloadError(f"{ds.name}: expected one ch01.wav, found {len(members)}")
        target = data_dir / ds.folder / "ch01.wav"
        target.parent.mkdir(parents=True, exist_ok=True)
        with z.open(members[0]) as src, open(target, "wb") as out:
            shutil.copyfileobj(src, out)


def install(ds: Dataset, data_dir: Path) -> bool:
    """Install one dataset. Returns False if it was there already."""
    if is_installed(ds, data_dir):
        print(f"{ds.name}: already installed")
        return False
    print(f"{ds.name}: downloading")
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / ds.archive
    try:
        _download(ds, archive)
        print("  checksum correct, unpacking")
        _unpack(ds, archive, data_dir)
        marker = _marker(ds, data_dir)
        marker.write_text(ds.md5 + "\n", encoding="utf-8")
    finally:
        archive.unlink(missing_ok=True)    # not needed any more: saves disk space
    return True