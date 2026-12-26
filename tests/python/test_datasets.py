"""Dataset installer, tested on small local archives. Nothing is downloaded."""

import hashlib
import http.client
import io
import re
import tarfile
import zipfile

import pytest

from anc.evaluation import datasets
from anc.evaluation.datasets import DATASETS, Dataset, DownloadError, install, is_installed

CLIP = "LibriSpeech/dev-clean/84/121123/84-121123-0000.flac"


def make_tar(path, files):
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def make_zip(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)


def dataset(source, folder, urls=None, md5=None):
    md5 = md5 or hashlib.md5(source.read_bytes()).hexdigest()
    return Dataset(source.name, folder, source.name, md5, tuple(urls or [source.as_uri()]))


@pytest.fixture
def data(tmp_path):
    return tmp_path / "data"


@pytest.fixture
def speech(tmp_path):
    src = tmp_path / "dev-clean.tar.gz"
    make_tar(src, {CLIP: b"clip", "LibriSpeech/SPEAKERS.TXT": b"speakers"})
    return src


def test_installs_speech_and_removes_the_archive(speech, data):
    ds = dataset(speech, "LibriSpeech")
    assert install(ds, data) is True
    assert is_installed(ds, data)
    assert (data / CLIP).read_bytes() == b"clip"
    assert not (data / speech.name).exists()


def test_installs_only_channel_one_of_demand(tmp_path, data):
    src = tmp_path / "TCAR_16k.zip"
    make_zip(src, {f"TCAR/ch{i:02d}.wav": bytes([i]) for i in range(1, 17)})
    install(dataset(src, "DEMAND/TCAR"), data)
    assert [p.name for p in (data / "DEMAND/TCAR").glob("*.wav")] == ["ch01.wav"]
    assert (data / "DEMAND/TCAR/ch01.wav").read_bytes() == b"\x01"


def test_second_run_downloads_nothing(speech, data, monkeypatch):
    ds = dataset(speech, "LibriSpeech")
    install(ds, data)
    monkeypatch.setattr(datasets, "_fetch", lambda *a: pytest.fail("downloaded again"))
    assert install(ds, data) is False


def test_corrupted_file_is_rejected(speech, data):
    ds = dataset(speech, "LibriSpeech")
    raw = bytearray(speech.read_bytes())
    raw[len(raw) // 2] ^= 1                          # flip one bit
    speech.write_bytes(raw)
    with pytest.raises(DownloadError, match="wrong checksum"):
        install(ds, data)
    assert not is_installed(ds, data)
    assert list(data.iterdir()) == []                # nothing unpacked, nothing left


def test_uses_the_next_address_if_one_fails(tmp_path, speech, data):
    bad = tmp_path / "bad.tar.gz"
    bad.write_bytes(b"not the right file")
    missing = tmp_path / "missing.tar.gz"
    ds = dataset(speech, "LibriSpeech", [missing.as_uri(), bad.as_uri(), speech.as_uri()])
    assert install(ds, data) is True
    assert (data / CLIP).read_bytes() == b"clip"


def test_dropped_connection_is_a_download_error(speech, data, monkeypatch):
    def drop(url, dest):
        dest.write_bytes(b"half")
        raise http.client.IncompleteRead(b"half")
    monkeypatch.setattr(datasets, "_fetch", drop)
    with pytest.raises(DownloadError):
        install(dataset(speech, "LibriSpeech"), data)
    assert list(data.iterdir()) == []


def test_interrupted_unpacking_is_repeated(speech, data, monkeypatch):
    ds = dataset(speech, "LibriSpeech")
    with monkeypatch.context() as m:
        def crash(ds, archive, data_dir):
            (data_dir / CLIP).parent.mkdir(parents=True)
            (data_dir / CLIP).write_bytes(b"cl")     # half a file
            raise OSError("disk full")
        m.setattr(datasets, "_unpack", crash)
        with pytest.raises(OSError):
            install(ds, data)
    assert not is_installed(ds, data)
    install(ds, data)
    assert (data / CLIP).read_bytes() == b"clip"


def test_new_version_is_installed_again(speech, data):
    install(dataset(speech, "LibriSpeech"), data)
    make_tar(speech, {CLIP: b"new clip"})
    assert install(dataset(speech, "LibriSpeech"), data) is True
    assert (data / CLIP).read_bytes() == b"new clip"


def test_archive_cannot_write_outside_the_data_folder(tmp_path, data):
    src = tmp_path / "dev-clean.tar.gz"
    make_tar(src, {"../evil.txt": b"evil"})
    with pytest.raises(tarfile.TarError):
        install(dataset(src, "LibriSpeech"), data)
    assert not (tmp_path / "evil.txt").exists()


def test_dataset_list_is_well_formed():
    assert len({ds.folder for ds in DATASETS}) == len(DATASETS) == 5
    for ds in DATASETS:
        assert re.fullmatch(r"[0-9a-f]{32}", ds.md5)
        assert ds.urls and all(u.startswith("https://") for u in ds.urls)