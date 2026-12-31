"""The comparison and its report. Tables are checked on made-up records whose
averages are known; the filters run only on short synthetic mixes."""

import re
from dataclasses import replace

import numpy as np
import pytest

for package in ("pesq", "pystoi", "pyroomacoustics", "soundfile"):
    pytest.importorskip(package)

from anc.evaluation import comparison, report                         # noqa: E402
from anc.evaluation.comparison import (BEST_FIXED, FILTERS, METHODS, UNPROCESSED,  # noqa: E402
                                       Job, Record, plan, run, same_mixes, select)
from anc.evaluation.metrics import Scores, best_fixed_filter, score   # noqa: E402
from anc.evaluation.mixes import NOISES, SNRS_DB, WHITE, Mix, MixSpec  # noqa: E402
from anc.evaluation.rooms import FS, ROOMS                            # noqa: E402
from anc.evaluation.tuning import CHOSEN                              # noqa: E402

SPECS = [MixSpec(speaker, f"{speaker}.flac", noise, 0, snr, room)
         for speaker in ("11", "12", "21", "22")
         for noise in NOISES for snr in SNRS_DB for room in ROOMS]


# ------------------------------------------------------------------------ plan
def test_plan():
    jobs = plan(SPECS)
    studies = {name: [j for j in jobs if j.study == name]
               for name in ("main", "length", "white", "distant")}
    assert {k: len(v) for k, v in studies.items()} == {
        "main": 96, "length": 16, "white": 4, "distant": 48}
    assert all(j.taps == (128, 512) and j.spec.snr_db == 0 for j in studies["length"])
    assert all(j.spec.noise == WHITE for j in studies["white"])
    assert {j.spec.ref_distance for j in studies["distant"]} == {1.0}
    # Every side study can be compared with the main study, mix by mix.
    names = {s.name for s in SPECS}
    for study in ("length", "distant"):
        assert {j.spec.name for j in studies[study]} <= names
        assert {j.spec.speaker for j in studies[study]} == {"11", "22"}


# ------------------------------------------------------------------------- run
def fake_mix(spec, data_dir=None):
    n = 6 * FS
    rng = np.random.default_rng(int(spec.speaker))
    s = rng.standard_normal(n) * (np.sin(2 * np.pi * 2 * np.arange(n) / FS) > 0)
    x = rng.standard_normal(n)
    v = np.convolve(x, [0.0, 0.8, -0.5, 0.3])[:n]
    return Mix(spec, s + v, x, s, v)


def test_run(monkeypatch, tmp_path):
    monkeypatch.setattr(comparison, "load_mix", fake_mix)
    seen = []
    jobs = [Job("main", SPECS[0], (8,)), Job("length", SPECS[-1], (4, 8))]
    records = run(jobs, tmp_path, workers=2, progress=lambda done, total: seen.append((done, total)))
    assert seen == [(1, 2), (2, 2)]
    assert [(r.study, r.taps, r.method) for r in records] == [
        (study, taps, m) for study, taps in (("main", 8), ("length", 4), ("length", 8))
        for m in METHODS]
    for r in records:
        mix = fake_mix(r.spec)
        if r.method in FILTERS:
            e, _ = CHOSEN[r.method].make(r.taps).process(mix.d, mix.x)
        else:
            e = mix.d if r.method == UNPROCESSED else best_fixed_filter(mix, r.taps)
        assert r.full == score(mix, e)
        assert r.settled == score(mix, e, settled=True)
        assert r.curve.shape == (24,)
        if r.method == UNPROCESSED:
            assert r.full.snr_gain == pytest.approx(0.0, abs=1e-9)
        else:
            assert r.settled.snr_gain > 3


# ---------------------------------------------------------------------- report
BASE = {UNPROCESSED: 0.0, "LMS": 4.0, "NLMS": 5.0, "RLS": 8.0, BEST_FIXED: 9.0}


def fake_gain(study, spec, method, taps):
    """Known everywhere: base + noise index + 1 in the treated room + taps effect;
    3 dB lower with the distant reference. NLMS fails on one mix."""
    if method == UNPROCESSED:
        return 0.0
    if study == "main" and method == "NLMS" and spec == SPECS[5]:
        return -2.0
    noise = 0 if spec.noise == WHITE else NOISES.index(spec.noise)
    return (BASE[method] + noise + (spec.room == "treated")
            + {128: -1, 256: 0, 512: 1}[taps] - 3 * (study == "distant"))


@pytest.fixture(scope="module")
def records():
    out = []
    for job in plan(SPECS):
        for taps in job.taps:
            for m in METHODS:
                g = fake_gain(job.study, job.spec, m, taps)
                curve = np.full(40, g)
                if m in FILTERS:
                    curve[:4] = g - 10                              # settles after 1 s
                out.append(Record(job.study, job.spec, m, taps, Scores(g, 2.0 + g / 10, 0.9),
                                  Scores(g + 0.5, 2.5, 0.95), curve))
    return out


def rows(lines):
    return [[c.strip() for c in line.strip("|").split("|")] for line in lines[2:]]


def test_main_table(records):
    t = {r[0]: r[1:] for r in rows(report.main_table(records, {"RLS": "82.2"}))}
    # Mean of the noise index is 1.5, of the room bonus 0.5.
    assert t["RLS"] == ["10.0", "10.5", "8.0", "0", "3.00", "0.900", "1.00", "82.2"]
    assert t["LMS"][:4] == ["6.0", "6.5", "4.0", "0"]
    assert t["NLMS"][2:4] == ["-2.0", "1"]                          # the failure is visible
    assert t[UNPROCESSED] == ["0.0", "0.5", "0.0", "-", "2.00", "0.900", "-", "-"]


def test_convergence_ignores_short_dips(records):
    r = select(records, "main", "RLS")[0]
    curve = np.full(40, 10.0)
    curve[:6] = 0.0                                                 # settles after 1.5 s
    curve[[20, 30, 31]] = 0.0                                       # loud words
    assert comparison.convergence([replace(r, curve=curve)]) == 1.5
    curve[20:24] = 0.0                                              # a real drop-out
    assert comparison.convergence([replace(r, curve=curve)]) == 6.0


def test_group_tables(records):
    by_noise = rows(report.group_table(records, "Noise", {k: {"noise": k} for k in NOISES}))
    assert [r[1] for r in by_noise] == ["4.5", "5.5", "6.5", "7.5"]  # LMS
    by_room = rows(report.group_table(records, "Room", {r: {"room": r} for r in ROOMS}, "white"))
    assert by_room == [["treated", "5.0", "6.0", "9.0", "10.0"],
                       ["furnished", "4.0", "5.0", "8.0", "9.0"]]


def test_length_table_uses_the_same_mixes(records):
    t = rows(report.length_table(records))
    assert [(r[0], r[1]) for r in t] == [(room, n) for room in ROOMS for n in ("128", "256", "512")]
    assert [r[4] for r in t] == ["10.0", "11.0", "12.0", "9.0", "10.0", "11.0"]    # RLS
    assert len(report._length(records, "RLS", 256, "treated")) == 8


def test_distance_table(records):
    t = rows(report.distance_table(records))
    assert [(r[0], r[1]) for r in t] == [(s, d) for s in ("-5 dB", "0 dB", "+10 dB")
                                         for d in ("0.1 m", "1 m")]
    assert [r[4] for r in t] == ["10.0", "7.0"] * 3


def test_pairs(records):
    assert report.pairs(records, "RLS", "LMS") == (
        "RLS beats LMS on 96 of 96 mixes, by 4.0 dB on average (+4.0 to +4.0).")
    text = "NLMS beats LMS on 95 of 96 mixes, by "
    assert report.pairs(records, "NLMS", "LMS").startswith(text)
    assert report.pairs(records, "LMS", "NLMS").startswith(text)     # winner first


def test_no_negative_zero():
    assert [report.one_decimal(v) for v in (-1e-15, -0.04, -0.06, 8.94)] == [
        "0.0", "0.0", "-0.1", "8.9"]


def test_same_mixes_ignores_only_the_distance(records):
    far = select(records, "distant", "RLS", snr_db=10)
    near = same_mixes(select(records, "main", "RLS"), far)
    assert [r.spec.name for r in near] == [r.spec.name for r in far]
    assert {r.spec.ref_distance for r in near} == {0.1}


def test_cpu_numbers_are_read_from_the_benchmark(tmp_path):
    path = tmp_path / "cpu.md"
    path.write_text("| Filter | Type | Taps | Time |\n|---|---|---|---|\n"
                    "| LMS | float32 | 256 | 0.238 | 0.19 % |\n"
                    "| LMS | float64 | 256 | 0.261 | 0.21 % |\n"
                    "| RLS | float64 | 256 | 70.926 | 56.74 % |\n"
                    "| RLS, regularized | float64 | 256 | 82.234 | 65.79 % |\n", encoding="utf-8")
    assert report.cpu_microseconds(path) == {"LMS": "0.261", "RLS": "82.234"}
    assert report.cpu_microseconds(tmp_path / "missing.md") == {}


def test_report_and_figures(records, tmp_path):
    pytest.importorskip("matplotlib")
    report.write_figures(records, tmp_path / "figures")
    report.write_report(records, tmp_path / "comparison.md", {})
    text = (tmp_path / "comparison.md").read_text(encoding="utf-8")
    linked = re.findall(r"\(figures/(.+?)\)", text)
    assert linked == list(report.FIGURES)
    for name in linked:
        assert (tmp_path / "figures" / name).stat().st_size > 10_000
    assert "96 mixes (4 speakers, 4 noises, 3 input SNRs, 2 rooms)" in text
    assert "nan" not in text