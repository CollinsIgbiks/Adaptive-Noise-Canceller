"""Rooms and mixes, on a small synthetic copy of the dataset folders."""

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("pyroomacoustics")
sf = pytest.importorskip("soundfile")

from anc.cpp import NLMS                                              # noqa: E402
from anc.evaluation import mixes                                      # noqa: E402
from anc.evaluation.mixes import (NOISES, SOURCE_FS, WHITE, MixSpec, comparison_set,  # noqa: E402
                                  load_mix, tuning_set)
from anc.evaluation.rooms import DELAY_MARGIN, FS, ROOMS, room_responses    # noqa: E402

HALF = 15 * SOURCE_FS                  # fake noise recordings last 30 s


def db(power_ratio):
    return 10 * np.log10(power_ratio)


def power(a):
    return np.mean(a ** 2)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """Six speakers per sex with one short and one long clip each, four noises."""
    root = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    lines = [";ID |SEX| SUBSET |MINUTES| NAME", "9 | F | train-clean-100 | 1.0 | Not used"]
    for i in range(12):
        speaker = str(100 + i)
        lines.append(f"{speaker} | {'FM'[i % 2]} | dev-clean | 8.0 | Some | Name")
        folder = root / "LibriSpeech/dev-clean" / speaker / "1"
        folder.mkdir(parents=True)
        for k, seconds in enumerate((3, 11)):
            n = seconds * SOURCE_FS
            syllables = np.sin(2 * np.pi * 2 * np.arange(n) / SOURCE_FS) > 0
            sf.write(folder / f"{speaker}-1-{k:04d}.flac",
                     0.1 * rng.standard_normal(n) * syllables, SOURCE_FS)
    (root / "LibriSpeech/SPEAKERS.TXT").write_text("\n".join(lines), encoding="utf-8")
    for noise in NOISES:
        (root / "DEMAND" / noise).mkdir(parents=True)
        sf.write(root / "DEMAND" / noise / "ch01.wav",
                 0.1 * rng.standard_normal(2 * HALF), SOURCE_FS)
    return root


# ----------------------------------------------------------------------- rooms
@pytest.mark.parametrize("room", list(ROOMS))
def test_reverberation_time(room):
    assert room_responses(room).rt60 == pytest.approx(ROOMS[room], rel=0.25)


@pytest.mark.parametrize("room", list(ROOMS))
@pytest.mark.parametrize("ref_distance", [0.1, 1.0])
def test_noise_reaches_the_delayed_reference_first(room, ref_distance):
    """The filter must be causal: direct sound arrives DELAY_MARGIN samples later
    at the main microphone than in the delayed reference."""
    r = room_responses(room, ref_distance)

    def arrival(h):                    # the direct sound; later echoes can be stronger
        return np.argmax(np.abs(h) > 0.5 * np.max(np.abs(h)))

    lead = arrival(r.noise_main) - (arrival(r.noise_ref) + r.ref_delay)
    assert abs(lead - DELAY_MARGIN) <= 1


def test_simulator_filter_is_off_only_while_we_use_it():
    import pyroomacoustics as pra
    room_responses.cache_clear()
    pra.constants.set("rir_hpf_enable", True)
    h = room_responses("treated").noise_main
    assert not np.any(h[:60])          # that filter would spread sound to before its arrival
    assert pra.constants.get("rir_hpf_enable") is True


# ------------------------------------------------------------------------ sets
def test_sets_have_the_planned_size(data):
    tuning, comparison = tuning_set(data), comparison_set(data)
    assert len({s.name for s in tuning}) == len(tuning) == 24
    assert len({s.name for s in comparison}) == len(comparison) == 96
    assert {s.room for s in tuning} == {s.room for s in comparison} == set(ROOMS)
    # Even speaker numbers are women, odd ones men (see the fixture).
    assert sorted(int(sp) % 2 for sp in {s.speaker for s in comparison}) == [0, 0, 1, 1]
    assert sorted(int(sp) % 2 for sp in {s.speaker for s in tuning}) == [0, 1]


def test_sets_share_no_speaker_and_no_noise(data):
    tuning, comparison = tuning_set(data), comparison_set(data)
    assert not {s.speaker for s in tuning} & {s.speaker for s in comparison}
    clip = (mixes.LEAD_SECONDS + mixes.SECONDS) * SOURCE_FS
    assert all(0 <= s.noise_start <= HALF - clip for s in tuning)
    assert all(HALF <= s.noise_start <= 2 * HALF - clip for s in comparison)


def test_sets_are_reproducible(data):
    assert comparison_set(data) == comparison_set(data)
    spec = comparison_set(data)[0]
    np.testing.assert_array_equal(load_mix(spec, data).d, load_mix(spec, data).d)


# ----------------------------------------------------------------------- mixes
def test_every_mix_has_the_right_level(data):
    for spec in tuning_set(data):
        m = load_mix(spec, data)
        assert m.d.shape == m.x.shape == m.s.shape == m.v.shape == (10 * FS,)
        assert db(power(m.s) / power(m.v)) == pytest.approx(spec.snr_db, abs=1e-9)
        assert power(m.x) == pytest.approx(1.0)
        np.testing.assert_allclose(m.d, m.s + m.v, rtol=0, atol=1e-15)


def test_snr_changes_only_the_noise_level(data):
    spec = comparison_set(data)[0]
    a, b = (load_mix(replace(spec, snr_db=snr), data) for snr in (-5, 10))
    np.testing.assert_allclose(a.s, b.s)
    np.testing.assert_allclose(a.v, b.v * 10 ** (15 / 20))


def test_low_frequencies_are_removed(data):
    m = load_mix(comparison_set(data)[0], data)
    spectrum = np.abs(np.fft.rfft(m.v)) ** 2
    hz = np.fft.rfftfreq(m.v.shape[0], 1 / FS)
    below, above = spectrum[hz < 20].mean(), spectrum[(hz > 200) & (hz < 3000)].mean()
    assert db(below / above) < -30


def white_mix(data, **changes):
    return load_mix(replace(comparison_set(data)[0], noise=WHITE, noise_start=1, **changes), data)


def test_speech_leaks_more_into_a_distant_reference(data):
    """Without leakage the reference would be pure noise and, scaled to unit
    power, would not depend on the SNR. Measure how much it does."""
    def leakage(ref_distance):
        a, b = (white_mix(data, room="treated", ref_distance=ref_distance, snr_db=snr).x
                for snr in (-60, 10))
        return power(a - b)
    assert 0 < 10 * leakage(0.1) < leakage(1.0)


def test_noise_is_on_from_the_first_sample(data):
    m = white_mix(data)
    for a in (m.x, m.v):
        assert 0.3 < power(a[:200]) / power(a) < 3


def test_a_filter_can_cancel_the_noise(data):
    """End to end: with a causal, correctly delayed reference NLMS must work."""
    m = white_mix(data, room="treated", snr_db=0)
    _, y = NLMS(256, mu=0.02).process(m.d, m.x)
    half = m.v.shape[0] // 2
    assert db(power(m.v[half:]) / power((m.v - y)[half:])) >= 10


# ---------------------------------------------------------------------- errors
def test_missing_data_says_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        comparison_set(tmp_path)


def test_wrong_sample_rate_is_rejected(tmp_path):
    sf.write(tmp_path / "a.flac", np.zeros(20 * 8000), 8000)
    with pytest.raises(ValueError, match="16000 Hz"):
        load_mix(MixSpec("1", "a.flac", WHITE, 0, 0, "treated"), tmp_path)