"""Speech in real noise, as two microphones in a simulated room would record it.

    d = s + v     main microphone: speech s and noise v, both with room echo
    x             reference microphone: noise plus some leaked speech, delayed
                  (see rooms.py) and scaled to unit power

``s`` and ``v`` are kept separately, so the metrics know the true answer.

Two fixed sets, both reproducible: ``tuning_set`` (24 mixes) to choose the
filter settings and ``comparison_set`` (96 mixes) to compare the filters. They
share no speaker and use different halves of every noise recording.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

from .rooms import FS, REF_DISTANCE, ROOMS, room_responses

SECONDS = 10
LEAD_SECONDS = 1                       # the noise is already on when a recording starts
SOURCE_FS = 16000                      # sample rate of both datasets [Hz]
HIGH_PASS_HZ = 80.0
SPEECH_RMS = 0.05                      # speech level at the main microphone (-26 dBFS)

NOISES = ("TCAR", "DWASHING", "PCAFETER", "STRAFFIC")
WHITE = "WHITE"                        # synthetic control noise
SNRS_DB = (-5, 0, 10)
SPEAKERS_PER_SEX = {"tuning": 1, "comparison": 2}
SEED = 2026


@dataclass(frozen=True)
class MixSpec:
    """Everything that defines one mix. Vary one with ``dataclasses.replace``."""

    speaker: str
    speech_file: str                   # relative to the data folder
    noise: str
    noise_start: int                   # first sample in the 16 kHz recording (WHITE: seed)
    snr_db: float
    room: str
    ref_distance: float = REF_DISTANCE

    @property
    def name(self) -> str:
        return f"{self.speaker}_{self.noise}_{self.snr_db:+g}dB_{self.room}"


@dataclass(frozen=True)
class Mix:
    spec: MixSpec
    d: np.ndarray                      # main microphone
    x: np.ndarray                      # reference microphone
    s: np.ndarray                      # speech part of d
    v: np.ndarray                      # noise part of d


# --------------------------------------------------------------------- signals
def _prepare(signal: np.ndarray) -> np.ndarray:
    """16 kHz recording -> 8 kHz without the rumble below 80 Hz."""
    sos = butter(4, HIGH_PASS_HZ, "highpass", fs=FS, output="sos")
    return sosfilt(sos, resample_poly(signal, 1, SOURCE_FS // FS))


def _read(path: Path, seconds: int, start: int = 0) -> np.ndarray:
    frames = seconds * SOURCE_FS
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run python scripts/download_data.py")
    signal, fs = sf.read(path, frames=frames, start=start, dtype="float64")
    if fs != SOURCE_FS or signal.shape != (frames,):
        raise ValueError(f"{path}: expected {seconds} s of mono audio at {SOURCE_FS} Hz")
    return signal


def mix_signals(speech: np.ndarray, noise: np.ndarray, spec: MixSpec) -> Mix:
    """Place dry speech and noise (at ``FS``) in the room of ``spec``.

    The noise is ``LEAD_SECONDS`` longer than the speech and starts earlier. If
    it started with the recording, the reference would rise from zero, and the
    first NLMS updates would divide by almost nothing and ruin the weights."""
    room = room_responses(spec.room, spec.ref_distance)
    lead = LEAD_SECONDS * FS
    speech = np.concatenate([np.zeros(lead), speech])
    if speech.shape != noise.shape:
        raise ValueError(f"noise must be {LEAD_SECONDS} s longer than speech")

    def at(signal, response, delay=0):
        """Signal at a microphone, ``delay`` samples late, without the lead."""
        return fftconvolve(signal, response)[lead - delay:signal.shape[0] - delay]

    s = at(speech, room.speech_main)
    v = at(noise, room.noise_main)
    speech_gain = SPEECH_RMS / np.sqrt(np.mean(s ** 2))
    noise_gain = SPEECH_RMS * 10 ** (-spec.snr_db / 20) / np.sqrt(np.mean(v ** 2))
    s = speech_gain * s
    v = noise_gain * v

    x = (noise_gain * at(noise, room.noise_ref, room.ref_delay)
         + speech_gain * at(speech, room.speech_ref, room.ref_delay))
    x /= np.sqrt(np.mean(x ** 2))
    return Mix(spec, s + v, x, s, v)


def load_mix(spec: MixSpec, data_dir: Path) -> Mix:
    speech = _prepare(_read(data_dir / spec.speech_file, SECONDS))
    seconds = LEAD_SECONDS + SECONDS
    if spec.noise == WHITE:
        noise = np.random.default_rng(spec.noise_start).standard_normal(seconds * SOURCE_FS)
    else:
        noise = _read(data_dir / "DEMAND" / spec.noise / "ch01.wav", seconds,
                      spec.noise_start)
    return mix_signals(speech, _prepare(noise), spec)


# ------------------------------------------------------------- choice of clips
def _speakers_by_sex(data_dir: Path) -> Dict[str, List[str]]:
    """Speakers of dev-clean, from lines such as ``84 | F | dev-clean | 8.02 | Name``."""
    path = data_dir / "LibriSpeech" / "SPEAKERS.TXT"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run python scripts/download_data.py")
    by_sex: Dict[str, List[str]] = {"F": [], "M": []}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = [f.strip() for f in line.split("|")]
        if not line.startswith(";") and len(fields) >= 3 and fields[2] == "dev-clean":
            by_sex[fields[1]].append(fields[0])
    return {sex: sorted(ids, key=int) for sex, ids in by_sex.items()}


def _choose_clip(data_dir: Path, speaker: str, rng: np.random.Generator) -> str:
    """A random clip of this speaker that is long enough."""
    clips = sorted((data_dir / "LibriSpeech" / "dev-clean" / speaker).rglob("*.flac"),
                   key=lambda p: p.name)
    for i in rng.permutation(len(clips)):
        if sf.info(clips[i]).frames >= SECONDS * SOURCE_FS:
            return clips[i].relative_to(data_dir).as_posix()
    raise ValueError(f"speaker {speaker} has no clip of {SECONDS} s")


def choose_speech(data_dir: Path, split: str) -> List[Tuple[str, str]]:
    """``[(speaker, clip), ...]`` of a split: first the women, then the men."""
    rng = np.random.default_rng(SEED)
    chosen = []
    for sex, speakers in _speakers_by_sex(data_dir).items():
        order = [speakers[i] for i in rng.permutation(len(speakers))]
        k = SPEAKERS_PER_SEX["tuning"]
        part = order[:k] if split == "tuning" else order[k:k + SPEAKERS_PER_SEX["comparison"]]
        chosen += part
    return [(sp, _choose_clip(data_dir, sp, np.random.default_rng([SEED, int(sp)])))
            for sp in chosen]


def _noise_start(data_dir: Path, noise: str, speaker: str, split: str) -> int:
    """Random start in the first (tuning) or second (comparison) half."""
    path = data_dir / "DEMAND" / noise / "ch01.wav"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: run python scripts/download_data.py")
    half = sf.info(path).frames // 2
    rng = np.random.default_rng([SEED, NOISES.index(noise), int(speaker)])
    start = int(rng.integers(half - (LEAD_SECONDS + SECONDS) * SOURCE_FS + 1))
    return start if split == "tuning" else half + start


def tuning_set(data_dir: Path) -> List[MixSpec]:
    """2 speakers x 4 noises x 3 SNRs = 24 mixes, one speaker per room."""
    return [MixSpec(speaker, clip, noise, _noise_start(data_dir, noise, speaker, "tuning"),
                    snr, room)
            for (speaker, clip), room in zip(choose_speech(data_dir, "tuning"), ROOMS)
            for noise in NOISES for snr in SNRS_DB]


def comparison_set(data_dir: Path) -> List[MixSpec]:
    """4 speakers x 4 noises x 3 SNRs x 2 rooms = 96 mixes. SNR and room change
    nothing else: the same speech and noise segments are used for all of them."""
    return [MixSpec(speaker, clip, noise, _noise_start(data_dir, noise, speaker, "comparison"),
                    snr, room)
            for speaker, clip in choose_speech(data_dir, "comparison")
            for noise in NOISES for snr in SNRS_DB for room in ROOMS]