"""Simulated rooms: how sound travels from the speaker and the noise source to
the main and the reference microphone.

One rectangular room with fixed positions, in two versions that differ only in
wall absorption. Impulse responses come from the image-source method
(pyroomacoustics).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pyroomacoustics as pra

FS = 8000                              # sample rate of the evaluation [Hz]
SIZE = (5.0, 4.0, 2.7)                 # room [m]
NOISE_SOURCE = (1.2, 3.0, 1.3)
SPEAKER = (3.6, 1.45, 1.5)             # 0.29 m from the main microphone
MAIN_MIC = (3.5, 1.2, 1.4)             # 2.92 m from the noise source
ROOMS = {"treated": 0.15, "furnished": 0.30}    # design RT60 [s]

REF_DISTANCE = 0.1                     # reference mic to noise source [m]
DELAY_MARGIN = 8                       # samples; see RoomResponses.ref_delay


@dataclass(frozen=True)
class RoomResponses:
    """Impulse responses ``<source>_<microphone>`` at ``FS``."""

    speech_main: np.ndarray
    noise_main: np.ndarray
    speech_ref: np.ndarray
    noise_ref: np.ndarray
    ref_delay: int
    """Delay to apply to the reference signal [samples]. The noise reaches the
    main microphone later than the reference; without a delay the first taps of
    the filter would only wait. The margin keeps the filter causal."""
    rt60: float                        # measured from noise_main [s]


@lru_cache(maxsize=None)
def room_responses(room: str, ref_distance: float = REF_DISTANCE) -> RoomResponses:
    absorption, order = pra.inverse_sabine(ROOMS[room], SIZE)
    box = pra.ShoeBox(SIZE, fs=FS, materials=pra.Material(absorption), max_order=order)
    box.add_source(NOISE_SOURCE)
    box.add_source(SPEAKER)
    ref_mic = np.add(NOISE_SOURCE, (ref_distance, 0.0, 0.0))
    box.add_microphone(np.column_stack([MAIN_MIC, ref_mic]))

    # The simulator's own high-pass filter runs forwards and backwards. That is
    # not causal and would limit the cancellation, so it is switched off here;
    # mixes.py removes low frequencies with a causal filter instead.
    before = pra.constants.get("rir_hpf_enable")
    pra.constants.set("rir_hpf_enable", False)
    try:
        box.compute_rir()
    finally:
        pra.constants.set("rir_hpf_enable", before)

    (noise_main, speech_main), (noise_ref, speech_ref) = box.rir    # [microphone][source]
    travel = np.linalg.norm(np.subtract(NOISE_SOURCE, MAIN_MIC)) - ref_distance
    delay = int(round(travel / box.c * FS)) - DELAY_MARGIN
    rt60 = float(pra.experimental.measure_rt60(noise_main, fs=FS))
    return RoomResponses(speech_main, noise_main, speech_ref, noise_ref, delay, rt60)