# Milestone 3: evaluation on real speech and noise

Which adaptive filter cleans up speech best, and at what cost? This milestone
connects the C++ filters to Python and compares LMS, NLMS and RLS on 96
simulated recordings made from real speech and real noise.

## Result

| | SNR gain | PESQ | STOI | CPU per sample |
|---|---|---|---|---|
| Unprocessed | - | 1.76 | 0.748 | - |
| LMS | 5.7 dB | 2.02 | 0.849 | 0.26 us |
| NLMS | 5.5 dB | 2.01 | 0.847 | 0.44 us |
| **RLS** | **8.9 dB** | **2.31** | **0.902** | 82 us |
| Best fixed filter | 12.1 dB | 2.64 | 0.915 | - |

RLS is better than NLMS on 86 of 96 recordings, by 3.4 dB on average, and costs
about 190 times as much. Live audio at 8 kHz allows 125 us per sample, so RLS
with 256 taps fits on one laptop core, but without much room to spare. All tables
and figures: [comparison](comparison.md).

![SNR gain over time](figures/comparison_over_time.png)

## What we learned

**Room echo sets the limit.** In the treated room (RT60 0.14 s) RLS gains 12.5 dB
and LMS 7.0 dB. In the furnished room (0.36 s) they gain 5.3 and 4.4 dB: 256 taps
cover only 32 ms of the echo. The settled gain of RLS (6.5 dB) is then almost that
of the best fixed filter (6.6 dB), so a better algorithm would hardly help.

**Longer filters help RLS most.** With 512 taps RLS reaches 19.3 dB (treated) and
12.0 dB (furnished). LMS and NLMS improve in the furnished room but not in the
treated one: with the small steps that protect the speech, 10 s is probably not
enough to learn that many weights. RLS with 512 taps is too slow for live audio on
one core. A frequency-domain block LMS, which makes long filters cheap, is the
natural next algorithm.

**The speech itself disturbs the filter.** The louder the speech, the less any
filter gains: at +10 dB input SNR, RLS gains 5.2 dB, LMS 2.1 and NLMS 1.6. This is
the effect Widrow's theory predicted in Milestone 1.

**NLMS is not better than LMS here.** LMS is 0.2 dB ahead. The mixes are scaled to
a reference of unit power, which gives LMS for free what NLMS measures by itself.
In a real-time system, where the noise level is unknown, NLMS is the safer choice.

**The best fixed filter is not a strict limit.** On narrowband noise a filter that
keeps adapting can follow the noise from moment to moment. With 128 taps in the
furnished room, LMS reaches 3.3 dB and the best fixed filter 2.7 dB.

## Known weak spot

The reference microphone must hear the noise and not the speaker. When it is 1 m
instead of 0.1 m from the noise source, the filter removes speech too. At +10 dB
input SNR all three filters then make the recording worse, by 1.8 to 2.7 dB. Even
with a good reference, a few recordings got slightly worse (LMS 1, NLMS 2 and RLS 2
of 96, by at most 1.3 dB).

![SNR gain by reference distance](figures/comparison_reference_distance.png)

## How the comparison was kept fair

- The settings were [tuned](tuning.md) on 24 other mixes, with other speakers and
  other parts of the noise recordings, and frozen before the comparison was run.
- SNR gain counts everything in the output that is not the clean speech, including
  speech that the filter removed by mistake.
- All filters get exactly the same recordings.

## Limits of these results

- Simulated rooms in which nothing moves. This favours RLS with its long memory
  (about 4 s); a person walking through a real room would change the picture.
- Each noise is played from one point. Real cafeteria noise comes from everywhere
  and is much harder to cancel.
- Four speakers and 10 s per recording. The 96 mixes reuse the same voices and noise
  segments, so they are not 96 independent experiments.
- PESQ and STOI predict what listeners would say. No listening test was made.

## What was built

| Part | Where |
|---|---|
| Python bindings of the C++ filters (float32 and float64) | `anc.cpp` |
| float32 check: LMS and NLMS match float64 within 0.001 dB | [float32_check.md](float32_check.md) |
| Regularized RLS, which survives silence and pure tones | `RLS(..., regularize=True)` |
| CPU benchmark | [cpu_benchmark.md](cpu_benchmark.md) |
| Dataset download, with licenses and credits | [datasets.md](datasets.md) |
| Rooms, mixes, metrics, tuning and comparison | `anc.evaluation` |

Two findings along the way:

- **Plain RLS breaks down on steady hum, even in float64**, after about 27,000
  samples (27 s in the Milestone 1 hum case). The regularized version does not.
- **RLS was limited by memory access.** Walking its matrix by rows instead of
  columns made it 2.4 times faster at 256 taps, and the regularized version 3.8
  times, with bit-identical output.

## Reproduce

    pip install -e "python[test,eval,plot]"
    python scripts/download_data.py       # 0.8 GB
    python scripts/run_tuning.py          # about 10 minutes
    python scripts/run_comparison.py      # about 10 minutes

The code is covered by 319 fast Python tests and 108 C++ tests (2 of them skipped on
purpose), run on Linux and Windows. CI never downloads the datasets.