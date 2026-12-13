# Milestone 1: NumPy reference filters and synthetic test bench

## Summary

LMS, NLMS and RLS are implemented in NumPy as the reference the later C++
core is tested against. A synthetic bench with a known 32-tap plant runs
five cases (A–E) at R = 100 independent runs each. Every pass criterion is
an automated test, and most are checked against theory rather than a fixed
threshold: **wherever theory gives a prediction, the measured value lands
within 0.3 dB of it.**

Full numbers: [`bench_results.md`](bench_results.md).
Regenerate everything with `python scripts/run_bench.py`.

## Setup

All cases share one structure: a reference `x` reaches the primary input
through a known plant `h`, so `d = s + v + m` with `v = h * x`, a wanted
signal `s`, and measurement noise `m` at −40 dB. Because `h`, `s` and `m`
are known, the bench measures the true residual `v − y` and the weight
misalignment ‖w − h‖²/‖h‖² directly.

One parameter set for every case: LMS μ = 0.005, NLMS μ = 0.5,
RLS λ = 0.999, filter length L = 32.

## Results

### A — white reference: convergence and steady state

![Case A learning curves](figures/a_learning_curves.png)

All three filters identify the plant. Steady-state misalignment matches the
small-step-size theory M·σ²_m to within 0.2 dB: LMS −50.7 dB (theory −50.6),
NLMS −44.6 (−44.8), RLS −57.9 (−58.0). NLMS converges fastest here
(360 samples) but pays for it with the highest floor; its misadjustment is
−4.59 dB against μ/(2−μ) = −4.77 dB.

![Weights](figures/a_weights.png)

**Filter shorter than the plant (L = 16).** The floor is not the unmodelled
tail energy alone but *tail + M·(tail + noise)*: the tail acts as extra noise
in the update. Measured floors are within 0.13 dB of that prediction.

![Undermodelled floor](figures/a_undermodelled.png)

### B — weak sine in noise: Widrow's misadjustment result

![Sine in noise](figures/b_sine_in_noise.png)

The wanted signal is uncorrelated with the reference, so the canceller leaves
it alone (amplitude change ≤ 0.04 dB). But it also acts as disturbance in the
weight update, which limits the noise reduction to σ²_v / (M(σ²_s + σ²_m) + σ²_m).
Measured: LMS 30.2 dB (predicted 30.1), NLMS 24.5 (24.6), RLS 36.0 (35.8).
The trade-off is the classic one: a smaller misadjustment means cleaner output
but slower adaptation.

### C — mains hum: conditioning and tracking

![Mains hum](figures/c_mains_hum.png)

With an exact-frequency reference all three filters remove the 50/100/150 Hz
hum by 61–88 dB. Two findings:

- **Sample rate matters.** At 8 kHz all three harmonics fall inside one
  resolution bin of a 32-tap filter (fs/L = 250 Hz) and the reference
  correlation matrix has an eigenvalue spread of ~5×10⁶ over the hum
  components; attenuation was only 2–20 dB. At 1 kHz the spread is ~2.
- **Memory vs. drift.** With the reference 0.5 Hz off, the filter must keep
  rotating its phase. LMS and NLMS keep 12–28 dB; RLS gets ~0 dB, because its
  1 s memory averages over half of the 2 s phase-drift cycle.

### D — coloured reference: eigenvalue spread

![Coloured noise](figures/d_coloured_noise.png)

Going from an AR(1) coefficient of 0.5 (spread ≈ 9) to 0.9 (spread ≈ 361)
slows LMS from 3,030 to 19,830 samples. NLMS slows less; RLS is unaffected
and reaches −30 dB in 50 samples in both. Note that RLS's convergence time
under the "within 3 dB of steady state" rule is ~1,100 samples: after its
fast start it keeps improving slowly, as its least-squares average fills its
~1,000-sample memory.

### E — sudden plant change: tracking

![Tracking](figures/e_tracking.png)

LMS and NLMS re-converge about as fast as they first converged
(1,290 vs 1,260 and 400 vs 360 samples). RLS is fast at the start but slow to
recover: the old data's weight decays as λ^m, so misalignment (a power)
decays as λ^(2m), predicting m* = ln(M₀/ss) / (2(1 − λ)) = 6,795 samples;
measured 6,780. Without forgetting (λ = 1) RLS averages the old and new plant
and stalls at −4.3 dB: a documented failure case.

## What changed during the milestone

The first prototype run exposed five problems with the planned criteria,
all fixed before the thresholds were frozen:

1. Case C moved from 8 kHz to 1 kHz (conditioning, above).
2. Case B: a fixed "≥ 30 dB" target ignored Widrow's result; replaced by
   the prediction, with the sine lowered to −20 dB.
3. The undermodelled floor needed the misadjustment term.
4. RLS's fast start is measured as time to −30 dB, not by the relative rule.
5. The RLS re-convergence bound was first derived as an amplitude decay;
   misalignment is a power, so the exponent doubles.

## Verification

- 119 tests in CI (R = 20), plus 44 criteria tests at R = 100
  (`pytest -m slow`).
- Filters are checked against independent implementations: a naive loop for
  LMS/NLMS and the exact batch weighted least-squares solution for RLS.
- `step()` and `process()` agree exactly, and the output is identical for
  block sizes 1, 7, 256 and the whole signal.

## Next

Milestone 2 ports the three filters to C++17. The NumPy code is the source of
truth: golden input/output vectors from this milestone will be checked
sample by sample (float64, relative tolerance 1e-9), and float32 builds on
the metrics above.