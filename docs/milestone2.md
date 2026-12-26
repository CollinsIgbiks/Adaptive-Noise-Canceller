# Milestone 2: C++ core

The NumPy reference filters from Milestone 1 (LMS, NLMS, RLS) ported to C++17 behind one streaming
API, with a CMake build, a GoogleTest suite and CI on three compilers.

**Result:** the C++ float64 output matches the NumPy golden vectors to a relative error of
1e-16 to 3e-15, against a tolerance of 1e-9. `process()`, `step()` and `reset()` are proven
allocation-free. 104 tests pass on GCC, Clang and MSVC.

## 1. Build and layout

```
cpp/
  CMakeLists.txt            library anc_core, options, warnings
  cmake/GoldenParams.cmake  generates golden_params.hpp from tests/data/golden/manifest.json
  include/anc/              adaptive_filter.hpp, lms.hpp, rls.hpp, version.hpp
  src/                      explicit float/double instantiations
  tests/                    GoogleTest suites, .npy reader, allocation counter
.github/workflows/cpp.yml   CI: cpp (ubuntu-gcc), cpp (ubuntu-clang), cpp (windows-msvc)
```

| Option | Default | Effect |
|---|---|---|
| `ANC_BUILD_TESTS` | ON | Builds the test programs `anc_tests` and `anc_alloc_tests` |
| `ANC_STRICT_FP` | ON | No FMA contraction (`-ffp-contract=off`, `/fp:precise`), so all compilers round identically |

Warnings are errors on our own targets (`-Wall -Wextra -Wpedantic -Wconversion -Wshadow`, `/W4 /permissive-`).

**Dependencies**

| Dependency | License | Use | How |
|---|---|---|---|
| GoogleTest 1.18.0 | BSD-3-Clause | Tests only | CMake FetchContent, official release archive pinned by SHA-256 |

The library itself has no dependencies. The tech stack planned vcpkg. It was replaced by
FetchContent because Milestone 2 needs only GoogleTest, and FetchContent needs no extra tool in
CI. The release archive is used instead of a git clone because cloning failed on a Windows
machine (the repo was in a synced Desktop folder), and the hash also guards the download.

## 2. API

```cpp
template <typename T>  // float or double
class AdaptiveFilter {
public:
    virtual void process(const T* d, const T* x, T* e, T* y, std::size_t n) noexcept = 0;
    virtual T step(T d, T x, T* y = nullptr) noexcept = 0;   // returns e
    virtual void reset() noexcept = 0;
    const T* weights() const noexcept;
    std::size_t length() const noexcept;
    std::uint64_t samples_processed() const noexcept;
};
anc::LMS<T>(n_taps, mu);  anc::NLMS<T>(n_taps, mu, eps = 1e-8);  anc::RLS<T>(n_taps, lam = 0.999, delta = 0.01);
```

- Same conventions as the reference: primary `d` first, reference `x` second; newest-first
  regressor; a-priori error `e = d − y`; state carries over between calls.
- Caller-provided buffers. `y` may be `nullptr`. In-place use is allowed (`e` may point to `d`, `y` to `x`).
- **Real-time safety:** all memory is allocated in the constructor. `process()`, `step()` and
  `reset()` never allocate, throw, lock or do I/O. Invalid parameters throw
  `std::invalid_argument` in the constructor, with the same rules as Python.
- **Supported:** LMS and NLMS in float and double, RLS in double. **RLS in float is
  experimental** (see section 6).

## 3. Implementation notes

- **One virtual call per block.** `process()` is virtual. The per-sample loop lives in a shared
  template (`detail::FilterImpl`) that calls each algorithm's `update()` directly, so the update is inlined.
- **Mirrored regressor buffer (2L).** Each sample is written twice, so the newest-first window is
  always one contiguous slice and the inner loops need no modulo.
- **RLS** follows `rls.py` step by step. The update `P = (P − k·(Pu)ᵀ)/λ` and the forced symmetry
  `P = (P + Pᵀ)/2` are fused over the upper triangle, with exactly the reference's operations per element.
- **Golden parameters** are read from `manifest.json` by CMake at configure time
  (`string(JSON)`), so the manifest stays the single source of truth with no JSON library. Numbers
  are copied as text, so C++ parses the same decimal strings as Python. The float64 tolerance
  (1e-9) is hardcoded once in `cpp/tests/golden.hpp`, because the manifest states it only as text.

## 4. Verification

**Golden vectors (float64, C++ vs NumPy).** Tolerance: `max|Δ| ≤ 1e-9·max|d|` for `e` and `y`, and
`1e-9·max|w_np|` for the final weights.

| Case | max\|Δe\| / max\|d\| | max\|Δw\| / max\|w\| |
|---|---|---|
| white / LMS | 5.1e-16 | 1.8e-16 |
| coloured / LMS | 5.4e-16 | 4.3e-16 |
| white / NLMS | 7.7e-16 | 1.2e-16 |
| coloured / NLMS | 7.6e-16 | 3.7e-16 |
| white / RLS | 6.4e-16 | 1.8e-16 |
| coloured / RLS | 3.0e-15 | 7.4e-16 |

With `ANC_STRICT_FP`, GCC 13, Clang 18 and MSVC print identical values for every case, here and
in section 5. The remaining differences come from NumPy summing dot products in a different
order. For comparison, the reference itself reproduces the Windows-generated vectors on Linux to
about 1e-15.

**Test suite** (104 tests in two programs, of which 2 are skipped on purpose):

- **Golden:** all three filters on both signals.
- **Streaming API**, for every filter in float and double: block sizes 1, 7, 256 and whole-signal
  are bit-identical; `step` vs `process`; `reset`; null `y`; in-place use; use through the base
  class; sample counter; convergence.
- **Independent implementations:** plain shift-register LMS, NLMS and RLS, which are
  bit-identical; RLS against the exact batch weighted regularized least-squares solution.
- **RLS:** P stays exactly symmetric; P(0) = I/δ; `reset`; parameter validation.
- **`.npy` reader:** every format outside v1.0 `<f8` 1-D C-order is rejected.
- **Allocation-free:** `anc_alloc_tests` replaces global `operator new`/`delete` (every form) and
  counts calls. Zero allocations in `process`, `step` and `reset` for all filters. The counter's
  self-test sees exactly 5 allocations for 5 kinds of `new`.

**Planted-bug checks** (scratch copies, not committed) confirm that the tests can fail:

| Planted bug | Caught by |
|---|---|
| LMS μ changed by 1e-6 relative | Golden (error 3e-7) |
| NLMS without ε | Golden (error 2.6e-9) |
| One allocation per sample | Allocation test (2,370 counted, the number of samples processed) |
| RLS without forced symmetry | Exact-symmetry and naive-RLS tests (golden passes: only rounding changes) |
| RLS diagonal not divided by λ | Golden, batch LS, naive RLS |
| RLS P(0) = δ·I | Golden, batch LS, naive RLS, initial-P and reset tests |

## 5. float32

float32 cannot match the float64 reference sample by sample, so each float32 filter is compared
with the same filter in float64 C++ on the golden inputs. The thresholds were calibrated once on
the first run and frozen.

| Case | max\|e32 − e64\| / max\|d\| | ‖w32 − w64‖ / ‖w64‖ |
|---|---|---|
| white / LMS | 4.1e-7 | 4.9e-7 |
| coloured / LMS | 3.2e-7 | 4.1e-7 |
| white / NLMS | 4.1e-7 | 1.8e-7 |
| coloured / NLMS | 3.7e-7 | 3.2e-7 |
| white / RLS (report only) | 6.7e-7 | 7.6e-7 |
| coloured / RLS (report only) | 1.3e-6 | 3.7e-7 |
| **Threshold (LMS, NLMS)** | **1e-4** | **1e-5** |

The planned "tail error power within 0.5 dB" criterion was replaced by the error criterion above.
On these signals the tail power is dominated by the measurement noise, which is the same in both
runs, so that criterion could not detect anything.

**Long runs** (1,048,576 samples, AR(1) reference, 32-tap plant as in Milestone 1; not in CI): float
and double reach the same misalignment within 0.1 dB for all three filters. RLS was run at spread
a = 0.5, 0.9 and 0.99 (λ = 0.999) and at a = 0.9 with λ = 0.9999. With forced symmetry, float RLS
showed no loss of positive definiteness in normal operation.

The full float32 metric check from the decision log (misalignment within 0.5 dB, convergence time
within 10%) needs the true plant and ensembles. It moves to Milestone 3, via the Python bindings.

## 6. Known limitation: RLS covariance wind-up

RLS keeps P = R⁻¹ with R(n) = λⁿδI + Σ λ^(n−1−i) u(i)u(i)ᵀ. In any direction v that the reference
does not excite (all directions during silence; all but two per sinusoid for pure tones),
vᵀPv = λ⁻ⁿ/δ grows without bound: 100·e^(0.001·n) for λ = 0.999, δ = 0.01.

| Reference | float32 non-finite after | float64 non-finite after |
|---|---|---|
| Silence | 85,000 samples (~11 s at 8 kHz) | 705,000 samples (~88 s) |
| Two tones (50 + 100 Hz at 1 kHz) | 86,000 samples | 692,000 samples |

Theory predicts about 84,000 (float) and 705,000 (double). This is a property of conventional
RLS, not an implementation bug, and double fails too, only later. Before overflow, a huge P makes
the first update after silence jump, and cancellation in `P − k·(Pu)ᵀ` can break positive
definiteness. LMS and NLMS are not affected (their update is zero when u = 0).

This matters for long real recordings (Milestone 3) and live audio (Milestone 6). The test
`Float32.RLSWindUpUnderSilence` pins the float behaviour down; it fails on purpose if protection
is ever added. Candidate fix for Milestone 3, with a NumPy reference first: a trace bound on P,
gating adaptation on reference power, regularized RLS, or a variable forgetting factor.

**Correction (Milestone 3):** the ~692,000 samples given for double on pure tones is when
P overflows. The output is ruined much earlier: on mains hum (L = 32, λ = 0.999), P loses
positive definiteness after about 25,000 samples and cancellation fails by about 28,000.
`RLS(..., regularize = true)`, added in Milestone 3, prevents this.

## 7. Carried over

- float32 metric check against the decision-log criteria: Milestone 3 (bindings, ensembles).
- CPU cost per sample: not measured yet. A first benchmark belongs with the evaluation harness (Milestone 3).
- RLS wind-up protection: Milestone 3 candidate (section 6).

## Build and test (Windows, PowerShell)

Requires CMake ≥ 3.20 and the MSVC Build Tools ("Desktop development with C++").

```powershell
cmake -S cpp -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```