// float32 smoke tests (Milestone 2, step 6).
//
// float32 cannot match the NumPy float64 reference sample by sample, so each
// float32 filter is compared with the same filter in float64 C++ (which itself
// matches NumPy, see test_filters.cpp) on the golden inputs.
//
// Thresholds calibrated once on the first run (2026-12-26) and frozen:
//   measured worst case       max|e32 - e64|/max|d| = 1.3e-6,  rel. weight distance = 7.6e-7
//   thresholds                1e-4 (about 75x margin),          1e-5 (about 13x margin)
// The full float32 metric check (misalignment within 0.5 dB, convergence time
// within 10%) needs the true plant and ensembles: Milestone 3, via the bindings.
//
// RLS<float> is experimental: its golden numbers are reported, not asserted.
// Its known failure (covariance wind-up) is pinned down by RLSWindUpUnderSilence.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "anc/lms.hpp"
#include "anc/rls.hpp"
#include "golden.hpp"

namespace {

using anc::LMS;
using anc::NLMS;
using anc::RLS;

constexpr double kMaxRelErrorE = 1e-4;   // max|e32 - e64| / max|d|
constexpr double kMaxRelWeightDist = 1e-5;  // ||w32 - w64|| / ||w64||

struct Float32Result {
    bool finite;
    double rel_err_e;
    double rel_weight_dist;
};

template <typename F64, typename F32>
Float32Result run_both(F64& f64, F32& f32, const anc::golden::Case& c) {
    const auto& s = anc::golden::signal_named(c.signal);
    const auto d = anc::golden::load(s.d), x = anc::golden::load(s.x);
    const std::size_t N = d.size(), L = f64.length();
    std::vector<double> e64(N);
    std::vector<float> d32(N), x32(N), e32(N);
    for (std::size_t i = 0; i < N; ++i) {
        d32[i] = static_cast<float>(d[i]);
        x32[i] = static_cast<float>(x[i]);
    }
    f64.process(d.data(), x.data(), e64.data(), nullptr, N);
    f32.process(d32.data(), x32.data(), e32.data(), nullptr, N);

    Float32Result r{true, 0.0, 0.0};
    double max_d = 0.0, max_de = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        r.finite = r.finite && std::isfinite(e32[i]);
        max_d = std::max(max_d, std::abs(d[i]));
        max_de = std::max(max_de, std::abs(static_cast<double>(e32[i]) - e64[i]));
    }
    double num = 0.0, den = 0.0;
    for (std::size_t k = 0; k < L; ++k) {
        const double w64 = f64.weights()[k];
        const double dw = static_cast<double>(f32.weights()[k]) - w64;
        r.finite = r.finite && std::isfinite(f32.weights()[k]);
        num += dw * dw;
        den += w64 * w64;
    }
    r.rel_err_e = max_de / max_d;
    r.rel_weight_dist = std::sqrt(num / den);
    return r;
}

void check_float32(const char* filter_name) {
    using namespace anc::golden;
    const bool experimental = std::strcmp(filter_name, "rls") == 0;
    int found = 0;
    for (const auto& c : kCases) {
        if (std::strcmp(c.filter, filter_name) != 0) continue;
        ++found;
        SCOPED_TRACE(std::string(c.signal) + "/" + c.filter);
        Float32Result r{};
        if (std::strcmp(filter_name, "lms") == 0) {
            LMS<double> f64(kLMS.n_taps, kLMS.mu);
            LMS<float> f32(kLMS.n_taps, static_cast<float>(kLMS.mu));
            r = run_both(f64, f32, c);
        } else if (std::strcmp(filter_name, "nlms") == 0) {
            NLMS<double> f64(kNLMS.n_taps, kNLMS.mu, kNLMS.eps);
            NLMS<float> f32(kNLMS.n_taps, static_cast<float>(kNLMS.mu),
                            static_cast<float>(kNLMS.eps));
            r = run_both(f64, f32, c);
        } else {
            RLS<double> f64(kRLS.n_taps, kRLS.lam, kRLS.delta);
            RLS<float> f32(kRLS.n_taps, static_cast<float>(kRLS.lam),
                           static_cast<float>(kRLS.delta));
            r = run_both(f64, f32, c);
        }
        std::cout << "[float32] " << c.signal << "/" << c.filter << (experimental ? " (report only)" : "")
                  << ": finite = " << r.finite << ", max|e32-e64|/max|d| = " << r.rel_err_e
                  << ", ||w32-w64||/||w64|| = " << r.rel_weight_dist << "\n";
        if (experimental) continue;
        EXPECT_TRUE(r.finite);
        EXPECT_LE(r.rel_err_e, kMaxRelErrorE);
        EXPECT_LE(r.rel_weight_dist, kMaxRelWeightDist);
    }
    EXPECT_EQ(found, 2) << "expected one golden case per signal for " << filter_name;
}

TEST(Float32, LMSTracksFloat64OnGoldenInputs) { check_float32("lms"); }
TEST(Float32, NLMSTracksFloat64OnGoldenInputs) { check_float32("nlms"); }
TEST(Float32, RLSReportOnGoldenInputs) { check_float32("rls"); }

// ---------------------------------------------------------------------------
// Documented failure: RLS covariance wind-up (decision log, Milestone 2).
// With no excitation, P grows as lambda^-n / delta in every direction:
// 100 * e^(0.001 n) for lambda = 0.999, delta = 0.01, which exceeds the float
// maximum (3.4e38) near n = 84,000. (double: near n = 705,000; not run in CI.)
// If wind-up protection is ever added, this test fails on purpose: update it
// together with the docs and the decision log.
// ---------------------------------------------------------------------------
bool all_finite(const float* p, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        if (!std::isfinite(p[i])) return false;
    return true;
}

TEST(Float32, RLSWindUpUnderSilence) {
    RLS<float> f(32, 0.999f, 0.01f);
    const std::size_t B = 1000;
    std::vector<float> zeros(B, 0.0f), e(B);
    std::size_t n = 0;
    std::size_t first_non_finite = 0;
    while (n < 100000) {
        f.process(zeros.data(), zeros.data(), e.data(), nullptr, B);
        n += B;
        if (n == 50000) {
            EXPECT_TRUE(all_finite(f.inverse_correlation(), 32 * 32))
                << "P should still be finite after 50,000 silent samples";
        }
        if (first_non_finite == 0 && !all_finite(f.inverse_correlation(), 32 * 32))
            first_non_finite = n;
    }
    std::cout << "[float32] RLS wind-up under silence: P non-finite by n = " << first_non_finite
              << "\n";
    EXPECT_GT(first_non_finite, 50000u);
    EXPECT_LE(first_non_finite, 100000u) << "wind-up no longer occurs: update test, docs, decision log";
}

}  // namespace