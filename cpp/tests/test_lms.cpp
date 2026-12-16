// Tests for LMS and NLMS: golden vectors (float64) and the streaming API.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "anc/lms.hpp"
#include "golden.hpp"

namespace {

using anc::LMS;
using anc::NLMS;

// ---------------------------------------------------------------------------
// Golden vectors: C++ float64 vs NumPy reference
// ---------------------------------------------------------------------------
void check_golden(const char* filter_name) {
    int found = 0;
    for (const auto& c : anc::golden::kCases) {
        if (std::strcmp(c.filter, filter_name) != 0) continue;
        ++found;
        SCOPED_TRACE(std::string(c.signal) + "/" + c.filter);
        anc::golden::Comparison r{};
        if (std::strcmp(filter_name, "lms") == 0) {
            LMS<double> f(anc::golden::kLMS.n_taps, anc::golden::kLMS.mu);
            r = anc::golden::compare_case(f, c);
        } else {
            NLMS<double> f(anc::golden::kNLMS.n_taps, anc::golden::kNLMS.mu, anc::golden::kNLMS.eps);
            r = anc::golden::compare_case(f, c);
        }
        std::cout << "[golden] " << c.signal << "/" << c.filter << ": max|de|/max|d| = "
                  << r.err_e / r.max_d << ", max|dy|/max|d| = " << r.err_y / r.max_d
                  << ", max|dw|/max|w| = " << r.err_w / r.max_w << "\n";
        EXPECT_TRUE(r.e_ok()) << "max |e_cpp - e_np| = " << r.err_e << ", max|d| = " << r.max_d;
        EXPECT_TRUE(r.y_ok()) << "max |y_cpp - y_np| = " << r.err_y << ", max|d| = " << r.max_d;
        EXPECT_TRUE(r.w_ok()) << "max |w_cpp - w_np| = " << r.err_w << ", max|w| = " << r.max_w;
    }
    EXPECT_EQ(found, 2) << "expected one golden case per signal for " << filter_name;
}

TEST(Golden, LMSMatchesReference) { check_golden("lms"); }
TEST(Golden, NLMSMatchesReference) { check_golden("nlms"); }

// ---------------------------------------------------------------------------
// Streaming API: the same checks for both filters and both scalar types
// ---------------------------------------------------------------------------
template <typename F> struct Maker;
template <typename T> struct Maker<LMS<T>> {
    static LMS<T> make() { return LMS<T>(32, T(0.005)); }
};
template <typename T> struct Maker<NLMS<T>> {
    static NLMS<T> make() { return NLMS<T>(32, T(0.5), T(1e-8)); }
};

template <typename T>
struct Signals {
    std::vector<T> d, x;
};

// Deterministic test signals: x white, d = x filtered by a short FIR plus noise.
template <typename T>
Signals<T> make_signals(std::size_t n) {
    std::mt19937 rng(2026);
    std::normal_distribution<double> g(0.0, 1.0);
    const double h[4] = {0.8, -0.4, 0.2, -0.1};
    std::vector<double> x(n);
    for (auto& v : x) v = g(rng);
    Signals<T> s{std::vector<T>(n), std::vector<T>(n)};
    for (std::size_t i = 0; i < n; ++i) {
        double acc = 0.01 * g(rng);
        for (std::size_t k = 0; k < 4 && k <= i; ++k) acc += h[k] * x[i - k];
        s.d[i] = static_cast<T>(acc);
        s.x[i] = static_cast<T>(x[i]);
    }
    return s;
}

template <typename F>
class StreamingApi : public ::testing::Test {
protected:
    using Scalar = typename F::value_type;
    static constexpr std::size_t kN = 1000;
    Signals<Scalar> sig_ = make_signals<Scalar>(kN);

    // Runs a fresh filter over the signal in blocks of `block` samples.
    void run_blocks(std::size_t block, std::vector<Scalar>& e, std::vector<Scalar>& y,
                    std::vector<Scalar>& w) const {
        F f = Maker<F>::make();
        e.assign(kN, Scalar(0));
        y.assign(kN, Scalar(0));
        for (std::size_t i = 0; i < kN; i += block) {
            const std::size_t n = std::min(block, kN - i);
            f.process(sig_.d.data() + i, sig_.x.data() + i, e.data() + i, y.data() + i, n);
        }
        w.assign(f.weights(), f.weights() + f.length());
    }
};

using FilterTypes = ::testing::Types<LMS<double>, NLMS<double>, LMS<float>, NLMS<float>>;

// Readable test names, e.g. StreamingApi/NLMS_float.
struct FilterName {
    template <typename F>
    static std::string GetName(int) {
        const std::string algo = std::is_same<F, LMS<typename F::value_type>>::value ? "LMS" : "NLMS";
        return algo + (std::is_same<typename F::value_type, float>::value ? "_float" : "_double");
    }
};
TYPED_TEST_SUITE(StreamingApi, FilterTypes, FilterName);

TYPED_TEST(StreamingApi, BlockSizesGiveIdenticalResults) {
    using T = typename TestFixture::Scalar;
    std::vector<T> e0, y0, w0;
    this->run_blocks(TestFixture::kN, e0, y0, w0);  // whole signal in one call
    for (std::size_t block : {std::size_t{1}, std::size_t{7}, std::size_t{256}}) {
        SCOPED_TRACE("block = " + std::to_string(block));
        std::vector<T> e, y, w;
        this->run_blocks(block, e, y, w);
        EXPECT_EQ(e, e0);
        EXPECT_EQ(y, y0);
        EXPECT_EQ(w, w0);
    }
}

TYPED_TEST(StreamingApi, StepMatchesProcess) {
    using T = typename TestFixture::Scalar;
    std::vector<T> e0, y0, w0;
    this->run_blocks(TestFixture::kN, e0, y0, w0);
    TypeParam f = Maker<TypeParam>::make();
    for (std::size_t i = 0; i < TestFixture::kN; ++i) {
        T y = T(0);
        const T e = f.step(this->sig_.d[i], this->sig_.x[i], &y);
        ASSERT_EQ(e, e0[i]) << "sample " << i;
        ASSERT_EQ(y, y0[i]) << "sample " << i;
    }
    EXPECT_EQ(std::vector<T>(f.weights(), f.weights() + f.length()), w0);
}

TYPED_TEST(StreamingApi, ResetRestoresInitialState) {
    using T = typename TestFixture::Scalar;
    const auto& s = this->sig_;
    TypeParam f = Maker<TypeParam>::make();
    std::vector<T> e1(TestFixture::kN), e2(TestFixture::kN);
    f.process(s.d.data(), s.x.data(), e1.data(), nullptr, TestFixture::kN);
    f.reset();
    EXPECT_EQ(f.samples_processed(), 0u);
    for (std::size_t k = 0; k < f.length(); ++k) EXPECT_EQ(f.weights()[k], T(0));
    f.process(s.d.data(), s.x.data(), e2.data(), nullptr, TestFixture::kN);
    EXPECT_EQ(e1, e2);
}

TYPED_TEST(StreamingApi, NullOutputGivesSameError) {
    using T = typename TestFixture::Scalar;
    std::vector<T> e0, y0, w0;
    this->run_blocks(TestFixture::kN, e0, y0, w0);
    TypeParam f = Maker<TypeParam>::make();
    std::vector<T> e(TestFixture::kN);
    f.process(this->sig_.d.data(), this->sig_.x.data(), e.data(), nullptr, TestFixture::kN);
    EXPECT_EQ(e, e0);
    EXPECT_EQ(this->sig_.d.front() - y0.front(), e0.front());  // e = d - y
}

TYPED_TEST(StreamingApi, InPlaceProcessing) {
    using T = typename TestFixture::Scalar;
    std::vector<T> e0, y0, w0;
    this->run_blocks(TestFixture::kN, e0, y0, w0);
    std::vector<T> buf_d = this->sig_.d, buf_x = this->sig_.x;
    TypeParam f = Maker<TypeParam>::make();
    // e overwrites d, y overwrites x
    f.process(buf_d.data(), buf_x.data(), buf_d.data(), buf_x.data(), TestFixture::kN);
    EXPECT_EQ(buf_d, e0);
    EXPECT_EQ(buf_x, y0);
}

TYPED_TEST(StreamingApi, WorksThroughBaseClassReference) {
    using T = typename TestFixture::Scalar;
    std::vector<T> e0, y0, w0;
    this->run_blocks(TestFixture::kN, e0, y0, w0);
    std::unique_ptr<anc::AdaptiveFilter<T>> f =
        std::make_unique<TypeParam>(Maker<TypeParam>::make());
    std::vector<T> e(TestFixture::kN);
    f->process(this->sig_.d.data(), this->sig_.x.data(), e.data(), nullptr, TestFixture::kN);
    EXPECT_EQ(e, e0);
    EXPECT_EQ(f->length(), 32u);
}

TYPED_TEST(StreamingApi, CountsSamplesAcrossCalls) {
    using T = typename TestFixture::Scalar;
    TypeParam f = Maker<TypeParam>::make();
    std::vector<T> e(TestFixture::kN);
    f.process(this->sig_.d.data(), this->sig_.x.data(), e.data(), nullptr, 300);
    f.process(this->sig_.d.data() + 300, this->sig_.x.data() + 300, e.data(), nullptr, 0);
    f.step(T(0), T(0));
    EXPECT_EQ(f.samples_processed(), 301u);
}

TYPED_TEST(StreamingApi, ConvergesAndStaysFinite) {
    using T = typename TestFixture::Scalar;
    std::vector<T> e, y, w;
    this->run_blocks(TestFixture::kN, e, y, w);
    for (T v : e) ASSERT_TRUE(std::isfinite(static_cast<double>(v)));
    // The plant is [0.8, -0.4, 0.2, -0.1, 0, ...]; first tap must be close.
    EXPECT_NEAR(static_cast<double>(w[0]), 0.8, 0.05);
}

// ---------------------------------------------------------------------------
// Independent naive implementation (plain shift register, no mirrored buffer)
// ---------------------------------------------------------------------------
template <typename T>
std::vector<T> naive(const Signals<T>& s, std::size_t L, bool normalized, T mu, T eps) {
    std::vector<T> w(L, T(0)), u(L, T(0)), e(s.d.size());
    for (std::size_t n = 0; n < s.d.size(); ++n) {
        for (std::size_t k = L - 1; k > 0; --k) u[k] = u[k - 1];
        u[0] = s.x[n];
        T y = T(0);
        for (std::size_t k = 0; k < L; ++k) y += w[k] * u[k];
        e[n] = s.d[n] - y;
        T g = mu * e[n];
        if (normalized) {
            T uu = T(0);
            for (std::size_t k = 0; k < L; ++k) uu += u[k] * u[k];
            g = mu * e[n] / (eps + uu);
        }
        for (std::size_t k = 0; k < L; ++k) w[k] += g * u[k];
    }
    return e;
}

TYPED_TEST(StreamingApi, MatchesNaiveShiftRegister) {
    using T = typename TestFixture::Scalar;
    std::vector<T> e0, y0, w0;
    this->run_blocks(TestFixture::kN, e0, y0, w0);
    const bool normalized = std::is_same<TypeParam, NLMS<T>>::value;
    const auto e = normalized ? naive<T>(this->sig_, 32, true, T(0.5), T(1e-8))
                              : naive<T>(this->sig_, 32, false, T(0.005), T(0));
    EXPECT_EQ(e, e0);  // same operations in the same order: bit-identical
}

// ---------------------------------------------------------------------------
// Constructor validation (same rules as the Python reference)
// ---------------------------------------------------------------------------
TEST(Construction, RejectsInvalidParameters) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(LMS<double>(0, 0.01), std::invalid_argument);
    EXPECT_THROW(LMS<double>(8, 0.0), std::invalid_argument);
    EXPECT_THROW(LMS<double>(8, -0.01), std::invalid_argument);
    EXPECT_THROW(LMS<double>(8, nan), std::invalid_argument);
    EXPECT_THROW(NLMS<double>(0, 0.5), std::invalid_argument);
    EXPECT_THROW(NLMS<double>(8, 0.0), std::invalid_argument);
    EXPECT_THROW(NLMS<double>(8, 0.5, 0.0), std::invalid_argument);
    EXPECT_THROW(NLMS<double>(8, 0.5, nan), std::invalid_argument);
    EXPECT_NO_THROW(LMS<float>(1, 0.01f));
    EXPECT_NO_THROW(NLMS<float>(1, 0.5f));
}

TEST(Construction, InitialState) {
    NLMS<double> f(16, 0.5);
    EXPECT_EQ(f.length(), 16u);
    EXPECT_EQ(f.samples_processed(), 0u);
    EXPECT_EQ(f.mu(), 0.5);
    EXPECT_EQ(f.eps(), 1e-8);
    for (std::size_t k = 0; k < f.length(); ++k) EXPECT_EQ(f.weights()[k], 0.0);
}

}  // namespace