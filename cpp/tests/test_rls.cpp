// RLS-specific tests. Golden vectors and the streaming API are covered for
// all filters in test_filters.cpp.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "anc/rls.hpp"

namespace {

using anc::RLS;

struct Data {
    std::vector<double> d, x;
};

// White reference, d = short FIR of x plus noise.
Data make_data(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> g(0.0, 1.0);
    const double h[5] = {0.9, -0.5, 0.3, 0.2, -0.1};
    Data s{std::vector<double>(n), std::vector<double>(n)};
    for (auto& v : s.x) v = g(rng);
    for (std::size_t i = 0; i < n; ++i) {
        double acc = 0.05 * g(rng);
        for (std::size_t k = 0; k < 5 && k <= i; ++k) acc += h[k] * s.x[i - k];
        s.d[i] = acc;
    }
    return s;
}

// ---------------------------------------------------------------------------
// Independent naive RLS: plain shift register, full matrix update followed by
// a separate symmetrization pass, exactly as written in the reference.
// ---------------------------------------------------------------------------
template <typename T>
std::vector<T> naive_rls(const std::vector<T>& d, const std::vector<T>& x, std::size_t L, T lam,
                         T delta, std::vector<T>& w_out, bool regularize = false) {
    std::vector<T> w(L, T(0)), u(L, T(0)), P(L * L, T(0)), Pu(L), k(L), Pn(L * L), e(d.size());
    for (std::size_t i = 0; i < L; ++i) P[i * L + i] = T(1) / delta;
    for (std::size_t n = 0; n < d.size(); ++n) {
        for (std::size_t j = L - 1; j > 0; --j) u[j] = u[j - 1];
        u[0] = x[n];
        T y = T(0);
        for (std::size_t j = 0; j < L; ++j) y += w[j] * u[j];
        e[n] = d[n] - y;
        for (std::size_t i = 0; i < L; ++i) {
            T acc = T(0);
            for (std::size_t j = 0; j < L; ++j) acc += P[i * L + j] * u[j];
            Pu[i] = acc;
        }
        T uPu = T(0);
        for (std::size_t i = 0; i < L; ++i) uPu += u[i] * Pu[i];
        const T denom = lam + uPu;
        for (std::size_t i = 0; i < L; ++i) k[i] = Pu[i] / denom;
        for (std::size_t i = 0; i < L; ++i) w[i] += k[i] * e[n];
        for (std::size_t i = 0; i < L; ++i)
            for (std::size_t j = 0; j < L; ++j) Pn[i * L + j] = (P[i * L + j] - k[i] * Pu[j]) / lam;
        for (std::size_t i = 0; i < L; ++i)
            for (std::size_t j = 0; j < L; ++j)
                P[i * L + j] = T(0.5) * (Pn[i * L + j] + Pn[j * L + i]);
        if (regularize) {
            const T c = (T(1) - lam) * delta * static_cast<T>(L);
            const std::size_t m = n % L;
            Pn = P;
            for (std::size_t i = 0; i < L; ++i)
                for (std::size_t j = 0; j < L; ++j)
                    P[i * L + j] -= c / (T(1) + c * Pn[m * L + m]) * (Pn[i * L + m] * Pn[j * L + m]);
        }
    }
    w_out = w;
    return e;
}

template <typename T>
void check_against_naive(bool regularize) {
    const Data s = make_data(600, 7);
    std::vector<T> d(s.d.size()), x(s.x.size());
    for (std::size_t i = 0; i < d.size(); ++i) {
        d[i] = static_cast<T>(s.d[i]);
        x[i] = static_cast<T>(s.x[i]);
    }
    std::vector<T> w_ref;
    const auto e_ref = naive_rls<T>(d, x, 16, T(0.995), T(0.1), w_ref, regularize);

    RLS<T> f(16, T(0.995), T(0.1), regularize);
    std::vector<T> e(d.size());
    f.process(d.data(), x.data(), e.data(), nullptr, d.size());
    EXPECT_EQ(e, e_ref);  // fused upper-triangle update does the same operations
    EXPECT_EQ(std::vector<T>(f.weights(), f.weights() + f.length()), w_ref);
}

TEST(RLS, MatchesNaiveImplementationDouble) { check_against_naive<double>(false); }
TEST(RLS, MatchesNaiveImplementationFloat) { check_against_naive<float>(false); }
TEST(RLS, RegularizedMatchesNaiveImplementationDouble) { check_against_naive<double>(true); }
TEST(RLS, RegularizedMatchesNaiveImplementationFloat) { check_against_naive<float>(true); }

// ---------------------------------------------------------------------------
// Exact batch solution: after n samples the RLS weights solve
//   (lam^n delta I + sum_i lam^(n-1-i) u_i u_i') w = sum_i lam^(n-1-i) u_i d_i
// (weighted, regularized least squares; P(0) = I / delta).
// ---------------------------------------------------------------------------
std::vector<double> solve(std::vector<double> A, std::vector<double> b, std::size_t L) {
    for (std::size_t c = 0; c < L; ++c) {  // Gaussian elimination, partial pivoting
        std::size_t piv = c;
        for (std::size_t r = c + 1; r < L; ++r)
            if (std::abs(A[r * L + c]) > std::abs(A[piv * L + c])) piv = r;
        for (std::size_t j = 0; j < L; ++j) std::swap(A[c * L + j], A[piv * L + j]);
        std::swap(b[c], b[piv]);
        for (std::size_t r = c + 1; r < L; ++r) {
            const double f = A[r * L + c] / A[c * L + c];
            for (std::size_t j = c; j < L; ++j) A[r * L + j] -= f * A[c * L + j];
            b[r] -= f * b[c];
        }
    }
    std::vector<double> w(L);
    for (std::size_t c = L; c-- > 0;) {
        double acc = b[c];
        for (std::size_t j = c + 1; j < L; ++j) acc -= A[c * L + j] * w[j];
        w[c] = acc / A[c * L + c];
    }
    return w;
}

TEST(RLS, MatchesBatchWeightedLeastSquares) {
    const std::size_t L = 8, N = 400;
    const double lam = 0.99, delta = 0.5;
    const Data s = make_data(N, 11);

    std::vector<double> R(L * L, 0.0), r(L, 0.0), u(L, 0.0);
    for (std::size_t n = 0; n < N; ++n) {
        for (std::size_t j = L - 1; j > 0; --j) u[j] = u[j - 1];
        u[0] = s.x[n];
        const double wgt = std::pow(lam, static_cast<double>(N - 1 - n));
        for (std::size_t i = 0; i < L; ++i) {
            r[i] += wgt * u[i] * s.d[n];
            for (std::size_t j = 0; j < L; ++j) R[i * L + j] += wgt * u[i] * u[j];
        }
    }
    const double reg = std::pow(lam, static_cast<double>(N)) * delta;
    for (std::size_t i = 0; i < L; ++i) R[i * L + i] += reg;
    const auto w_batch = solve(R, r, L);

    RLS<double> f(L, lam, delta);
    std::vector<double> e(N);
    f.process(s.d.data(), s.x.data(), e.data(), nullptr, N);

    double max_w = 0.0, max_err = 0.0;
    for (std::size_t i = 0; i < L; ++i) {
        max_w = std::max(max_w, std::abs(w_batch[i]));
        max_err = std::max(max_err, std::abs(f.weights()[i] - w_batch[i]));
    }
    EXPECT_LE(max_err, 1e-9 * max_w) << "max |w_rls - w_batch| = " << max_err;
}

// ---------------------------------------------------------------------------
// P: initial value, exact symmetry, reset
// ---------------------------------------------------------------------------
TEST(RLS, InitialInverseCorrelationIsIdentityOverDelta) {
    RLS<double> f(4, 0.999, 0.25);
    const double* P = f.inverse_correlation();
    for (std::size_t i = 0; i < 4; ++i)
        for (std::size_t j = 0; j < 4; ++j) EXPECT_EQ(P[i * 4 + j], i == j ? 4.0 : 0.0);
}

TEST(RLS, InverseCorrelationStaysExactlySymmetric) {
    const Data s = make_data(500, 3);
    RLS<double> f(16, 0.999, 0.01);
    std::vector<double> e(s.d.size());
    f.process(s.d.data(), s.x.data(), e.data(), nullptr, s.d.size());
    const double* P = f.inverse_correlation();
    for (std::size_t i = 0; i < 16; ++i)
        for (std::size_t j = 0; j < 16; ++j) ASSERT_EQ(P[i * 16 + j], P[j * 16 + i]);
}

TEST(RLS, ResetRestoresInverseCorrelation) {
    const Data s = make_data(200, 5);
    RLS<double> f(8, 0.99, 0.5);
    std::vector<double> e(s.d.size());
    f.process(s.d.data(), s.x.data(), e.data(), nullptr, s.d.size());
    f.reset();
    const double* P = f.inverse_correlation();
    for (std::size_t i = 0; i < 8; ++i)
        for (std::size_t j = 0; j < 8; ++j) EXPECT_EQ(P[i * 8 + j], i == j ? 2.0 : 0.0);
}

// ---------------------------------------------------------------------------
// Constructor validation (same rules as the Python reference)
// ---------------------------------------------------------------------------
TEST(RLS, RejectsInvalidParameters) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(RLS<double>(0), std::invalid_argument);
    EXPECT_THROW(RLS<double>(8, 0.0), std::invalid_argument);
    EXPECT_THROW(RLS<double>(8, -0.5), std::invalid_argument);
    EXPECT_THROW(RLS<double>(8, 1.0001), std::invalid_argument);
    EXPECT_THROW(RLS<double>(8, nan), std::invalid_argument);
    EXPECT_THROW(RLS<double>(8, 0.999, 0.0), std::invalid_argument);
    EXPECT_THROW(RLS<double>(8, 0.999, -1.0), std::invalid_argument);
    EXPECT_THROW(RLS<double>(8, 0.999, nan), std::invalid_argument);
    EXPECT_NO_THROW(RLS<double>(8, 1.0));  // lam = 1 (infinite memory) is allowed
    EXPECT_NO_THROW(RLS<float>(1));
}

TEST(RLS, DefaultsAndAccessors) {
    RLS<double> f(32);
    EXPECT_EQ(f.length(), 32u);
    EXPECT_EQ(f.lam(), 0.999);
    EXPECT_EQ(f.delta(), 0.01);
    EXPECT_FALSE(f.regularize());
    EXPECT_TRUE(RLS<double>(32, 0.999, 0.01, true).regularize());
    EXPECT_EQ(f.samples_processed(), 0u);
}

}  // namespace