#pragma once

// Exponentially weighted RLS (matches python/src/anc/reference/rls.py).
//
// Minimizes sum_i lam^(n-i) e(i)^2. Per sample (a-priori error e):
//     k = P u / (lam + u' P u)
//     w <- w + k e
//     P <- (P - k (P u)') / lam
//     P <- (P + P') / 2            (forced symmetry, decision log)
// P(0) = I / delta. The decision log sets delta = 0.01 * var(x); the default
// 0.01 assumes a unit-power reference. Effective memory ~ 1 / (1 - lam).
//
// Wind-up: without excitation in some direction (silence, pure tones), P grows
// there as lam^-n until rounding destroys it. With regularize = true each update
// also adds c = (1 - lam) * delta * L to one diagonal element of the correlation
// matrix inv(P), cycling through the taps (m = n mod L):
//     P <- P - c / (1 + c P[m][m]) * P[:,m] P[:,m]'
// This keeps about delta on the whole diagonal, so P stays near or below its
// initial size I / delta. The fixed point of the weights does not change: the
// term only enters P, it does not pull the weights toward zero.
//
// Supported: RLS<double>. RLS<float> is EXPERIMENTAL: conventional RLS can
// lose positive definiteness of P in single precision over long runs.
//
// Cost: O(L^2) per sample, higher with regularize. Memory: L*L + 2L values
// (allocated in the constructor).

#include <cstddef>
#include <vector>

#include "anc/adaptive_filter.hpp"

namespace anc {

template <typename T>
class RLS final : public detail::FilterImpl<RLS<T>, T> {
public:
    explicit RLS(std::size_t n_taps, T lam = T(0.999), T delta = T(0.01),
                 bool regularize = false)
        : detail::FilterImpl<RLS<T>, T>(n_taps),
          lam_(lam),
          delta_(delta),
          regularize_(regularize),
          reg_((T(1) - lam) * delta * static_cast<T>(n_taps)),
          P_(n_taps * n_taps, T(0)),
          Pu_(n_taps, T(0)),
          k_(n_taps, T(0)) {
        this->require(lam > T(0) && lam <= T(1), "lam must be in (0, 1]");  // rejects NaN
        this->require(delta > T(0), "delta must be > 0");
        reset_state();
    }

    T lam() const noexcept { return lam_; }
    T delta() const noexcept { return delta_; }
    bool regularize() const noexcept { return regularize_; }

    // Inverse correlation estimate P, row-major L x L (symmetric).
    const T* inverse_correlation() const noexcept { return P_.data(); }

private:
    friend class detail::FilterImpl<RLS<T>, T>;

    void update(T e) noexcept {
        const std::size_t L = this->length();
        const T* u = this->regressor();
        T* w = this->weights_data();
        T* P = P_.data();
        T* Pu = Pu_.data();
        T* k = k_.data();

        // P is exactly symmetric, so every loop below can walk along rows. That
        // is contiguous memory, which the compiler can vectorize.

        // Pu = P u, summed row by row (same additions in the same order as the
        // dot products P[i] . u).
        for (std::size_t i = 0; i < L; ++i) Pu[i] = T(0);
        for (std::size_t j = 0; j < L; ++j) {
            const T* row = P + j * L;
            const T uj = u[j];
            for (std::size_t i = 0; i < L; ++i) Pu[i] += row[i] * uj;
        }
        // k = Pu / (lam + u' Pu)
        T uPu = T(0);
        for (std::size_t i = 0; i < L; ++i) uPu += u[i] * Pu[i];
        const T denom = lam_ + uPu;
        for (std::size_t i = 0; i < L; ++i) k[i] = Pu[i] / denom;
        // w += k e
        for (std::size_t i = 0; i < L; ++i) w[i] += k[i] * e;
        // P = (P - k Pu') / lam, then P = (P + P') / 2, in one pass. Elements
        // (i, j) and (j, i) get the same two terms a and b, swapped, so the
        // result is exactly symmetric and equal to the reference's operations.
        for (std::size_t i = 0; i < L; ++i) {
            T* Pi = P + i * L;
            const T ki = k[i];
            const T Pui = Pu[i];
            for (std::size_t j = 0; j < L; ++j) {
                const T a = (Pi[j] - ki * Pu[j]) / lam_;
                const T b = (Pi[j] - k[j] * Pui) / lam_;
                Pi[j] = T(0.5) * (a + b);
            }
        }
        if (regularize_) add_regularization();
    }

    // Rank-one update for inv(P) += reg_ * (unit vector m)(unit vector m)'.
    void add_regularization() noexcept {
        const std::size_t L = this->length();
        const std::size_t m = static_cast<std::size_t>(this->samples_processed() % L);
        T* P = P_.data();
        T* q = Pu_.data();  // Pu is no longer needed for this sample
        for (std::size_t i = 0; i < L; ++i) q[i] = P[m * L + i];
        const T g = reg_ / (T(1) + reg_ * q[m]);
        for (std::size_t i = 0; i < L; ++i) {
            T* Pi = P + i * L;
            const T qi = q[i];
            for (std::size_t j = 0; j < L; ++j) Pi[j] -= g * (qi * q[j]);
        }
    }

    void reset_state() noexcept {
        const std::size_t L = this->length();
        for (auto& v : P_) v = T(0);
        const T diag = T(1) / delta_;
        for (std::size_t i = 0; i < L; ++i) P_[i * L + i] = diag;
        for (auto& v : Pu_) v = T(0);
        for (auto& v : k_) v = T(0);
    }

    T lam_;
    T delta_;
    bool regularize_;
    T reg_;  // energy added to one tap per sample
    std::vector<T> P_;
    std::vector<T> Pu_;
    std::vector<T> k_;
};

extern template class RLS<float>;
extern template class RLS<double>;

}  // namespace anc