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
// Supported: RLS<double>. RLS<float> is EXPERIMENTAL: conventional RLS can
// lose positive definiteness of P in single precision over long runs.
//
// Cost: O(L^2) per sample; memory: L*L + 2L values (allocated in the constructor).

#include <cstddef>
#include <vector>

#include "anc/adaptive_filter.hpp"

namespace anc {

template <typename T>
class RLS final : public detail::FilterImpl<RLS<T>, T> {
public:
    explicit RLS(std::size_t n_taps, T lam = T(0.999), T delta = T(0.01))
        : detail::FilterImpl<RLS<T>, T>(n_taps),
          lam_(lam),
          delta_(delta),
          P_(n_taps * n_taps, T(0)),
          Pu_(n_taps, T(0)),
          k_(n_taps, T(0)) {
        this->require(lam > T(0) && lam <= T(1), "lam must be in (0, 1]");  // rejects NaN
        this->require(delta > T(0), "delta must be > 0");
        reset_state();
    }

    T lam() const noexcept { return lam_; }
    T delta() const noexcept { return delta_; }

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

        // Pu = P u
        for (std::size_t i = 0; i < L; ++i) {
            const T* row = P + i * L;
            T acc = T(0);
            for (std::size_t j = 0; j < L; ++j) acc += row[j] * u[j];
            Pu[i] = acc;
        }
        // k = Pu / (lam + u' Pu)
        T uPu = T(0);
        for (std::size_t i = 0; i < L; ++i) uPu += u[i] * Pu[i];
        const T denom = lam_ + uPu;
        for (std::size_t i = 0; i < L; ++i) k[i] = Pu[i] / denom;
        // w += k e
        for (std::size_t i = 0; i < L; ++i) w[i] += k[i] * e;
        // P = (P - k Pu') / lam, then P = (P + P') / 2. Fused over the upper
        // triangle: each element gets exactly the reference's operations.
        for (std::size_t i = 0; i < L; ++i) {
            T* Pi = P + i * L;
            Pi[i] = (Pi[i] - k[i] * Pu[i]) / lam_;  // diagonal: 0.5 * (a + a) == a
            for (std::size_t j = i + 1; j < L; ++j) {
                T* Pj = P + j * L;
                const T a = (Pi[j] - k[i] * Pu[j]) / lam_;
                const T b = (Pj[i] - k[j] * Pu[i]) / lam_;
                const T s = T(0.5) * (a + b);
                Pi[j] = s;
                Pj[i] = s;
            }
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
    std::vector<T> P_;
    std::vector<T> Pu_;
    std::vector<T> k_;
};

extern template class RLS<float>;
extern template class RLS<double>;

}  // namespace anc