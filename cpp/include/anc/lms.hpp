#pragma once

// LMS and NLMS (match python/src/anc/reference/lms.py).

#include <cstddef>

#include "anc/adaptive_filter.hpp"

namespace anc {

// Least mean squares: w <- w + mu * e * u.
// No default step size on purpose. Stability (white input) needs roughly
// 0 < mu < 2 / (L * var(x)).
template <typename T>
class LMS final : public detail::FilterImpl<LMS<T>, T> {
public:
    LMS(std::size_t n_taps, T mu) : detail::FilterImpl<LMS<T>, T>(n_taps), mu_(mu) {
        this->require(mu > T(0), "mu must be > 0");  // also rejects NaN
    }
    T mu() const noexcept { return mu_; }

private:
    friend class detail::FilterImpl<LMS<T>, T>;
    void update(T e) noexcept {
        const T g = mu_ * e;  // reference: w += (mu * e) * u
        const T* u = this->regressor();
        T* w = this->weights_data();
        const std::size_t L = this->length();
        for (std::size_t k = 0; k < L; ++k) w[k] += g * u[k];
    }
    void reset_state() noexcept {}

    T mu_;
};

// Normalized LMS: w <- w + mu / (eps + u.u) * e * u.
// mu is the normalized step size, stable for 0 < mu < 2; eps prevents
// division by zero during silence.
template <typename T>
class NLMS final : public detail::FilterImpl<NLMS<T>, T> {
public:
    NLMS(std::size_t n_taps, T mu, T eps = T(1e-8))
        : detail::FilterImpl<NLMS<T>, T>(n_taps), mu_(mu), eps_(eps) {
        this->require(mu > T(0), "mu must be > 0");
        this->require(eps > T(0), "eps must be > 0");
    }
    T mu() const noexcept { return mu_; }
    T eps() const noexcept { return eps_; }

private:
    friend class detail::FilterImpl<NLMS<T>, T>;
    void update(T e) noexcept {
        const T* u = this->regressor();
        T* w = this->weights_data();
        const std::size_t L = this->length();
        T uu = T(0);
        for (std::size_t k = 0; k < L; ++k) uu += u[k] * u[k];
        const T g = mu_ * e / (eps_ + uu);  // reference: (mu * e / norm) * u
        for (std::size_t k = 0; k < L; ++k) w[k] += g * u[k];
    }
    void reset_state() noexcept {}

    T mu_;
    T eps_;
};

// Compiled once in src/lms.cpp for float and double.
extern template class LMS<float>;
extern template class LMS<double>;
extern template class NLMS<float>;
extern template class NLMS<double>;

}  // namespace anc