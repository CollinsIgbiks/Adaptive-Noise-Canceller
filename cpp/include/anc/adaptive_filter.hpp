#pragma once

// Streaming adaptive-filter interface shared by all algorithms.
//
// Conventions (Milestone 1 decision log; identical to the NumPy reference):
//   * Arguments: primary d first, reference x second.
//   * Regressor newest-first: u = [x[n], x[n-1], ..., x[n-L+1]], zeros before
//     the start of the signal.
//   * A-priori error: y = w.u with the weights before the update, e = d - y,
//     then the weights are updated.
//   * State (weights, regressor, algorithm state, sample counter) persists
//     across process() calls; reset() restores the initial state.
//
// Real-time safety: all memory is allocated in the constructor. step(),
// process() and reset() never allocate, lock, throw or do I/O.

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace anc {

template <typename T>
class AdaptiveFilter {
public:
    using value_type = T;

    virtual ~AdaptiveFilter() = default;

    // Processes n samples. e[n] = d[n] - y[n] is the cleaned signal; y may be
    // nullptr when the filter output is not needed. In-place use is allowed:
    // e may point to d, and y may point to x.
    virtual void process(const T* d, const T* x, T* e, T* y, std::size_t n) noexcept = 0;

    // Processes one sample and returns e. Writes the filter output to *y if
    // y is not nullptr. Same arithmetic as process().
    virtual T step(T d, T x, T* y = nullptr) noexcept = 0;

    // Zero weights, cleared regressor, algorithm state and sample counter reset.
    virtual void reset() noexcept = 0;

    // Current weights, newest-tap first (length() values). Valid until the
    // filter is destroyed; contents change with every processed sample.
    const T* weights() const noexcept { return w_.data(); }
    std::size_t length() const noexcept { return n_taps_; }
    std::uint64_t samples_processed() const noexcept { return n_; }

protected:
    explicit AdaptiveFilter(std::size_t n_taps)
        : n_taps_(checked_taps(n_taps)), w_(n_taps_, T(0)), buf_(2 * n_taps_, T(0)) {}

    // Copying is for concrete filters only (prevents slicing through the base).
    AdaptiveFilter(const AdaptiveFilter&) = default;
    AdaptiveFilter& operator=(const AdaptiveFilter&) = default;

    // --- Regressor: "mirrored" circular buffer of size 2L ------------------
    // Each sample is written at pos_ and pos_ + L, so the newest-first window
    // u = buf_[pos_ .. pos_ + L - 1] is always contiguous (no modulo in loops).
    void push_reference(T x) noexcept {
        pos_ = (pos_ == 0) ? n_taps_ - 1 : pos_ - 1;
        buf_[pos_] = x;
        buf_[pos_ + n_taps_] = x;
    }
    const T* regressor() const noexcept { return buf_.data() + pos_; }

    T* weights_data() noexcept { return w_.data(); }

    // Base part of reset(); derived classes also reset their own state.
    void reset_base() noexcept {
        for (auto& v : w_) v = T(0);
        for (auto& v : buf_) v = T(0);
        pos_ = 0;
        n_ = 0;
    }
    void count_sample() noexcept { ++n_; }

    static void require(bool ok, const std::string& what) {
        if (!ok) throw std::invalid_argument(what);
    }

private:
    static std::size_t checked_taps(std::size_t n_taps) {
        require(n_taps >= 1, "n_taps must be a positive integer");
        return n_taps;
    }

    std::size_t n_taps_;
    std::vector<T> w_;
    std::vector<T> buf_;
    std::size_t pos_ = 0;
    std::uint64_t n_ = 0;
};

namespace detail {

// Shared step/process loop. Derived supplies `void update(T e) noexcept`
// (reads regressor(), writes weights_data()) and `void reset_state() noexcept`.
// The loop calls update() directly, so it is inlined: one virtual call per
// block, none per sample.
template <typename Derived, typename T>
class FilterImpl : public AdaptiveFilter<T> {
public:
    void process(const T* d, const T* x, T* e, T* y, std::size_t n) noexcept final {
        for (std::size_t i = 0; i < n; ++i) {
            const T dn = d[i];  // read inputs before writing (in-place safe)
            const T xn = x[i];
            T yn = T(0);
            e[i] = do_step(dn, xn, yn);
            if (y) y[i] = yn;
        }
    }

    T step(T d, T x, T* y = nullptr) noexcept final {
        T yn = T(0);
        const T en = do_step(d, x, yn);
        if (y) *y = yn;
        return en;
    }

    void reset() noexcept final {
        this->reset_base();
        static_cast<Derived*>(this)->reset_state();
    }

protected:
    using AdaptiveFilter<T>::AdaptiveFilter;

private:
    T do_step(T d, T x, T& y) noexcept {
        this->push_reference(x);
        const T* u = this->regressor();
        const T* w = this->weights();
        const std::size_t L = this->length();
        T acc = T(0);
        for (std::size_t k = 0; k < L; ++k) acc += w[k] * u[k];
        y = acc;
        const T e = d - y;
        static_cast<Derived*>(this)->update(e);
        this->count_sample();
        return e;
    }
};

}  // namespace detail
}  // namespace anc