#pragma once

// Helpers for tests that use the golden vectors in tests/data/golden/.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "golden_params.hpp"  // generated from manifest.json at configure time
#include "npy.hpp"

namespace anc::golden {

// float64 tolerance, from the decision log and manifest.json "tolerance":
// max |out_cpp - out_np| <= kRelTolFloat64 * max|d|, at every sample.
// Hardcoded on purpose (the manifest states it only as text).
// Final weights use the same relative tolerance, scaled by max|w_np|.
inline constexpr double kRelTolFloat64 = 1e-9;

// Loads a golden file by its name in the manifest.
inline std::vector<double> load(const std::string& file) {
    return anc::test::load_npy(std::string(kDir) + "/" + file);
}

inline const Signal& signal_named(const char* name) {
    for (const auto& s : kSignals)
        if (std::strcmp(name, s.name) == 0) return s;
    throw std::invalid_argument(std::string("unknown golden signal: ") + name);
}

inline double max_abs(const std::vector<double>& v) {
    double m = 0.0;
    for (double a : v) m = std::max(m, std::abs(a));
    return m;
}

inline double max_abs_diff(const std::vector<double>& a, const double* b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
    return m;
}

// Result of running a float64 filter on one golden case.
struct Comparison {
    double err_e, err_y, err_w;  // max absolute differences to the reference
    double max_d, max_w;         // scales for the relative tolerance
    bool e_ok() const { return err_e <= kRelTolFloat64 * max_d; }
    bool y_ok() const { return err_y <= kRelTolFloat64 * max_d; }
    bool w_ok() const { return err_w <= kRelTolFloat64 * max_w; }
};

// Runs a freshly constructed filter over the case's whole signal in one call.
template <typename Filter>
Comparison compare_case(Filter& f, const Case& c) {
    const Signal& s = signal_named(c.signal);
    const auto d = load(s.d), x = load(s.x);
    const auto e_ref = load(c.e), y_ref = load(c.y), w_ref = load(c.w_final);
    if (f.length() != w_ref.size()) throw std::invalid_argument("filter length != golden weights");
    std::vector<double> e(d.size()), y(d.size());
    f.process(d.data(), x.data(), e.data(), y.data(), d.size());
    return {max_abs_diff(e_ref, e.data()), max_abs_diff(y_ref, y.data()),
            max_abs_diff(w_ref, f.weights()), max_abs(d), max_abs(w_ref)};
}

}  // namespace anc::golden