#pragma once

// Filter list shared by the typed test suites (API tests, allocation tests).

#include <string>
#include <type_traits>

#include <gtest/gtest.h>

#include "anc/lms.hpp"
#include "anc/rls.hpp"

namespace anc::test {

// A filter of each type with the golden parameters (L = 32).
template <typename F> struct Maker;
template <typename T> struct Maker<anc::LMS<T>> {
    static anc::LMS<T> make() { return anc::LMS<T>(32, T(0.005)); }
};
template <typename T> struct Maker<anc::NLMS<T>> {
    static anc::NLMS<T> make() { return anc::NLMS<T>(32, T(0.5), T(1e-8)); }
};
template <typename T> struct Maker<anc::RLS<T>> {
    static anc::RLS<T> make() { return anc::RLS<T>(32, T(0.999), T(0.01)); }
};

using AllFilterTypes =
    ::testing::Types<anc::LMS<double>, anc::NLMS<double>, anc::RLS<double>,
                     anc::LMS<float>, anc::NLMS<float>, anc::RLS<float>>;

// Readable test names, e.g. StreamingApi/RLS_float.
struct FilterName {
    template <typename F>
    static std::string GetName(int) {
        using T = typename F::value_type;
        const std::string algo = std::is_same<F, anc::LMS<T>>::value    ? "LMS"
                                 : std::is_same<F, anc::NLMS<T>>::value ? "NLMS"
                                                                        : "RLS";
        return algo + (std::is_same<T, float>::value ? "_float" : "_double");
    }
};

}  // namespace anc::test