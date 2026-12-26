// Python bindings for the C++ core: module anc._core.
//
// Kept thin on purpose. Array conversion, weight history and the public class
// names live in python/src/anc/cpp.py; use that module, not this one.

#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "anc/lms.hpp"
#include "anc/rls.hpp"
#include "anc/version.hpp"

namespace py = pybind11;

namespace {

// C-contiguous array of exactly T. Together with py::arg().noconvert() a wrong
// dtype or layout raises TypeError instead of making a hidden copy.
template <typename T>
using Array = py::array_t<T, py::array::c_style>;

template <typename T>
py::array_t<T> copy_vector(const T* data, std::size_t n) {
    return py::array_t<T>(static_cast<py::ssize_t>(n), data);  // no base: copies
}

template <typename Filter>
void process_into(Filter& f, const Array<typename Filter::value_type>& d,
                  const Array<typename Filter::value_type>& x,
                  Array<typename Filter::value_type>& e,
                  Array<typename Filter::value_type>& y) {
    if (d.ndim() != 1 || x.ndim() != 1 || e.ndim() != 1 || y.ndim() != 1) {
        throw std::invalid_argument("d, x, e and y must be 1-D arrays");
    }
    const py::ssize_t n = d.shape(0);
    if (x.shape(0) != n || e.shape(0) != n || y.shape(0) != n) {
        throw std::invalid_argument("d, x, e and y must have the same length");
    }
    // Take every pointer while the GIL is held; mutable_data() also throws if
    // the array is read-only.
    const auto* dp = d.data();
    const auto* xp = x.data();
    auto* ep = e.mutable_data();
    auto* yp = y.mutable_data();

    py::gil_scoped_release release;
    f.process(dp, xp, ep, yp, static_cast<std::size_t>(n));
}

// Members shared by all filters.
template <typename Filter>
void bind_common(py::class_<Filter>& c) {
    using T = typename Filter::value_type;
    c.def("process_into", &process_into<Filter>, py::arg("d").noconvert(),
          py::arg("x").noconvert(), py::arg("e").noconvert(), py::arg("y").noconvert())
        .def("step",
             [](Filter& f, T d, T x) {
                 T y = T(0);
                 const T e = f.step(d, x, &y);
                 return py::make_tuple(e, y);
             },
             py::arg("d"), py::arg("x"))
        .def("reset", &Filter::reset)
        .def("weights", [](const Filter& f) { return copy_vector(f.weights(), f.length()); })
        .def("samples_processed", [](const Filter& f) { return f.samples_processed(); });
}

template <typename T>
void bind_filters(py::module_& m, const std::string& suffix) {
    using LMS = anc::LMS<T>;
    using NLMS = anc::NLMS<T>;
    using RLS = anc::RLS<T>;

    py::class_<LMS> lms(m, ("LMS_" + suffix).c_str());
    lms.def(py::init<std::size_t, T>(), py::arg("n_taps"), py::arg("mu"));
    bind_common(lms);

    py::class_<NLMS> nlms(m, ("NLMS_" + suffix).c_str());
    nlms.def(py::init<std::size_t, T, T>(), py::arg("n_taps"), py::arg("mu"), py::arg("eps"));
    bind_common(nlms);

    py::class_<RLS> rls(m, ("RLS_" + suffix).c_str());
    rls.def(py::init<std::size_t, T, T, bool>(), py::arg("n_taps"), py::arg("lam"),
    py::arg("delta"), py::arg("regularize"));
    bind_common(rls);
    rls.def("inverse_correlation", [](const RLS& f) {
        const auto n = static_cast<py::ssize_t>(f.length());
        return py::array_t<T>({n, n}, f.inverse_correlation());  // no base: copies
    });
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "C++ core of the adaptive noise canceller (private; use anc.cpp)";
    m.def("version", &anc::version, "Version of the C++ library");
    bind_filters<float>(m, "float32");
    bind_filters<double>(m, "float64");
}