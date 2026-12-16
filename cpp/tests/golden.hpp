#pragma once

// Helpers for tests that use the golden vectors in tests/data/golden/.

#include <string>
#include <vector>

#include "golden_params.hpp"  // generated from manifest.json at configure time
#include "npy.hpp"

namespace anc::golden {

// float64 tolerance, from the decision log and manifest.json "tolerance":
// max |out_cpp - out_np| <= kRelTolFloat64 * max|d|, at every sample.
// Hardcoded on purpose (the manifest states it only as text).
inline constexpr double kRelTolFloat64 = 1e-9;

// Loads a golden file by its name in the manifest.
inline std::vector<double> load(const std::string& file) {
    return anc::test::load_npy(std::string(kDir) + "/" + file);
}

}  // namespace anc::golden