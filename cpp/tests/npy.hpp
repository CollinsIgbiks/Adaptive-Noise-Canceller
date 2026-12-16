#pragma once

// Minimal reader for the golden vectors: .npy format v1.0, little-endian
// float64 ('<f8'), 1-D, C order. Anything else is rejected with an exception.
// Test-only code: it allocates and throws, unlike the library.

#include <string>
#include <vector>

namespace anc::test {

// Loads a 1-D '<f8' array. Throws std::runtime_error with the file name and
// the reason on any format problem (bad magic, version, dtype, order, shape,
// truncated or oversized data).
std::vector<double> load_npy(const std::string& path);

}  // namespace anc::test