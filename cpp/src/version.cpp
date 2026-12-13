#include "anc/version.hpp"

namespace anc {

// ANC_VERSION_STRING comes from project(VERSION ...) in cpp/CMakeLists.txt.
const char* version() noexcept { return ANC_VERSION_STRING; }

}  // namespace anc