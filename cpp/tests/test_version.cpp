#include <gtest/gtest.h>

#include "anc/version.hpp"

// Placeholder test: proves the library builds, links and runs under CTest.
TEST(Version, MatchesProjectVersion) {
    EXPECT_STREQ(anc::version(), ANC_EXPECTED_VERSION);
}