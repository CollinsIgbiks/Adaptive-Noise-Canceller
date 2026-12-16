// Tests for the .npy reader and the generated golden parameters.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "golden.hpp"

namespace {

namespace fs = std::filesystem;
using anc::test::load_npy;

// Writes an .npy file with the given header dict and payload, padded the way
// NumPy pads it (preamble + header a multiple of 64 bytes, ending in '\n').
void write_npy(const fs::path& path, std::string dict, const std::vector<unsigned char>& payload,
               unsigned char major = 1, unsigned char minor = 0) {
    std::size_t total = 10 + dict.size() + 1;
    dict.append((64 - total % 64) % 64, ' ');
    dict.push_back('\n');
    const std::size_t len = dict.size();
    std::ofstream out(path, std::ios::binary);
    const unsigned char pre[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', major, minor,
                                   static_cast<unsigned char>(len & 0xFF),
                                   static_cast<unsigned char>(len >> 8)};
    out.write(reinterpret_cast<const char*>(pre), 10);
    out.write(dict.data(), static_cast<std::streamsize>(dict.size()));
    out.write(reinterpret_cast<const char*>(payload.data()),
              static_cast<std::streamsize>(payload.size()));
}

std::vector<unsigned char> le_doubles(const std::vector<double>& values) {
    std::vector<unsigned char> bytes;
    for (double v : values) {
        std::uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof v);
        for (int b = 0; b < 8; ++b) bytes.push_back(static_cast<unsigned char>(bits >> (8 * b)));
    }
    return bytes;
}

std::string dict(const std::string& descr, const std::string& order, const std::string& shape) {
    return "{'descr': '" + descr + "', 'fortran_order': " + order + ", 'shape': " + shape + ", }";
}

class NpyFile : public ::testing::Test {
protected:
    fs::path path_ = fs::temp_directory_path() /
                     ("anc_npy_" + std::string(::testing::UnitTest::GetInstance()
                                                   ->current_test_info()->name()) + ".npy");
    void TearDown() override { std::error_code ec; fs::remove(path_, ec); }
    std::string p() const { return path_.string(); }
};

// ---------------------------------------------------------------------------
// Reader: valid files
// ---------------------------------------------------------------------------
TEST_F(NpyFile, ReadsValuesExactly) {
    const std::vector<double> v = {0.0, -1.5, 1e-300, 3.141592653589793, -0.0, 1e300};
    write_npy(path_, dict("<f8", "False", "(6,)"), le_doubles(v));
    const auto got = load_npy(p());
    ASSERT_EQ(got.size(), v.size());
    for (std::size_t i = 0; i < v.size(); ++i) EXPECT_EQ(got[i], v[i]) << "index " << i;
    EXPECT_TRUE(std::signbit(got[4]));
}

TEST_F(NpyFile, ReadsEmptyArray) {
    write_npy(path_, dict("<f8", "False", "(0,)"), {});
    EXPECT_TRUE(load_npy(p()).empty());
}

// ---------------------------------------------------------------------------
// Reader: everything outside the golden format is rejected
// ---------------------------------------------------------------------------
TEST_F(NpyFile, RejectsMissingFile) {
    EXPECT_THROW(load_npy(p()), std::runtime_error);
}

TEST_F(NpyFile, RejectsBadMagic) {
    std::ofstream(path_, std::ios::binary) << "NOT AN NPY FILE AT ALL";
    EXPECT_THROW(load_npy(p()), std::runtime_error);
}

TEST_F(NpyFile, RejectsVersion2) {
    write_npy(path_, dict("<f8", "False", "(1,)"), le_doubles({1.0}), 2, 0);
    EXPECT_THROW(load_npy(p()), std::runtime_error);
}

TEST_F(NpyFile, RejectsFloat32) {
    write_npy(path_, dict("<f4", "False", "(2,)"), le_doubles({1.0}));
    EXPECT_THROW(load_npy(p()), std::runtime_error);
}

TEST_F(NpyFile, RejectsBigEndian) {
    write_npy(path_, dict(">f8", "False", "(1,)"), le_doubles({1.0}));
    EXPECT_THROW(load_npy(p()), std::runtime_error);
}

TEST_F(NpyFile, RejectsFortranOrder) {
    write_npy(path_, dict("<f8", "True", "(1,)"), le_doubles({1.0}));
    EXPECT_THROW(load_npy(p()), std::runtime_error);
}

TEST_F(NpyFile, Rejects2D) {
    write_npy(path_, dict("<f8", "False", "(2, 2)"), le_doubles({1, 2, 3, 4}));
    EXPECT_THROW(load_npy(p()), std::runtime_error);
}

TEST_F(NpyFile, RejectsScalarShape) {
    write_npy(path_, dict("<f8", "False", "()"), le_doubles({1.0}));
    EXPECT_THROW(load_npy(p()), std::runtime_error);
}

TEST_F(NpyFile, RejectsTruncatedData) {
    auto bytes = le_doubles({1.0, 2.0, 3.0});
    bytes.pop_back();
    write_npy(path_, dict("<f8", "False", "(3,)"), bytes);
    EXPECT_THROW(load_npy(p()), std::runtime_error);
}

TEST_F(NpyFile, RejectsTrailingData) {
    write_npy(path_, dict("<f8", "False", "(2,)"), le_doubles({1.0, 2.0, 3.0}));
    EXPECT_THROW(load_npy(p()), std::runtime_error);
}

TEST_F(NpyFile, ErrorMessageNamesFileAndReason) {
    write_npy(path_, dict("<f4", "False", "(2,)"), le_doubles({1.0}));
    try {
        load_npy(p());
        FAIL() << "expected an exception";
    } catch (const std::runtime_error& e) {
        const std::string msg = e.what();
        EXPECT_NE(msg.find(p()), std::string::npos) << msg;
        EXPECT_NE(msg.find("<f8"), std::string::npos) << msg;
    }
}

// ---------------------------------------------------------------------------
// Generated parameters match the manifest values exactly
// ---------------------------------------------------------------------------
TEST(GoldenParams, FilterParametersParseExactly) {
    using namespace anc::golden;
    EXPECT_EQ(kLMS.n_taps, 32u);
    EXPECT_EQ(kLMS.mu, 0.005);
    EXPECT_EQ(kNLMS.n_taps, 32u);
    EXPECT_EQ(kNLMS.mu, 0.5);
    EXPECT_EQ(kNLMS.eps, 1e-8);
    EXPECT_EQ(kRLS.n_taps, 32u);
    EXPECT_EQ(kRLS.lam, 0.999);
    EXPECT_EQ(kRLS.delta, 0.01);
}

TEST(GoldenParams, ListsTwoSignalsAndSixCases) {
    EXPECT_EQ(std::size(anc::golden::kSignals), 2u);
    EXPECT_EQ(std::size(anc::golden::kCases), 6u);
}

// ---------------------------------------------------------------------------
// Every golden file loads with the expected length and consistent values
// ---------------------------------------------------------------------------
std::size_t taps_for(const std::string& filter) {
    using namespace anc::golden;
    if (filter == "lms") return kLMS.n_taps;
    if (filter == "nlms") return kNLMS.n_taps;
    if (filter == "rls") return kRLS.n_taps;
    throw std::invalid_argument("unknown filter in manifest: " + filter);
}

const anc::golden::Signal& signal_named(const char* name) {
    for (const auto& s : anc::golden::kSignals)
        if (std::strcmp(name, s.name) == 0) return s;
    throw std::invalid_argument(std::string("case refers to unknown signal: ") + name);
}

bool all_finite(const std::vector<double>& v) {
    for (double x : v)
        if (!std::isfinite(x)) return false;
    return true;
}

TEST(GoldenFiles, SignalsLoadWithManifestLength) {
    for (const auto& s : anc::golden::kSignals) {
        SCOPED_TRACE(s.name);
        const auto d = anc::golden::load(s.d);
        const auto x = anc::golden::load(s.x);
        EXPECT_EQ(d.size(), s.n_samples);
        EXPECT_EQ(x.size(), s.n_samples);
        EXPECT_TRUE(all_finite(d));
        EXPECT_TRUE(all_finite(x));
    }
}

TEST(GoldenFiles, CasesLoadAndSatisfyEPlusYEqualsD) {
    for (const auto& c : anc::golden::kCases) {
        SCOPED_TRACE(std::string(c.signal) + "/" + c.filter);
        const auto& s = signal_named(c.signal);
        const auto d = anc::golden::load(s.d);
        const auto e = anc::golden::load(c.e);
        const auto y = anc::golden::load(c.y);
        const auto w = anc::golden::load(c.w_final);
        ASSERT_EQ(e.size(), s.n_samples);
        ASSERT_EQ(y.size(), s.n_samples);
        EXPECT_EQ(w.size(), taps_for(c.filter));
        EXPECT_TRUE(all_finite(e));
        EXPECT_TRUE(all_finite(y));
        EXPECT_TRUE(all_finite(w));

        // e = d - y in the reference, so e + y reproduces d up to rounding.
        // A decoding error (wrong byte order, offset) would break this badly.
        double max_d = 0.0, max_err = 0.0;
        for (std::size_t n = 0; n < d.size(); ++n) {
            max_d = std::max(max_d, std::abs(d[n]));
            max_err = std::max(max_err, std::abs(e[n] + y[n] - d[n]));
        }
        EXPECT_LE(max_err, 1e-12 * max_d);
    }
}

}  // namespace