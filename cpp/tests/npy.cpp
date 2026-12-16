#include "npy.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace anc::test {
namespace {

[[noreturn]] void fail(const std::string& path, const std::string& why) {
    throw std::runtime_error("load_npy(" + path + "): " + why);
}

// Returns the text after `'key':` in the header dict, with leading spaces removed.
std::string value_after(const std::string& header, const std::string& key,
                        const std::string& path) {
    const std::string tag = "'" + key + "':";
    const auto pos = header.find(tag);
    if (pos == std::string::npos) fail(path, "header has no '" + key + "' entry");
    auto start = header.find_first_not_of(' ', pos + tag.size());
    if (start == std::string::npos) fail(path, "header entry '" + key + "' is empty");
    return header.substr(start);
}

}  // namespace

std::vector<double> load_npy(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) fail(path, "cannot open file");
    const std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(in)),
                                           std::istreambuf_iterator<char>());

    // Preamble: magic (6), version (2), header length (2, little-endian).
    static const unsigned char kMagic[6] = {0x93, 'N', 'U', 'M', 'P', 'Y'};
    if (bytes.size() < 10 || std::memcmp(bytes.data(), kMagic, 6) != 0)
        fail(path, "not an .npy file (bad magic)");
    if (bytes[6] != 1 || bytes[7] != 0)
        fail(path, "unsupported format version " + std::to_string(bytes[6]) + "." +
                       std::to_string(bytes[7]) + " (expected 1.0)");
    const std::size_t header_len =
        static_cast<std::size_t>(bytes[8]) | (static_cast<std::size_t>(bytes[9]) << 8);
    const std::size_t data_start = 10 + header_len;
    if (bytes.size() < data_start) fail(path, "file shorter than its header");

    const std::string header(bytes.begin() + 10,
                             bytes.begin() + static_cast<std::ptrdiff_t>(data_start));

    // dtype
    const std::string descr = value_after(header, "descr", path);
    if (descr.rfind("'<f8'", 0) != 0)
        fail(path, "dtype must be '<f8' (little-endian float64), got " +
                       descr.substr(0, descr.find(',')));

    // order
    const std::string order = value_after(header, "fortran_order", path);
    if (order.rfind("False", 0) != 0) fail(path, "array must be C order (fortran_order False)");

    // shape: exactly one dimension, "(N,)"
    const std::string shape = value_after(header, "shape", path);
    const auto close = shape.find(')');
    if (shape.empty() || shape[0] != '(' || close == std::string::npos)
        fail(path, "malformed shape entry");
    const std::string dims = shape.substr(1, close - 1);  // e.g. "2000," or "4, 8"
    const auto comma = dims.find(',');
    if (comma == std::string::npos || dims.find_first_not_of(' ', comma + 1) != std::string::npos)
        fail(path, "array must be 1-D, shape is (" + dims + ")");
    const std::string count_text = dims.substr(0, comma);
    if (count_text.empty() || count_text.find_first_not_of("0123456789") != std::string::npos)
        fail(path, "malformed shape entry (" + dims + ")");
    const std::size_t count = static_cast<std::size_t>(std::stoull(count_text));

    // data: exactly count * 8 bytes
    const std::size_t data_bytes = bytes.size() - data_start;
    if (data_bytes % 8 != 0 || data_bytes / 8 != count)
        fail(path, "shape says " + std::to_string(count) + " values, data has " +
                       std::to_string(data_bytes) + " bytes");

    // Assemble each value from little-endian bytes, independent of host byte order.
    std::vector<double> out(count);
    for (std::size_t i = 0; i < count; ++i) {
        std::uint64_t bits = 0;
        for (std::size_t b = 0; b < 8; ++b)
            bits |= static_cast<std::uint64_t>(bytes[data_start + 8 * i + b]) << (8 * b);
        std::memcpy(&out[i], &bits, sizeof bits);
    }
    return out;
}

}  // namespace anc::test