#pragma once

// Vectors and ground truth in BigANN's binary format (D-032): a little-endian
// uint32 row count, a little-endian uint32 dimension, then the rows, row-major.
//
//   .fbin   float32 vectors
//   .u8bin  uint8 vectors
//   .ibin   int32 neighbour ids
//
// The Python side is python/lodestone/binfile.py; tests/data holds fixtures
// written by it, which the C++ tests read back.

#include <bit>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <span>
#include <vector>

namespace lodestone {

static_assert(std::endian::native == std::endian::little,
              "the binary files are little-endian and read without byte swapping");

// A dense row-major matrix that owns its data.
template <typename T>
struct Matrix {
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<T> data;

    [[nodiscard]] std::span<const T> row(std::size_t i) const noexcept {
        return {data.data() + i * cols, cols};
    }
    [[nodiscard]] std::span<T> row(std::size_t i) noexcept { return {data.data() + i * cols, cols}; }
};

struct BinHeader {
    std::uint32_t rows = 0;
    std::uint32_t cols = 0;
};

inline constexpr std::size_t kAllRows = std::numeric_limits<std::size_t>::max();

// Reads the header and checks the file size matches it exactly for elements of
// `element_size` bytes. Throws std::runtime_error naming the file otherwise.
[[nodiscard]] BinHeader read_bin_header(const std::filesystem::path& path, std::size_t element_size);

// Reads rows [first_row, first_row + max_rows) clamped to the file, so large
// files can be read in part. Throws std::runtime_error on a missing file, a
// size that does not match the header, or a read error.
[[nodiscard]] Matrix<float> read_fbin(const std::filesystem::path& path, std::size_t first_row = 0,
                                      std::size_t max_rows = kAllRows);
[[nodiscard]] Matrix<std::uint8_t> read_u8bin(const std::filesystem::path& path,
                                              std::size_t first_row = 0,
                                              std::size_t max_rows = kAllRows);
[[nodiscard]] Matrix<std::int32_t> read_ibin(const std::filesystem::path& path,
                                             std::size_t first_row = 0,
                                             std::size_t max_rows = kAllRows);

// Writes through a temporary file renamed into place, so a reader never sees a
// partial file. Throws std::runtime_error on failure or if a dimension does not
// fit uint32.
void write_fbin(const std::filesystem::path& path, const Matrix<float>& m);
void write_u8bin(const std::filesystem::path& path, const Matrix<std::uint8_t>& m);
void write_ibin(const std::filesystem::path& path, const Matrix<std::int32_t>& m);

}  // namespace lodestone
