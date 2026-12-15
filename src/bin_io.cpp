#include "lodestone/bin_io.hpp"

#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>

namespace lodestone {
namespace {

constexpr std::size_t kHeaderBytes = 8;

[[noreturn]] void fail(const std::filesystem::path& path, const std::string& what) {
    throw std::runtime_error(path.string() + ": " + what);
}

template <typename T>
Matrix<T> read_rows(const std::filesystem::path& path, std::size_t first_row, std::size_t max_rows) {
    const BinHeader h = read_bin_header(path, sizeof(T));
    Matrix<T> m;
    m.cols = h.cols;
    const std::size_t start = std::min<std::size_t>(first_row, h.rows);
    m.rows = std::min<std::size_t>(max_rows, h.rows - start);
    m.data.resize(m.rows * m.cols);
    if (m.data.empty()) return m;

    std::ifstream in(path, std::ios::binary);
    if (!in) fail(path, "cannot open");
    in.seekg(static_cast<std::streamoff>(kHeaderBytes + start * m.cols * sizeof(T)));
    in.read(reinterpret_cast<char*>(m.data.data()),
            static_cast<std::streamsize>(m.data.size() * sizeof(T)));
    if (!in) fail(path, "read failed");
    return m;
}

template <typename T>
void write_rows(const std::filesystem::path& path, const Matrix<T>& m) {
    if (m.rows > UINT32_MAX || m.cols > UINT32_MAX) fail(path, "shape does not fit uint32");
    if (m.data.size() != m.rows * m.cols) fail(path, "matrix data size does not match its shape");
    const std::uint32_t header[2] = {static_cast<std::uint32_t>(m.rows),
                                     static_cast<std::uint32_t>(m.cols)};
    std::filesystem::path tmp = path;
    tmp += ".part";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) fail(tmp, "cannot create");
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        out.write(reinterpret_cast<const char*>(m.data.data()),
                  static_cast<std::streamsize>(m.data.size() * sizeof(T)));
        out.flush();
        if (!out) fail(tmp, "write failed");
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) fail(path, "rename failed: " + ec.message());
}

}  // namespace

BinHeader read_bin_header(const std::filesystem::path& path, std::size_t element_size) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec) fail(path, "cannot stat: " + ec.message());
    if (size < kHeaderBytes) fail(path, "shorter than the 8-byte header");

    std::ifstream in(path, std::ios::binary);
    if (!in) fail(path, "cannot open");
    std::uint32_t raw[2] = {0, 0};
    in.read(reinterpret_cast<char*>(raw), sizeof(raw));
    if (!in) fail(path, "cannot read the header");

    const BinHeader h{raw[0], raw[1]};
    const auto expected = static_cast<std::uintmax_t>(kHeaderBytes) +
                          static_cast<std::uintmax_t>(h.rows) * h.cols * element_size;
    if (size != expected) {
        fail(path, "header says " + std::to_string(h.rows) + " x " + std::to_string(h.cols) + " (" +
                       std::to_string(expected) + " bytes), file has " + std::to_string(size) +
                       " bytes");
    }
    return h;
}

Matrix<float> read_fbin(const std::filesystem::path& path, std::size_t first_row,
                        std::size_t max_rows) {
    return read_rows<float>(path, first_row, max_rows);
}

Matrix<std::uint8_t> read_u8bin(const std::filesystem::path& path, std::size_t first_row,
                                std::size_t max_rows) {
    return read_rows<std::uint8_t>(path, first_row, max_rows);
}

Matrix<std::int32_t> read_ibin(const std::filesystem::path& path, std::size_t first_row,
                               std::size_t max_rows) {
    return read_rows<std::int32_t>(path, first_row, max_rows);
}

void write_fbin(const std::filesystem::path& path, const Matrix<float>& m) { write_rows(path, m); }

void write_u8bin(const std::filesystem::path& path, const Matrix<std::uint8_t>& m) {
    write_rows(path, m);
}

void write_ibin(const std::filesystem::path& path, const Matrix<std::int32_t>& m) {
    write_rows(path, m);
}

}  // namespace lodestone
