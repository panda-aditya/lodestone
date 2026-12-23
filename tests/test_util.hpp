#pragma once

// Helpers shared by the tests.

#include <bit>
#include <cmath>
#include <cstdint>

#include "lodestone/bin_io.hpp"

namespace lodestone::test {

// SplitMix64: a tiny generator whose output is fully specified, unlike
// std::uniform_real_distribution, which may differ between standard libraries.
// Tests that pin a hash build their input from it.
inline std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// A float in [-1, 1) built from 24 random bits with no rounding anywhere.
inline float portable_float(std::uint64_t& state) {
    const auto m = static_cast<std::int32_t>(splitmix64(state) >> 40);  // [0, 2^24)
    return std::ldexp(static_cast<float>(m - (1 << 23)), -23);
}

inline Matrix<float> portable_matrix(std::uint64_t& state, std::size_t rows, std::size_t cols) {
    Matrix<float> m{rows, cols, {}};
    m.data.resize(rows * cols);
    for (float& x : m.data) x = portable_float(state);
    return m;
}

// FNV-1a over 32-bit words, byte by byte in little-endian order.
struct Fnv1a {
    std::uint64_t value = 0xCBF29CE484222325ull;
    void add(std::uint32_t word) {
        for (int k = 0; k < 4; ++k) {
            value ^= (word >> (8 * k)) & 0xFFu;
            value *= 0x100000001B3ull;
        }
    }
    void add(float f) { add(std::bit_cast<std::uint32_t>(f)); }
};

}  // namespace lodestone::test
