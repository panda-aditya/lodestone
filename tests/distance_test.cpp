#include "lodestone/distance.hpp"

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using lodestone::Isa;
using lodestone::Kernels;

std::vector<Isa> supported_isas() {
    std::vector<Isa> out;
    for (const Isa isa : {Isa::Scalar, Isa::Avx2, Isa::Avx512}) {
        if (lodestone::isa_supported(isa)) out.push_back(isa);
    }
    return out;
}

// Dimensions covering every tail length 0-15, several full blocks, and the
// dimensions of the datasets in the plan.
std::vector<std::size_t> test_dims() {
    std::vector<std::size_t> dims;
    for (std::size_t d = 0; d <= 70; ++d) dims.push_back(d);
    for (const std::size_t d : {96, 100, 128, 192, 200, 256, 300, 384, 768, 960, 1024, 1031}) {
        dims.push_back(d);
    }
    return dims;
}

enum class Shape { Uniform, WideExponents, Underflow };

std::vector<float> random_vector(std::mt19937_64& rng, std::size_t dim, Shape shape) {
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::uniform_int_distribution<int> exponent(-30, 30);
    std::vector<float> v(dim);
    for (float& x : v) {
        switch (shape) {
            case Shape::Uniform: x = unit(rng); break;
            case Shape::WideExponents: x = std::ldexp(unit(rng), exponent(rng)); break;
            // Products of these underflow to zero or subnormals, with both
            // signs: the case where -0 and +0 could diverge between kernels.
            case Shape::Underflow: x = std::ldexp(unit(rng), -70); break;
        }
    }
    return v;
}

std::uint32_t bits(float f) { return std::bit_cast<std::uint32_t>(f); }

TEST(Distance, ReportsWhichInstructionSetsWereTested) {
    std::cout << "[ info     ] instruction sets on this machine:";
    for (const Isa isa : supported_isas()) std::cout << ' ' << lodestone::to_string(isa);
    std::cout << "; active: " << lodestone::to_string(lodestone::active_isa()) << '\n';
    EXPECT_TRUE(lodestone::isa_supported(Isa::Scalar));
}

// The core guarantee: every kernel returns the scalar reference's exact bits.
TEST(Distance, EveryKernelMatchesTheScalarReferenceBitForBit) {
    const Kernels ref = lodestone::kernels(Isa::Scalar);
    std::mt19937_64 rng(20261215);
    std::size_t compared = 0;
    for (const Isa isa : supported_isas()) {
        const Kernels k = lodestone::kernels(isa);
        for (const std::size_t dim : test_dims()) {
            for (const Shape shape : {Shape::Uniform, Shape::WideExponents, Shape::Underflow}) {
                for (int rep = 0; rep < 4; ++rep) {
                    // One extra element, so the kernels also see a pointer that
                    // is not 32-byte aligned.
                    auto a = random_vector(rng, dim + 1, shape);
                    auto b = random_vector(rng, dim + 1, shape);
                    for (const std::size_t offset : {0, 1}) {
                        const float* pa = a.data() + offset;
                        const float* pb = b.data() + offset;
                        ASSERT_EQ(bits(k.l2_squared(pa, pb, dim)), bits(ref.l2_squared(pa, pb, dim)))
                            << lodestone::to_string(isa) << " l2 dim=" << dim;
                        ASSERT_EQ(bits(k.inner_product(pa, pb, dim)),
                                  bits(ref.inner_product(pa, pb, dim)))
                            << lodestone::to_string(isa) << " ip dim=" << dim;
                        compared += 2;
                    }
                }
            }
        }
    }
    EXPECT_GT(compared, 0u);
}

// The reference itself must be accurate: compared with a sum in double
// precision, the error stays within a few float roundings of the magnitude.
TEST(Distance, ScalarReferenceAgreesWithDoublePrecision) {
    const Kernels ref = lodestone::kernels(Isa::Scalar);
    std::mt19937_64 rng(7);
    for (const std::size_t dim : test_dims()) {
        const auto a = random_vector(rng, dim, Shape::Uniform);
        const auto b = random_vector(rng, dim, Shape::Uniform);
        double l2 = 0;
        double ip = 0;
        double ip_abs = 0;
        for (std::size_t i = 0; i < dim; ++i) {
            const double d = static_cast<double>(a[i]) - b[i];
            l2 += d * d;
            ip += static_cast<double>(a[i]) * b[i];
            ip_abs += std::abs(static_cast<double>(a[i]) * b[i]);
        }
        const double tol = 1e-6 * static_cast<double>(dim + 1);
        EXPECT_NEAR(ref.l2_squared(a.data(), b.data(), dim), l2, tol * (l2 + 1e-30)) << dim;
        EXPECT_NEAR(ref.inner_product(a.data(), b.data(), dim), ip, tol * (ip_abs + 1e-30)) << dim;
    }
}

// A portable input: std::uniform_real_distribution may differ between standard
// libraries, so the pinned test builds its floats from SplitMix64 bits exactly.
std::uint64_t splitmix64(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

float portable_float(std::uint64_t& state) {
    // 24 random bits give a float in [-1, 1) with no rounding anywhere.
    const auto m = static_cast<std::int32_t>(splitmix64(state) >> 40);  // [0, 2^24)
    return std::ldexp(static_cast<float>(m - (1 << 23)), -23);
}

// The same input must give the same bits on every compiler, standard library
// and instruction set. CI runs this on GCC and MSVC against one pinned hash.
TEST(Distance, PinnedHashOfDistancesIsTheSameEverywhere) {
    std::uint64_t state = 42;
    std::uint64_t hash = 0xCBF29CE484222325ull;  // FNV-1a
    auto mix = [&hash](float f) {
        const std::uint32_t b = bits(f);
        for (int k = 0; k < 4; ++k) {
            hash ^= (b >> (8 * k)) & 0xFFu;
            hash *= 0x100000001B3ull;
        }
    };
    for (const Isa isa : supported_isas()) {
        const Kernels k = lodestone::kernels(isa);
        std::uint64_t isa_state = state;  // each instruction set sees the same input
        const std::uint64_t isa_hash_before = hash;
        for (const std::size_t dim : test_dims()) {
            std::vector<float> a(dim);
            std::vector<float> b(dim);
            for (float& x : a) x = portable_float(isa_state);
            for (float& x : b) x = portable_float(isa_state);
            mix(k.l2_squared(a.data(), b.data(), dim));
            mix(k.inner_product(a.data(), b.data(), dim));
        }
        EXPECT_EQ(hash, 0x4CDF090CCAAEC215ull) << lodestone::to_string(isa);
        hash = isa_hash_before;  // every instruction set must produce the same hash
    }
}

TEST(Distance, EmptyVectorsHaveZeroDistance) {
    for (const Isa isa : supported_isas()) {
        const Kernels k = lodestone::kernels(isa);
        EXPECT_EQ(bits(k.l2_squared(nullptr, nullptr, 0)), bits(0.0f));
        EXPECT_EQ(bits(k.inner_product(nullptr, nullptr, 0)), bits(0.0f));
    }
}

TEST(Distance, MetricsRankSmallerAsCloser) {
    std::vector<float> q{1.0f, 0.0f, 0.0f};
    std::vector<float> near{0.9f, 0.1f, 0.0f};
    std::vector<float> far{-1.0f, 0.0f, 0.0f};
    lodestone::normalize(near.data(), near.size());
    for (const auto metric :
         {lodestone::Metric::L2, lodestone::Metric::InnerProduct, lodestone::Metric::Cosine}) {
        EXPECT_LT(lodestone::distance(metric, q.data(), near.data(), 3),
                  lodestone::distance(metric, q.data(), far.data(), 3))
            << lodestone::to_string(metric);
    }
    EXPECT_FLOAT_EQ(lodestone::distance(lodestone::Metric::L2, q.data(), far.data(), 3), 4.0f);
    EXPECT_FLOAT_EQ(lodestone::distance(lodestone::Metric::InnerProduct, q.data(), far.data(), 3), 1.0f);
    EXPECT_FLOAT_EQ(lodestone::distance(lodestone::Metric::Cosine, q.data(), far.data(), 3), 2.0f);
}

TEST(Distance, NormalizeGivesUnitLengthAndLeavesZeroAlone) {
    std::mt19937_64 rng(3);
    for (const std::size_t dim : {1u, 7u, 100u, 768u}) {
        auto v = random_vector(rng, dim, Shape::WideExponents);
        lodestone::normalize(v.data(), dim);
        EXPECT_NEAR(lodestone::inner_product(v.data(), v.data(), dim), 1.0f, 1e-5f) << dim;
    }
    std::vector<float> zero(5, 0.0f);
    lodestone::normalize(zero.data(), zero.size());
    for (const float x : zero) EXPECT_EQ(bits(x), bits(0.0f));
}

TEST(Distance, ActiveInstructionSetCanBeSwitched) {
    const Isa before = lodestone::active_isa();
    for (const Isa isa : supported_isas()) {
        lodestone::set_active_isa(isa);
        EXPECT_EQ(lodestone::active_isa(), isa);
        EXPECT_EQ(lodestone::active_kernels().isa, isa);
    }
    lodestone::set_active_isa(before);
}

TEST(Distance, UnsupportedInstructionSetIsRefused) {
    for (const Isa isa : {Isa::Avx2, Isa::Avx512}) {
        if (!lodestone::isa_supported(isa)) {
            EXPECT_THROW((void)lodestone::kernels(isa), std::invalid_argument);
            EXPECT_THROW(lodestone::set_active_isa(isa), std::invalid_argument);
        }
    }
}

TEST(Distance, InstructionSetNamesRoundTrip) {
    for (const Isa isa : {Isa::Scalar, Isa::Avx2, Isa::Avx512}) {
        EXPECT_EQ(lodestone::parse_isa(lodestone::to_string(isa)), isa);
    }
    EXPECT_FALSE(lodestone::parse_isa("sse2").has_value());
}

}  // namespace
