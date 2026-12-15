#pragma once

// Internal: the kernel implementations behind include/lodestone/distance.hpp.
//
// The AVX2 and AVX-512 kernels live in their own source files, compiled with
// their instruction set enabled; everything else is compiled for the baseline
// CPU. Those two files must not include standard-library headers that define
// inline functions or templates: an inline function compiled there could
// contain AVX-512 instructions, and the linker may keep that copy for the whole
// program, which would then crash on a CPU without AVX-512.

#include <cstddef>

namespace lodestone::simd {

inline constexpr std::size_t kLanes = 16;

float l2_squared_scalar(const float* a, const float* b, std::size_t dim) noexcept;
float inner_product_scalar(const float* a, const float* b, std::size_t dim) noexcept;

#if defined(LODESTONE_X86)
float l2_squared_avx2(const float* a, const float* b, std::size_t dim) noexcept;
float inner_product_avx2(const float* a, const float* b, std::size_t dim) noexcept;
float l2_squared_avx512(const float* a, const float* b, std::size_t dim) noexcept;
float inner_product_avx512(const float* a, const float* b, std::size_t dim) noexcept;
#endif

// CPU feature detection (src/cpu_features.cpp).
bool cpu_has_avx2_fma() noexcept;
bool cpu_has_avx512f() noexcept;

}  // namespace lodestone::simd
