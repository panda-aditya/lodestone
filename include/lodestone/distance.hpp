#pragma once

// Distance kernels.
//
// Every kernel, whatever instruction set it uses, returns bit-for-bit the same
// float for the same input. This is what lets an index built on one machine
// hash the same as one built on another (D-015): if a laptop with AVX-512 and a
// CI runner with only AVX2 computed distances that differed in the last bit,
// a near-tie between two candidates could break differently, the graph would
// get a different edge, and every hash downstream would change.
//
// Floating-point addition is not associative, so "the same result" means "the
// same operations in the same order". All kernels therefore follow one
// canonical evaluation order:
//
//   * Sixteen partial sums s[0..15]. Element i goes to s[i % 16].
//   * Each element is folded in with one fused multiply-add,
//     s[j] = fma(x, y, s[j]), rounded once. (For L2, x = y = a[i] - b[i].)
//   * A final block shorter than 16 is padded with zeros, and the padded lanes
//     still take their fma(0, 0, s[j]), exactly as the vector code does with a
//     masked load.
//   * The sixteen sums are combined by a fixed tree:
//     t[j] = s[j] + s[j+8], u[j] = t[j] + t[j+4], v[j] = u[j] + u[j+2],
//     result = v[0] + v[1].
//
// The scalar kernel spells this out with std::fma; the AVX2 kernel holds the
// sixteen sums in two 8-wide registers and the AVX-512 kernel in one 16-wide
// register. The build forbids the compiler from fusing multiply-adds on its own
// (-ffp-contract=off), which would otherwise change the rounding.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace lodestone {

enum class Metric : std::uint8_t {
    L2 = 0,            // squared Euclidean distance
    InnerProduct = 1,  // distance is the negated inner product
    Cosine = 2,        // 1 - inner product; vectors must be normalised first
};

// Instruction sets the kernels are written for.
enum class Isa : std::uint8_t {
    Scalar = 0,  // portable C++, any CPU
    Avx2 = 1,    // AVX2 + FMA
    Avx512 = 2,  // AVX-512F (plus AVX2 + FMA)
};

[[nodiscard]] std::string_view to_string(Isa isa) noexcept;
[[nodiscard]] std::string_view to_string(Metric metric) noexcept;
[[nodiscard]] std::optional<Isa> parse_isa(std::string_view name) noexcept;

// Whether this CPU and operating system can run kernels for `isa`.
[[nodiscard]] bool isa_supported(Isa isa) noexcept;
// The widest supported instruction set.
[[nodiscard]] Isa best_isa() noexcept;

using DistanceFn = float (*)(const float* a, const float* b, std::size_t dim) noexcept;

struct Kernels {
    Isa isa;
    DistanceFn l2_squared;
    DistanceFn inner_product;
};

// The kernels for one instruction set. Throws std::invalid_argument if this
// machine cannot run them.
[[nodiscard]] Kernels kernels(Isa isa);

// The instruction set the free functions below dispatch to. It starts as
// best_isa(), or as the LODESTONE_ISA environment variable ("scalar", "avx2",
// "avx512") if that is set; an unknown or unsupported value there aborts with a
// message rather than silently measuring a different kernel.
[[nodiscard]] Isa active_isa() noexcept;
[[nodiscard]] Kernels active_kernels() noexcept;
// Switches the active instruction set, for tests and benchmarks. Throws
// std::invalid_argument if this machine cannot run it.
void set_active_isa(Isa isa);

// Convenience entry points through the active kernels. Hot loops should take
// active_kernels() once and call through the pointers.
[[nodiscard]] float l2_squared(const float* a, const float* b, std::size_t dim) noexcept;
[[nodiscard]] float inner_product(const float* a, const float* b, std::size_t dim) noexcept;

// The distance a search ranks by: smaller is closer, for every metric.
[[nodiscard]] float distance(Metric metric, const float* a, const float* b,
                             std::size_t dim) noexcept;

// Scales v to unit length in place (each element divided by the norm), for the
// cosine metric. A zero vector is left unchanged.
void normalize(float* v, std::size_t dim) noexcept;

}  // namespace lodestone
