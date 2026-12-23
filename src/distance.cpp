#include "lodestone/distance.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "distance_kernels.hpp"

namespace lodestone {

std::string_view to_string(Isa isa) noexcept {
    switch (isa) {
        case Isa::Scalar: return "scalar";
        case Isa::Avx2: return "avx2";
        case Isa::Avx512: return "avx512";
    }
    return "unknown";
}

std::string_view to_string(Metric metric) noexcept {
    switch (metric) {
        case Metric::L2: return "l2";
        case Metric::InnerProduct: return "inner_product";
        case Metric::Cosine: return "cosine";
    }
    return "unknown";
}

std::optional<Isa> parse_isa(std::string_view name) noexcept {
    for (const Isa isa : {Isa::Scalar, Isa::Avx2, Isa::Avx512}) {
        if (name == to_string(isa)) return isa;
    }
    return std::nullopt;
}

bool isa_supported(Isa isa) noexcept {
    switch (isa) {
        case Isa::Scalar: return true;
        case Isa::Avx2: return simd::cpu_has_avx2_fma();
        case Isa::Avx512: return simd::cpu_has_avx512f();
    }
    return false;
}

Isa best_isa() noexcept {
    if (isa_supported(Isa::Avx512)) return Isa::Avx512;
    if (isa_supported(Isa::Avx2)) return Isa::Avx2;
    return Isa::Scalar;
}

namespace {

Kernels table(Isa isa) noexcept {
    switch (isa) {
#if defined(LODESTONE_X86)
        case Isa::Avx512: return {Isa::Avx512, simd::l2_squared_avx512, simd::inner_product_avx512};
        case Isa::Avx2: return {Isa::Avx2, simd::l2_squared_avx2, simd::inner_product_avx2};
#endif
        default: return {Isa::Scalar, simd::l2_squared_scalar, simd::inner_product_scalar};
    }
}

Isa initial_isa() noexcept {
    const char* env = std::getenv("LODESTONE_ISA");
    if (env == nullptr || *env == '\0') return best_isa();
    const auto isa = parse_isa(env);
    if (!isa || !isa_supported(*isa)) {
        std::fprintf(stderr,
                     "lodestone: LODESTONE_ISA=%s is %s on this machine (scalar, avx2, avx512)\n",
                     env, isa ? "not supported" : "not a known instruction set");
        std::abort();
    }
    return *isa;
}

std::atomic<Isa>& active_slot() noexcept {
    static std::atomic<Isa> slot{initial_isa()};
    return slot;
}

}  // namespace

Kernels kernels(Isa isa) {
    if (!isa_supported(isa)) {
        throw std::invalid_argument("lodestone: instruction set " + std::string(to_string(isa)) +
                                    " is not supported on this machine");
    }
    return table(isa);
}

Isa active_isa() noexcept { return active_slot().load(std::memory_order_relaxed); }

Kernels active_kernels() noexcept { return table(active_isa()); }

void set_active_isa(Isa isa) {
    (void)kernels(isa);  // throws if unsupported
    active_slot().store(isa, std::memory_order_relaxed);
}

float l2_squared(const float* a, const float* b, std::size_t dim) noexcept {
    return active_kernels().l2_squared(a, b, dim);
}

float inner_product(const float* a, const float* b, std::size_t dim) noexcept {
    return active_kernels().inner_product(a, b, dim);
}

float distance(Metric metric, const float* a, const float* b, std::size_t dim) noexcept {
    switch (metric) {
        case Metric::L2: return l2_squared(a, b, dim);
        case Metric::InnerProduct: return -inner_product(a, b, dim);
        // For unit vectors in [0.5, 1] of each other, 1 - ip is exact
        // (Sterbenz), so near neighbours keep distinct distances.
        case Metric::Cosine: return 1.0f - inner_product(a, b, dim);
    }
    return 0.0f;
}

void normalize(float* v, std::size_t dim) noexcept {
    // The norm comes from the same canonical kernel, so it is identical on
    // every machine; sqrt and division are correctly rounded by IEEE 754.
    const float norm = std::sqrt(inner_product(v, v, dim));
    if (norm == 0.0f) return;
    for (std::size_t i = 0; i < dim; ++i) v[i] /= norm;
}

}  // namespace lodestone
