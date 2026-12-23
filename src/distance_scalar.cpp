// The reference kernels: the canonical evaluation order of distance.hpp, written
// out lane by lane. The vector kernels must match these bit for bit.

#include <cmath>

#include "distance_kernels.hpp"

namespace lodestone::simd {
namespace {

// t[j] = s[j] + s[j+8], u[j] = t[j] + t[j+4], v[j] = u[j] + u[j+2], v[0] + v[1].
float reduce(const float (&s)[kLanes]) noexcept {
    float t[8];
    for (std::size_t j = 0; j < 8; ++j) t[j] = s[j] + s[j + 8];
    float u[4];
    for (std::size_t j = 0; j < 4; ++j) u[j] = t[j] + t[j + 4];
    const float v0 = u[0] + u[2];
    const float v1 = u[1] + u[3];
    return v0 + v1;
}

// Calls fold(s[j], x, y) for every element in canonical lane order, padding the
// last block with zeros.
template <typename Fold>
float accumulate(const float* a, const float* b, std::size_t dim, Fold fold) noexcept {
    float s[kLanes] = {};
    std::size_t i = 0;
    for (; i + kLanes <= dim; i += kLanes) {
        for (std::size_t j = 0; j < kLanes; ++j) fold(s[j], a[i + j], b[i + j]);
    }
    if (i < dim) {
        for (std::size_t j = 0; j < kLanes; ++j) {
            const bool in = i + j < dim;
            fold(s[j], in ? a[i + j] : 0.0f, in ? b[i + j] : 0.0f);
        }
    }
    return reduce(s);
}

}  // namespace

float l2_squared_scalar(const float* a, const float* b, std::size_t dim) noexcept {
    return accumulate(a, b, dim, [](float& s, float x, float y) {
        const float d = x - y;
        s = std::fma(d, d, s);
    });
}

float inner_product_scalar(const float* a, const float* b, std::size_t dim) noexcept {
    return accumulate(a, b, dim, [](float& s, float x, float y) { s = std::fma(x, y, s); });
}

}  // namespace lodestone::simd
