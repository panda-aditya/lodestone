// AVX-512F kernels. Compiled with AVX-512F, AVX2 and FMA enabled; see the note
// in distance_kernels.hpp before adding any include.
//
// The sixteen canonical partial sums live in one 16-wide register.

#include <immintrin.h>

#include "distance_kernels.hpp"

namespace lodestone::simd {
namespace {

// The canonical reduction tree. Only AVX-512F instructions are used, so the
// upper half is taken with the 64-bit-lane extract (the 32-bit one needs
// AVX-512DQ).
inline float reduce(__m512 s) noexcept {
    const __m256 upper = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s), 1));
    const __m256 t = _mm256_add_ps(_mm512_castps512_ps256(s), upper);                     // s[j] + s[j+8]
    const __m128 u = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));  // t[j] + t[j+4]
    const __m128 v = _mm_add_ps(u, _mm_movehl_ps(u, u));                                  // u[j] + u[j+2]
    return _mm_cvtss_f32(_mm_add_ss(v, _mm_movehdup_ps(v)));                              // v[0] + v[1]
}

inline __mmask16 tail_mask(std::size_t rem) noexcept {
    return static_cast<__mmask16>((1u << rem) - 1u);
}

}  // namespace

float l2_squared_avx512(const float* a, const float* b, std::size_t dim) noexcept {
    __m512 s = _mm512_setzero_ps();
    std::size_t i = 0;
    for (; i + kLanes <= dim; i += kLanes) {
        const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        s = _mm512_fmadd_ps(d, d, s);
    }
    if (i < dim) {
        // Masked-off lanes read as zero and their memory is never touched.
        const __mmask16 m = tail_mask(dim - i);
        const __m512 d = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, a + i), _mm512_maskz_loadu_ps(m, b + i));
        s = _mm512_fmadd_ps(d, d, s);
    }
    return reduce(s);
}

float inner_product_avx512(const float* a, const float* b, std::size_t dim) noexcept {
    __m512 s = _mm512_setzero_ps();
    std::size_t i = 0;
    for (; i + kLanes <= dim; i += kLanes) {
        s = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s);
    }
    if (i < dim) {
        const __mmask16 m = tail_mask(dim - i);
        s = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(m, a + i), _mm512_maskz_loadu_ps(m, b + i), s);
    }
    return reduce(s);
}

}  // namespace lodestone::simd
