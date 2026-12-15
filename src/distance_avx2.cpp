// AVX2 + FMA kernels. Compiled with AVX2 and FMA enabled; see the note in
// distance_kernels.hpp before adding any include.
//
// The sixteen canonical partial sums live in two registers: `lo` holds lanes
// 0-7 and `hi` lanes 8-15.

#include <immintrin.h>

#include "distance_kernels.hpp"

namespace lodestone::simd {
namespace {

// The canonical reduction tree, on registers.
inline float reduce(__m256 lo, __m256 hi) noexcept {
    const __m256 t = _mm256_add_ps(lo, hi);                                    // t[j] = s[j] + s[j+8]
    const __m128 u = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));  // t[j] + t[j+4]
    const __m128 v = _mm_add_ps(u, _mm_movehl_ps(u, u));                       // u[j] + u[j+2]
    return _mm_cvtss_f32(_mm_add_ss(v, _mm_movehdup_ps(v)));                   // v[0] + v[1]
}

// Lane masks for a final block of `rem` (1-15) elements: lane j is loaded when j < rem.
inline __m256i mask_lo(int rem) noexcept {
    return _mm256_cmpgt_epi32(_mm256_set1_epi32(rem), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}
inline __m256i mask_hi(int rem) noexcept {
    return _mm256_cmpgt_epi32(_mm256_set1_epi32(rem),
                              _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15));
}

}  // namespace

float l2_squared_avx2(const float* a, const float* b, std::size_t dim) noexcept {
    __m256 lo = _mm256_setzero_ps();
    __m256 hi = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + kLanes <= dim; i += kLanes) {
        const __m256 d_lo = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        const __m256 d_hi = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        lo = _mm256_fmadd_ps(d_lo, d_lo, lo);
        hi = _mm256_fmadd_ps(d_hi, d_hi, hi);
    }
    if (i < dim) {
        // Masked loads read zeros for lanes past the end and never touch that
        // memory. The upper half is loaded only when it holds data, so no
        // pointer is formed beyond the arrays; otherwise it takes fma(0, 0, s)
        // like every other padded lane.
        const int rem = static_cast<int>(dim - i);
        const __m256 d_lo = _mm256_sub_ps(_mm256_maskload_ps(a + i, mask_lo(rem)),
                                          _mm256_maskload_ps(b + i, mask_lo(rem)));
        const __m256 d_hi = rem > 8 ? _mm256_sub_ps(_mm256_maskload_ps(a + i + 8, mask_hi(rem)),
                                                    _mm256_maskload_ps(b + i + 8, mask_hi(rem)))
                                    : _mm256_setzero_ps();
        lo = _mm256_fmadd_ps(d_lo, d_lo, lo);
        hi = _mm256_fmadd_ps(d_hi, d_hi, hi);
    }
    return reduce(lo, hi);
}

float inner_product_avx2(const float* a, const float* b, std::size_t dim) noexcept {
    __m256 lo = _mm256_setzero_ps();
    __m256 hi = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + kLanes <= dim; i += kLanes) {
        lo = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), lo);
        hi = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), hi);
    }
    if (i < dim) {
        const int rem = static_cast<int>(dim - i);
        const __m256 a_lo = _mm256_maskload_ps(a + i, mask_lo(rem));
        const __m256 b_lo = _mm256_maskload_ps(b + i, mask_lo(rem));
        const __m256 a_hi = rem > 8 ? _mm256_maskload_ps(a + i + 8, mask_hi(rem)) : _mm256_setzero_ps();
        const __m256 b_hi = rem > 8 ? _mm256_maskload_ps(b + i + 8, mask_hi(rem)) : _mm256_setzero_ps();
        lo = _mm256_fmadd_ps(a_lo, b_lo, lo);
        hi = _mm256_fmadd_ps(a_hi, b_hi, hi);
    }
    return reduce(lo, hi);
}

}  // namespace lodestone::simd
