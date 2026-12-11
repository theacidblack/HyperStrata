// src/hyper/arch/qwen4/experts/cpu_quant.cpp - the AVX2 vector Q8_K activation quantizer (see the header).
//
// Arithmetic: ggml's quantize_row_q8_K_ref (ggml-quants.c), vectorized without changing any step:
// the magnitude max by _mm256_max_ps over |x| (a NaN lane yields the running max, as the scalar
// `ax > amax` skips it), the signed max re-found as the FIRST element attaining it, iscale =
// -127.f/max and d = 1/iscale as the same two scalar divisions, one IEEE multiply per element by
// iscale (never fused into the rounding add), nearest_int by the 12582912.f magic add and the
// mantissa extract, min(127, v) then the int8 cast's low byte (the slli/srai pair), bsums those
// int8 codes per 16.  A zero block writes d = 0 and zero qs and leaves bsums unwritten, as the
// reference does.  qwen4_cpu_quant_test compares the bytes against a scalar transcription of the
// reference over swept rows (zero blocks, .5 ties, extremes, NaN/Inf) and prints any code diff.
#include "cpu_quant.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__AVX2__) || defined(_M_AVX2)
#define HYPER_QUANT_AVX2 1
#include <immintrin.h>
#endif

namespace hyper {
namespace cpu_quant {
namespace {

#ifdef HYPER_QUANT_AVX2

constexpr int kQk = 256;              // ggml QK_K: values a block
constexpr int kBlockBytes = 292;      // sizeof(block_q8_K): 4 + 256 + 16*2

inline void store_d(uint8_t* blk, float d) { std::memcpy(blk, &d, sizeof(d)); }

// One 256-block: x (256 floats) to blk (292 bytes).  The byte layout is ggml's block_q8_K.
inline void quantize_block_avx2(const float* x, uint8_t* blk) {
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 magic = _mm256_set1_ps(12582912.f);
    const __m256i mant = _mm256_set1_epi32(0x007fffff), off = _mm256_set1_epi32(0x00400000);
    const __m256i c127 = _mm256_set1_epi32(127);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    __m256 m = _mm256_setzero_ps();
    for (int j = 0; j < kQk; j += 8) m = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(x + j), absm), m);
    __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    h = _mm_max_ps(h, _mm_movehl_ps(h, h));
    h = _mm_max_ss(h, _mm_movehdup_ps(h));
    const float amax = _mm_cvtss_f32(h);
    if (!amax) {                        // the reference's zero block: d = 0, qs = 0, bsums unwritten
        store_d(blk, 0.f);
        std::memset(blk + 4, 0, kQk);
        return;
    }
    // The signed max: the FIRST element attaining amax (the scalar scan's strictly-greater rule),
    // so its sign is the one iscale takes.
    float mx = 0.f;
    const __m256 va = _mm256_set1_ps(amax);
    for (int j = 0; j < kQk; j += 8) {
        const int msk = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_and_ps(_mm256_loadu_ps(x + j), absm), va, _CMP_EQ_OQ));
        if (msk) {
            int b = 0;
            while (!((msk >> b) & 1)) ++b;
            mx = x[j + b];
            break;
        }
    }
    const float iscale = -127.f / mx;   // the reference's own division, not a reciprocal multiply
    const __m256 vis = _mm256_set1_ps(iscale);
    uint8_t* const qs = blk + 4;
    int16_t* const bsums = (int16_t*) (blk + 4 + kQk);
    for (int j = 0; j < kQk; j += 32) {
        __m256i v[4];
        for (int q = 0; q < 4; ++q) {
            __m256 p = _mm256_mul_ps(vis, _mm256_loadu_ps(x + j + 8 * q));
#if defined(__GNUC__) && !defined(__clang__)
            __asm__("" : "+x"(p));   // keep the product separate: -ffp-contract would fuse the add below
#endif
            const __m256 t = _mm256_add_ps(p, magic);
            v[q] = _mm256_min_epi32(_mm256_sub_epi32(_mm256_and_si256(_mm256_castps_si256(t), mant), off), c127);
            // the reference stores MIN(127, v) into an int8 (the low byte) and bsums add those bytes:
            // the same here, so even a degenerate block (iscale overflowing to inf) gives the same bytes
            v[q] = _mm256_srai_epi32(_mm256_slli_epi32(v[q], 24), 24);
        }
        for (int q = 0; q < 2; ++q) {   // two 16-value sums
            const __m256i s = _mm256_add_epi32(v[2 * q], v[2 * q + 1]);
            __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
            bsums[j / 16 + q] = (int16_t) _mm_cvtsi128_si32(s4);
        }
        const __m256i p16a = _mm256_packs_epi32(v[0], v[1]), p16b = _mm256_packs_epi32(v[2], v[3]);
        const __m256i p8 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p16a, p16b), perm);
        _mm256_storeu_si256((__m256i*) (qs + j), p8);
    }
    store_d(blk, 1.f / iscale);
}

#endif  // HYPER_QUANT_AVX2

}  // namespace

extern "C" bool hyper_cpu_avx2_ok(void) noexcept;

bool enabled() noexcept {
    static const bool on = parse_armed(std::getenv("HYPER_QWEN4_CPU_QUANT_VEC"));
    return on;
}

bool supported() noexcept {
#ifdef HYPER_QUANT_AVX2
    static const bool cpu_ok = hyper_cpu_avx2_ok();
    return cpu_ok;
#else
    return false;   // this build has no /arch:AVX2 translation unit: ggml's from_float stays
#endif
}

bool quantize_q8k_avx2(const float* x, void* y, int n) noexcept {
    if (x == nullptr || y == nullptr || n <= 0 || n % kQk != 0) return false;
#ifdef HYPER_QUANT_AVX2
    if (!supported()) return false;
    uint8_t* out = (uint8_t*) y;
    for (int j = 0; j < n; j += kQk, out += kBlockBytes) quantize_block_avx2(x + j, out);
    return true;
#else
    return false;   // this build has no /arch:AVX2 translation unit: ggml's from_float stays
#endif
}

}  // namespace cpu_quant
}  // namespace hyper
