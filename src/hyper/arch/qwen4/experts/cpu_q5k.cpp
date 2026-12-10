// src/hyper/arch/qwen4/experts/cpu_q5k.cpp - the 8-row Q5_K host expert kernel (see the header).
//
// Arithmetic: a Q5_K weight block is w = d*sc*q5 - dmin*m over eight 32-value sub-blocks, q5 a 5-bit value (low
// nibble in qs, one high bit a sub-block in qh).  The dot with a Q8_K activation sub-block a (scale dy a block) is
// dy*(d*sc*sum(q5*a) - dmin*m*sum(a)).  The SIMD path decodes a tile of up to eight weight rows' blocks once, then
// runs the one activation over them.  Integer sums are exact; the only float work is the per-sub-block scale and
// the accumulator, exactly as ggml-cpu's vec_dot has it.
#include "cpu_q5k.hpp"

#include "ggml.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#if defined(__AVX2__) || defined(_M_AVX2)
#define HYPER_Q5K8_AVX2 1
#include <immintrin.h>
#endif

namespace hyper {
namespace cpu_q5k {
namespace {

// The GGUF bytes of one Q5_K block (176) and one Q8_K block (292).  Declared here rather than included from
// ggml-quants.h: only the two fp16 scales, the 12 scale bytes, qh, qs and the Q8_K d/qs are read, and that layout
// is fixed.
struct BlockQ5K {
    uint16_t d;          // super-block scale, fp16
    uint16_t dmin;       // super-block min scale, fp16
    uint8_t scales[12];  // 6-bit sub-block scales and mins, packed
    uint8_t qh[32];      // one high bit a value: bit s of byte k is sub-block s, value k
    uint8_t qs[128];     // 256 low nibbles
};

struct BlockQ8K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};

static_assert(sizeof(BlockQ5K) == 176, "Q5_K block must be 176 bytes");
static_assert(sizeof(BlockQ8K) == 292, "Q8_K block must be 292 bytes");

// ggml's 6-bit unpack, shared with Q4_K: sub-block j's scale byte and min byte.
inline void scale_min_k5(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (uint8_t) ((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

#ifdef HYPER_Q5K8_AVX2

inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

template <int NT>
void rows_avx2(const uint8_t* w, size_t row_bytes, int nblocks, const BlockQ8K* y, float* out) {
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i m10 = _mm256_set1_epi8(0x10);
    const __m256i one8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();

    for (int i = 0; i < nblocks; ++i) {
        const BlockQ8K* yb = y + i;
        const float dy = yb->d;   // the activation block scale, folded into dw/dwm below (ggml's vec_dot does this)
        float dw[NT], dwm[NT];    // dy*d and dy*dmin, a weight row at a time
        uint8_t sc8[NT][8], mn8[NT][8];
        for (int t = 0; t < NT; ++t) {
            const BlockQ5K* b = (const BlockQ5K*) (w + (size_t) t * row_bytes + (size_t) i * kQ5KBlockBytes);
            dw[t] = dy * ggml_fp16_to_fp32(b->d);
            dwm[t] = dy * ggml_fp16_to_fp32(b->dmin);
            for (int s = 0; s < 8; ++s) scale_min_k5(s, b->scales, sc8[t][s], mn8[t][s]);
        }

        for (int j = 0; j < 4; ++j) {
            for (int half = 0; half < 2; ++half) {
                const int s = 2 * j + half;
                const __m256i q8 = _mm256_loadu_si256((const __m256i*) (yb->qs + 32 * s));
                const __m256i sumq = _mm256_madd_epi16(_mm256_maddubs_epi16(one8, q8), ones16);
                for (int t = 0; t < NT; ++t) {
                    const BlockQ5K* b =
                        (const BlockQ5K*) (w + (size_t) t * row_bytes + (size_t) i * kQ5KBlockBytes);
                    const __m256i qb = _mm256_loadu_si256((const __m256i*) (b->qs + 32 * j));
                    const __m256i lo = _mm256_and_si256(qb, m4);
                    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);
                    // Bit s of qh[k] is value k's fifth bit: shift it to bit 0, then to bit 4, per byte.
                    const __m256i qhb = _mm256_loadu_si256((const __m256i*) b->qh);
                    __m256i hb = _mm256_and_si256(_mm256_srl_epi16(qhb, _mm_set1_epi16((short) s)), one8);
                    hb = _mm256_and_si256(_mm256_slli_epi16(hb, 4), m10);
                    const __m256i q5 = _mm256_or_si256(half ? hi : lo, hb);
                    // The sub-block scale and min are applied ONCE, in the float multiply below (dw*sc, dwm*mn),
                    // dy folded into dw/dwm once a block, which is the order ggml's vec_dot forms its products.
                    const __m256 dxv = _mm256_set1_ps(dw[t] * (float) sc8[t][s]);
                    const __m256 dmv = _mm256_set1_ps(dwm[t] * (float) mn8[t][s]);
                    const __m256i sumi = _mm256_madd_epi16(_mm256_maddubs_epi16(q5, q8), ones16);
                    accf[t] = _mm256_fmadd_ps(dxv, _mm256_cvtepi32_ps(sumi), accf[t]);
                    accf[t] = _mm256_fnmadd_ps(dmv, _mm256_cvtepi32_ps(sumq), accf[t]);
                }
            }
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum8(accf[t]);
}

void rows_avx2_dispatch(const uint8_t* w, size_t row_bytes, int nblocks, int nt, const BlockQ8K* y, float* out) {
    switch (nt) {
        case 1: rows_avx2<1>(w, row_bytes, nblocks, y, out); break;
        case 2: rows_avx2<2>(w, row_bytes, nblocks, y, out); break;
        case 3: rows_avx2<3>(w, row_bytes, nblocks, y, out); break;
        case 4: rows_avx2<4>(w, row_bytes, nblocks, y, out); break;
        case 5: rows_avx2<5>(w, row_bytes, nblocks, y, out); break;
        case 6: rows_avx2<6>(w, row_bytes, nblocks, y, out); break;
        case 7: rows_avx2<7>(w, row_bytes, nblocks, y, out); break;
        default: rows_avx2<8>(w, row_bytes, nblocks, y, out); break;
    }
}

#endif  // HYPER_Q5K8_AVX2

}  // namespace

extern "C" bool hyper_cpu_avx2_ok(void) noexcept;

bool enabled() noexcept {
    static const bool on = parse_armed(std::getenv("HYPER_QWEN4_CPU_Q5K_AVX2"));
    return on;
}

bool supported(int type) noexcept {
#ifdef HYPER_Q5K8_AVX2
    if (type != kTypeQ5K) return false;
    static const bool cpu_ok = hyper_cpu_avx2_ok();
    return cpu_ok;
#else
    (void) type;
    return false;   // this build has no /arch:AVX2 translation unit: ggml-cpu's vec_dot stays
#endif
}

bool q5k_rows_avx2(const uint8_t* w, const int8_t* xq8, int n_in, int n_rows, float* out) noexcept {
    if (w == nullptr || xq8 == nullptr || out == nullptr || n_in <= 0 || n_rows <= 0 || (n_in % kQK) != 0) return false;
#ifdef HYPER_Q5K8_AVX2
    if (!supported(kTypeQ5K)) return false;
    const int nblocks = n_in / kQK;
    const size_t row_bytes = (size_t) nblocks * kQ5KBlockBytes;
    const BlockQ8K* y = (const BlockQ8K*) xq8;
    for (int r0 = 0; r0 < n_rows; r0 += 8) {
        const int nt = std::min(8, n_rows - r0);
        rows_avx2_dispatch(w + (size_t) r0 * row_bytes, row_bytes, nblocks, nt, y, out + r0);
    }
    return true;
#else
    return false;   // this build has no /arch:AVX2 translation unit: ggml-cpu's vec_dot stays
#endif
}

}  // namespace cpu_q5k
}  // namespace hyper
