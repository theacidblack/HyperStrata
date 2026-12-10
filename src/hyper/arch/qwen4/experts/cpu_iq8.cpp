// src/hyper/arch/qwen4/experts/cpu_iq8.cpp - the 8-row Q4_K host expert kernel (see the header).
//
// Arithmetic: a Q4_K weight block is w = d*sc*q4 - dmin*m over eight 32-value sub-blocks.  The dot with a Q8_K
// activation sub-block a is  yd*d*sc*sum(q4*a) - yd*dmin*m*sum(a), yd the Q8_K block scale (ggml folds it in).
// The SIMD path decodes the 128 packed nibbles and the
// 8 sub-block scales/mins of a block once, then runs up to eight activation rows over them.  Integer sums are
// exact; the only float work is the per-sub-block scale and the accumulator, exactly as ggml-cpu's vec_dot has it.
#include "cpu_iq8.hpp"

#include "ggml.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#if defined(__AVX2__) || defined(_M_AVX2)
#define HYPER_Q4K8_AVX2 1
#include <immintrin.h>
#endif

namespace hyper {
namespace cpu_q4k8 {
namespace {

// The GGUF bytes of one Q4_K block (144) and one Q8_K block (292).  Declared here rather than included from
// ggml-quants.h: only the first 2 + 12 + 128 bytes of Q4_K and the d/qs of Q8_K are read, and that layout is fixed.
struct BlockQ4K {
    uint16_t d;        // super-block scale, fp16
    uint16_t dmin;     // super-block min scale, fp16
    uint8_t scales[12];  // 6-bit sub-block scales and mins, packed
    uint8_t qs[128];     // 256 four-bit quants
};

struct BlockQ8K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};

static_assert(sizeof(BlockQ4K) == 144, "Q4_K block must be 144 bytes");
static_assert(sizeof(BlockQ8K) == 292, "Q8_K block must be 292 bytes");

// ggml's 6-bit unpack: sub-block j's scale byte and min byte.
inline void scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (uint8_t) ((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

float dot_one(const BlockQ4K* b, const BlockQ8K* y, int nblocks) {
    float acc = 0.f;
    for (int i = 0; i < nblocks; ++i) {
        // C0 fix (2026-12-10): scales are per-block, and ggml folds the Q8_K block scale y[i].d into
        // every sub-block dot (d = y->d * xd there). Both were dropped (d read once before the loop).
        const BlockQ4K* wb = b + i;
        const float d = ggml_fp16_to_fp32(wb->d) * y[i].d;
        const float dmin = ggml_fp16_to_fp32(wb->dmin) * y[i].d;
        const int8_t* a = y[i].qs;
        for (int j = 0; j < 4; ++j) {
            const uint8_t* q = wb->qs + 32 * j;
            for (int half = 0; half < 2; ++half) {
                const int s = 2 * j + half;
                uint8_t sc = 0, mn = 0;
                scale_min_k4(s, wb->scales, sc, mn);
                int sumi = 0, sumq = 0;
                const int8_t* av = a + 64 * j + 32 * half;
                for (int k = 0; k < 32; ++k) {
                    const int qv = half ? ((q[k] >> 4) & 15) : (q[k] & 15);
                    sumi += qv * av[k];
                    sumq += av[k];
                }
                acc += d * (float) sc * (float) sumi - dmin * (float) mn * (float) sumq;
            }
        }
    }
    return acc;
}

void dot_rows_scalar_impl(int n, int m, float* out, const uint8_t* w_row, const void* const* act_rows) {
    const int nblocks = n / kQK;
    for (int k = 0; k < m; ++k) {
        const BlockQ8K* y = (const BlockQ8K*) act_rows[k];
        out[k] = dot_one((const BlockQ4K*) w_row, y, nblocks);
    }
}

#ifdef HYPER_Q4K8_AVX2

inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

template <int NT>
void dot_rows_avx2(const uint8_t* w_row, int nblocks, const BlockQ8K* const* y, float* out) {
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m256i one8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();

    for (int i = 0; i < nblocks; ++i) {
        const BlockQ4K* b = (const BlockQ4K*) (w_row + (size_t) i * 144);
        const float d = ggml_fp16_to_fp32(b->d);
        const float dmin = ggml_fp16_to_fp32(b->dmin);
        uint8_t sc8[8], mn8[8];
        for (int s = 0; s < 8; ++s) scale_min_k4(s, b->scales, sc8[s], mn8[s]);

        for (int j = 0; j < 4; ++j) {
            const __m256i qb = _mm256_loadu_si256((const __m256i*) (b->qs + 32 * j));
            const __m256i lo = _mm256_and_si256(qb, m4);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);
            for (int half = 0; half < 2; ++half) {
                const int s = 2 * j + half;
                const __m256i q4 = half ? hi : lo;
                // The sub-block scale and min are applied ONCE, in the float multiply below (dxv = d*sc,
                // dmv = dmin*mn), which is the order the scalar reference uses.  Folding sc/mn into the
                // integer madd here as well would apply them twice and turn every dot into d*sc*d*sc*sum.
                const int off = 64 * j + 32 * half;
                for (int t = 0; t < NT; ++t) {
                    // C0 fix: y[t][i].d is per-row-per-block (ggml's d = y->d * xd); it cannot hoist out of t.
                    const float yd = y[t][i].d;
                    const __m256 dxv = _mm256_set1_ps(yd * d * (float) sc8[s]);
                    const __m256 dmv = _mm256_set1_ps(yd * dmin * (float) mn8[s]);
                    const __m256i q8 = _mm256_loadu_si256((const __m256i*) (y[t][i].qs + off));
                    const __m256i sumi = _mm256_madd_epi16(_mm256_maddubs_epi16(q4, q8), ones16);
                    const __m256i sumq = _mm256_madd_epi16(_mm256_maddubs_epi16(one8, q8), ones16);
                    accf[t] = _mm256_fmadd_ps(dxv, _mm256_cvtepi32_ps(sumi), accf[t]);
                    accf[t] = _mm256_fnmadd_ps(dmv, _mm256_cvtepi32_ps(sumq), accf[t]);
                }
            }
        }
    }
    for (int t = 0; t < NT; ++t) out[t] = hsum8(accf[t]);
}

void dot_rows_avx2_dispatch(int nblocks, int m, float* out, const uint8_t* w_row, const BlockQ8K* const* y) {
    switch (m) {
        case 1: dot_rows_avx2<1>(w_row, nblocks, y, out); break;
        case 2: dot_rows_avx2<2>(w_row, nblocks, y, out); break;
        case 3: dot_rows_avx2<3>(w_row, nblocks, y, out); break;
        case 4: dot_rows_avx2<4>(w_row, nblocks, y, out); break;
        case 5: dot_rows_avx2<5>(w_row, nblocks, y, out); break;
        case 6: dot_rows_avx2<6>(w_row, nblocks, y, out); break;
        case 7: dot_rows_avx2<7>(w_row, nblocks, y, out); break;
        default: dot_rows_avx2<8>(w_row, nblocks, y, out); break;
    }
}

#endif  // HYPER_Q4K8_AVX2

}  // namespace

extern "C" bool hyper_cpu_avx2_ok(void) noexcept;

bool enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("HYPER_QWEN4_CPU_Q4K8");
        if (v == nullptr || v[0] == '\0') return kEnvCpuQ4k8Default;   // one constant, never a literal
        return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "no") == 0);
    }();
    return on;
}

bool supported(int type) noexcept {
#ifdef HYPER_Q4K8_AVX2
    if (type != kTypeQ4K) return false;
    static const bool cpu_ok = hyper_cpu_avx2_ok();
    return cpu_ok;
#else
    (void) type;
    return false;   // this build has no /arch:AVX2 translation unit: ggml-cpu's vec_dot stays
#endif
}

void dot_rows_scalar(int type, int n, int m, float* out, const uint8_t* w_row, const void* const* act_rows) noexcept {
    if (type != kTypeQ4K || m <= 0 || n <= 0 || (n % kQK) != 0) return;
    dot_rows_scalar_impl(n, m, out, w_row, act_rows);
}

void dot_rows(int type, int n, int m, float* out, const uint8_t* w_row, const void* const* act_rows) noexcept {
    if (type != kTypeQ4K || m <= 0 || n <= 0 || (n % kQK) != 0) return;
    if (m > 8) m = 8;
#ifdef HYPER_Q4K8_AVX2
    if (supported(type)) {
        const BlockQ8K* y[8];
        for (int t = 0; t < m; ++t) y[t] = (const BlockQ8K*) act_rows[t];
        dot_rows_avx2_dispatch(n / kQK, m, out, w_row, y);
        return;
    }
#endif
    dot_rows_scalar_impl(n, m, out, w_row, act_rows);
}

}  // namespace cpu_q4k8
}  // namespace hyper
