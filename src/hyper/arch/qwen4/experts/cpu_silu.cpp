// src/hyper/arch/qwen4/experts/cpu_silu.cpp - the AVX2 vector silu epilogue (see the header).
//
// Arithmetic: silu(g) = g / (1 + exp(-g)).  exp(x) for x in [-87, 87] (the clamp below): k =
// round(x * log2e), r = x - k*ln2_hi - k*ln2_lo (|r| <= ln2/2), exp(r) by a degree-9 FMA Horner in r
// (Taylor terms 1/0!..1/9!, error ~1e-10 at |r| = 0.347), scaled by 2^k built as an exponent field.
// The division is _mm256_rcp_ps refined by two Newton steps.  The clamp is what keeps the extremes
// honest: g large positive gives exp(-87) ~ 1.6e-38 and silu = g exactly in float; g large negative
// gives silu ~ g * 1.6e-38, against the scalar's g/(1+inf) = -0 - an absolute difference under
// |g| * 2e-38, measured by the host test over a swept range including both saturations.
#include "cpu_silu.hpp"

#include <cmath>
#include <cstdlib>

#if defined(__AVX2__) || defined(_M_AVX2)
#define HYPER_SILU_AVX2 1
#include <immintrin.h>
#endif

namespace hyper {
namespace cpu_silu {
namespace {

#ifdef HYPER_SILU_AVX2

// exp(x) for x already clamped to [-87, 87]: 2^k * p(r), k = round(x*log2e), |r| <= ln2/2.
inline __m256 exp_ps_87(__m256 x) {
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256i k = _mm256_cvtps_epi32(_mm256_mul_ps(x, log2e));   // round to nearest
    const __m256 kf = _mm256_cvtepi32_ps(k);
    // ln2 split (Cody-Waite): hi carries the top bits, lo the rest, so r keeps full float accuracy.
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187045e-06f);
    __m256 r = _mm256_fnmadd_ps(kf, ln2_hi, x);
    r = _mm256_fnmadd_ps(kf, ln2_lo, r);
    // Horner, Taylor coefficients 1/9! .. 1/0!.
    __m256 p = _mm256_set1_ps(2.7557319203985893e-06f);              // 1/9!
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(2.4801587301587300e-05f));   // 1/8!
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.9841269841269841e-04f));   // 1/7!
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3888888888888889e-03f));   // 1/6!
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3333333333333333e-03f));   // 1/5!
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1666666666666667e-02f));   // 1/4!
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666666666666667e-01f));   // 1/3!
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000000000000000e-01f));   // 1/2!
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));                      // 1/1!
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));                      // 1/0!
    // 2^k: (k + 127) in the exponent field.  |k| <= 126 here, so the scale is a normal float.
    const __m256i ebits = _mm256_slli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(127)), 23);
    const __m256 scale = _mm256_castsi256_ps(ebits);
    return _mm256_mul_ps(p, scale);
}

// silu(g) * u, eight at a time.  exp argument clamped to [-87, 87] before the polynomial (above).
inline __m256 silu_mul_ps(__m256 g, __m256 u) {
    const __m256 x = _mm256_min_ps(_mm256_max_ps(_mm256_set1_ps(-87.0f), _mm256_sub_ps(_mm256_setzero_ps(), g)),
                                   _mm256_set1_ps(87.0f));
    const __m256 e = exp_ps_87(x);
    const __m256 denom = _mm256_add_ps(_mm256_set1_ps(1.0f), e);
    // Reciprocal with two Newton refinements (2 - d*r), each an FMA: ~1 ulp end to end.
    __m256 inv = _mm256_rcp_ps(denom);
    inv = _mm256_mul_ps(inv, _mm256_fnmadd_ps(denom, inv, _mm256_set1_ps(2.0f)));
    inv = _mm256_mul_ps(inv, _mm256_fnmadd_ps(denom, inv, _mm256_set1_ps(2.0f)));
    return _mm256_mul_ps(_mm256_mul_ps(g, inv), u);
}

#endif  // HYPER_SILU_AVX2

}  // namespace

extern "C" bool hyper_cpu_avx2_ok(void) noexcept;

bool enabled() noexcept {
    static const bool on = parse_armed(std::getenv("HYPER_QWEN4_CPU_SILU_VEC"));
    return on;
}

bool supported() noexcept {
#ifdef HYPER_SILU_AVX2
    static const bool cpu_ok = hyper_cpu_avx2_ok();
    return cpu_ok;
#else
    return false;   // this build has no /arch:AVX2 translation unit: the scalar std::exp stays
#endif
}

bool silu_mul_avx2(const float* gate, const float* up, float* out, int n) noexcept {
    if (gate == nullptr || up == nullptr || out == nullptr || n <= 0) return false;
#ifdef HYPER_SILU_AVX2
    if (!supported()) return false;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 g = _mm256_loadu_ps(gate + i);
        const __m256 u = _mm256_loadu_ps(up + i);
        _mm256_storeu_ps(out + i, silu_mul_ps(g, u));
    }
    // The tail is the scalar reference expression itself, byte for byte.
    for (; i < n; ++i) out[i] = gate[i] / (1.f + std::exp(-gate[i])) * up[i];
    return true;
#else
    return false;   // this build has no /arch:AVX2 translation unit: the scalar std::exp stays
#endif
}

}  // namespace cpu_silu
}  // namespace hyper
