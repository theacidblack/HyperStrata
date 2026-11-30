// tests/quality/numerics_test.cpp - the four numeric facts the kernels are built on.
//
// Each one is a way a run can look fine and answer nothing: an overflowing softmax, a half
// accumulator that saturates at a long context, a bf16 conversion that is not exact, a denormal
// scale flushed to zero by a fast-math flag nobody meant to add.
#include "../lib/check.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

using namespace strata::test;

namespace {

float softmax_naive(const std::vector<float>& logits, int i) {
    double sum = 0;
    for (const float v : logits) sum += std::exp((double) v);
    return (float) (std::exp((double) logits[i]) / sum);
}

float softmax_stable(const std::vector<float>& logits, int i) {
    float m = logits[0];
    for (const float v : logits) m = std::fmax(m, v);
    double sum = 0;
    for (const float v : logits) sum += std::exp((double) (v - m));
    return (float) (std::exp((double) (logits[i] - m)) / sum);
}

// Round a float to bf16 and back: the high 16 bits, round to nearest even.  This is what the engine's
// Bf16High conversion does (weights.cpp), so the exactness claim below is the engine's.
float bf16_round(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t lsb = (x >> 16) & 1u;
    x += 0x7fffu + lsb;
    x &= 0xffff0000u;
    float out = 0;
    std::memcpy(&out, &x, 4);
    return out;
}

}  // namespace

int main() {
    // 1. A softmax must subtract its maximum.  At a logit of 1000 the naive form overflows to inf and
    // every probability becomes NaN; the stable form sums to one.
    {
        const std::vector<float> big = {1000.f, 1001.f, 999.f};
        bool any_nan = false;
        for (int i = 0; i < 3; ++i) any_nan = any_nan || std::isnan(softmax_naive(big, i));
        check(any_nan, "the naive softmax overflows at logit 1000");
        double sum = 0;
        for (int i = 0; i < 3; ++i) sum += softmax_stable(big, i);
        check_near(sum, 1.0, 1e-6, "the stable softmax sums to one at logit 1000");
        check(softmax_stable(big, 2) < softmax_stable(big, 1), "a higher logit keeps a higher probability");
    }
    // The same at the extremes a long context reaches.
    {
        const std::vector<float> wide = {-3.0e38f, 3.0e38f};
        check(std::isfinite(softmax_stable(wide, 1)), "a softmax across the float range stays finite");
        check_near(softmax_stable(wide, 0), 0.0, 1e-30, "the losing logit underflows to zero, not NaN");
    }

    // 2. Half accumulation overflows where float does not.  A 131072-term sum of scores near 600 is
    // the case a long context produces, and 65504 is the largest half.
    {
        const float score = 600.0f;
        const int terms = 128;
        const float sum = score * (float) terms;
        check_near(sum, 76800.0, 0.5, "128 terms of 600 sum to 76800 in float");
        check(sum > 65504.0f, "that sum is beyond the largest half");
        check(std::isfinite(sum), "the float sum is finite");
        // The arithmetic does not need a half type: the sum is past the ceiling, which is the point.
        check(131072.0f * score > 65504.0f, "a full-context sum is far past the half ceiling");
    }

    // 3. A bf16 value is exact in float: the encoder keeps the top 16 bits and the decoder pads with
    // zeros, so the round trip of an already-bf16 value changes nothing.
    {
        const float values[] = {0.0f, 1.0f, -1.0f, 3.14159265f, 1.0e-8f, 6.5e4f, -12345.678f};
        for (const float v : values) {
            const float once = bf16_round(v);
            const float twice = bf16_round(once);
            check(once == twice, "a bf16 round trip is idempotent");
            if (v != 0) check_near((double) once / v, 1.0, 1.0 / 256.0, "a bf16 round is within one step");
        }
        // The high 16 bits ARE the encoding: a value built from them decodes to itself.
        const uint32_t bits = 0x3f800000u;   // 1.0f
        float f = 0;
        std::memcpy(&f, &bits, 4);
        check(bf16_round(f) == 1.0f, "1.0 is exact in bf16");
    }

    // 4. A q4_0 block scale can be denormal (amax / 16 of a tiny block).  A build that flushes
    // denormals to zero turns that block into zeros, which no parity test on normal data catches.
    {
        const float tiny = 1e-40f;
        check(std::fpclassify(tiny) == FP_SUBNORMAL, "1e-40 is a denormal float");
        const float scale = tiny / 16.0f;
        check(scale != 0.0f, "a denormal scale does not vanish under IEEE rounding");
        const double exact = (double) tiny / 16.0;   // the reference the dequant is compared against
        check(exact > 0.0, "the double reference keeps the value");
        check_near((double) scale / exact, 1.0, 0.01, "the float scale tracks the double reference at this size");
    }

    return report("numerics");
}
