// tests/quality/quant_roundtrip_test.cpp - the two cache formats round-trip inside the error the
// block stores, on data a fixed seed makes reproducible.
//
// These are the reference algorithms the kernels are transcribed from (ggml q4_0 and q8_0).  A
// change to the nibble order, the signed scale or the clamp shows up here before it shows up as a
// model answering worse than it did yesterday.
#include "../lib/check.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace strata::test;

namespace {

struct Lcg {
    uint32_t s = 0x12345678u;
    float next() {                       // uniform in [-1, 1)
        s = s * 1664525u + 1013904223u;
        return (float) ((double) (s >> 8) / (double) (1u << 24) * 2.0 - 1.0);
    }
};

// ggml q4_0: the block scale is the signed value of largest magnitude divided by -8, a value is
// (nibble - 8) * d, and the nibble is round(x / d) + 8 clamped to 0..15.
struct Q4Block {
    float d = 0;
    uint8_t q[16] = {};
};

Q4Block q4_quantize(const float* x) {
    Q4Block b;
    float max = 0;
    for (int i = 0; i < 32; ++i)
        if (std::fabs(x[i]) > std::fabs(max)) max = x[i];
    b.d = max / -8.0f;
    const float id = b.d != 0 ? 1.0f / b.d : 0.0f;
    for (int i = 0; i < 32; ++i) {
        int q = (int) std::lrintf(x[i] * id) + 8;
        if (q < 0) q = 0;
        if (q > 15) q = 15;
        if (i & 1) b.q[i / 2] |= (uint8_t) (q << 4);
        else b.q[i / 2] = (uint8_t) q;
    }
    return b;
}

float q4_value(const Q4Block& b, int i) {
    const uint8_t byte = b.q[i / 2];
    const int q = (i & 1) ? (byte >> 4) : (byte & 0x0F);
    return (float) (q - 8) * b.d;
}

// ggml q8_0: d = amax / 127, a value is round(x / d) * d, clamped to -128..127.
struct Q8Block {
    float d = 0;
    int8_t q[32] = {};
};

Q8Block q8_quantize(const float* x) {
    Q8Block b;
    float amax = 0;
    for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[i]));
    b.d = amax / 127.0f;
    const float id = b.d != 0 ? 1.0f / b.d : 0.0f;
    for (int i = 0; i < 32; ++i) {
        int q = (int) std::lrintf(x[i] * id);
        if (q < -128) q = -128;
        if (q > 127) q = 127;
        b.q[i] = (int8_t) q;
    }
    return b;
}

float q8_value(const Q8Block& b, int i) { return (float) b.q[i] * b.d; }

}  // namespace

int main() {
    Lcg rng;

    double q4_worst = 0, q8_worst = 0, q4_mean = 0, q8_mean = 0;
    int blocks = 0;
    for (int b = 0; b < 400; ++b) {
        float x[32];
        for (float& v : x) v = rng.next();
        const Q4Block q4 = q4_quantize(x);
        const Q8Block q8 = q8_quantize(x);
        for (int i = 0; i < 32; ++i) {
            const double e4 = std::fabs((double) x[i] - q4_value(q4, i));
            const double e8 = std::fabs((double) x[i] - q8_value(q8, i));
            // q4_0's 16 levels run from -8d to +7d, so the value opposite the block's extreme is
            // clipped and its error can reach one step.  q8_0 is symmetric and stays inside half.
            check(e4 <= std::fabs((double) q4.d) + 1e-6, "q4_0 error is inside one step");
            check(e8 <= std::fabs((double) q8.d) * 0.5 + 1e-6, "q8_0 error is inside half a step");
            q4_worst = std::fmax(q4_worst, e4);
            q8_worst = std::fmax(q8_worst, e8);
            q4_mean += e4;
            q8_mean += e8;
        }
        ++blocks;
    }
    const double n = (double) blocks * 32;
    q4_mean /= n;
    q8_mean /= n;

    // The clip is the reason q4_0 cannot promise half a step: an explicit block proves it.
    {
        float x[32];
        for (float& v : x) v = 1.0f;                 // all positive: the extreme is +1
        const Q4Block q4 = q4_quantize(x);
        float mixed[32];
        for (float& v : mixed) v = 1.0f;
        mixed[0] = -1.0f;                            // the opposite extreme, clipped to 7d
        const Q4Block clipped = q4_quantize(mixed);
        // The block extreme is the -1 at index 0, so the +1 at index 1 is what clips.
        check(std::fabs(q4_value(clipped, 1) - 1.0f) > std::fabs((double) clipped.d) * 0.5,
              "the opposite extreme is clipped, not rounded");
    }

    // q8_0 is the finer cache, by roughly the ratio of their step sizes (15 vs 254 levels).
    check(q8_mean < q4_mean, "q8_0's mean error is smaller than q4_0's");
    check(q8_worst < q4_worst, "q8_0's worst error is smaller than q4_0's");
    check(q4_mean / q8_mean > 8.0 && q4_mean / q8_mean < 32.0, "the mean error ratio is the level ratio, roughly");

    // A constant block is exact in both formats: the scale is chosen so the level lands on the value.
    {
        float x[32];
        for (float& v : x) v = 0.25f;
        const Q4Block q4 = q4_quantize(x);
        for (int i = 0; i < 32; ++i) check_near(q4_value(q4, i), 0.25, 1e-7, "a constant block is exact in q4_0");
        const Q8Block q8 = q8_quantize(x);
        for (int i = 0; i < 32; ++i) check_near(q8_value(q8, i), 0.25, 1e-7, "a constant block is exact in q8_0");
    }

    // An all-zero block must not divide by zero: the scale is zero and every value is zero.
    {
        float x[32] = {};
        const Q4Block q4 = q4_quantize(x);
        check(q4.d == 0.0f, "a zero block has a zero scale");
        check(!std::isnan(q4_value(q4, 3)), "a zero block dequantizes without a NaN");
        const Q8Block q8 = q8_quantize(x);
        check(q8.d == 0.0f, "a zero q8_0 block has a zero scale");
        check(!std::isnan(q8_value(q8, 3)), "a zero q8_0 block dequantizes without a NaN");
    }

    // A block that is all one sign keeps the signed scale, and the sign is not lost.
    {
        float x[32];
        for (int i = 0; i < 32; ++i) x[i] = -0.5f;
        const Q4Block q4 = q4_quantize(x);
        check(q4.d > 0.0f, "an all-negative block takes a positive step");
        for (int i = 0; i < 32; ++i) check_near(q4_value(q4, i), -0.5, 1e-7, "an all-negative block is exact");
    }

    return report("quant_roundtrip");
}
