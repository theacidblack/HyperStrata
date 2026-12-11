// tests/engines/qwen4/host/cpu_quant_test.cpp - the vector Q8_K quantizer against ggml's scalar reference.
//
//   1. Arm: HYPER_QWEN4_CPU_QUANT_VEC is exact "1" only and its compiled default is off, so unset,
//      empty, "0", "on" and "10" all keep ggml's from_float byte for byte.
//   2. Refusals: a null pointer, n <= 0 and n not a whole number of 256-blocks return false and
//      write nothing (sentinel untouched).
//   3. Code diff, MEASURED and printed: quantize_q8k_avx2 against a scalar transcription of ggml's
//      quantize_row_q8_K_ref (nearest_int's magic add, the first-max sign rule, iscale = -127/max,
//      d = 1/iscale, a zero block's d = 0 / zero qs / bsums unwritten) over swept rows: all-zero,
//      .5 ties, first-max sign ties, denormals and extremes.  Both buffers are prefilled with the
//      same sentinel, so the whole 292-byte block (d, qs, bsums) is compared.  The finite rows are
//      asserted bit-identical; the NaN/Inf rows are printed only - activations at the call sites
//      are finite (a clamped silu row, an RMS-normed x), and a NaN payload path could differ
//      between compilers without touching any real row.  The printed max code diff is the evidence
//      for the owner tolerance call, and the arm stays default-off until it is made.
//
// If quantize_q8k_avx2 is reverted to return false, the output keeps its sentinel and the byte
// checks fail.  Host only: no card, no model.  If the build has no AVX2 translation unit or the CPU
// has no AVX2+FMA, the kernel reports unsupported and the test prints a skip line and exits 0 after
// the arm and refusal checks - the call sites keep ggml's from_float in that build.
#include "experts/cpu_quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("  FAIL: %s\n", what);
    ++failures;
}

// ggml's nearest_int (ggml-quants.c), scalar: the magic add is the rounding.
int nearest_int_ref(float fval) {
    const float val = fval + 12582912.0f;
    int i;
    std::memcpy(&i, &val, 4);
    return (i & 0x007fffff) - 0x00400000;
}

// ggml's quantize_row_q8_K_ref (ggml-quants.c), scalar transcription, one row of whole blocks.
void quantize_ref(const float* x, uint8_t* y, int n) {
    const int kQk = 256;
    for (int b = 0; b < n / kQk; ++b, x += kQk, y += 292) {
        float max = 0.f, amax = 0.f;
        for (int j = 0; j < kQk; ++j) {
            const float ax = std::fabs(x[j]);
            if (ax > amax) { amax = ax; max = x[j]; }   // strictly greater: ties keep the FIRST maximum
        }
        if (!amax) {                                    // d = 0, qs = 0, bsums unwritten (the reference)
            const float d = 0.f;
            std::memcpy(y, &d, 4);
            std::memset(y + 4, 0, kQk);
            continue;
        }
        const float iscale = -127.f / max;
        int8_t* qs = (int8_t*) (y + 4);
        for (int j = 0; j < kQk; ++j) {
            const int v = nearest_int_ref(iscale * x[j]);
            qs[j] = (int8_t) std::min(127, v);
        }
        int16_t* bsums = (int16_t*) (y + 4 + kQk);
        for (int j = 0; j < kQk / 16; ++j) {
            int sum = 0;
            for (int ii = 0; ii < kQk / 16; ++ii) sum += qs[j * 16 + ii];
            bsums[j] = (int16_t) sum;
        }
        const float d = 1.f / iscale;
        std::memcpy(y, &d, 4);
    }
}

// A fixed-seed LCG row in [-scale, scale): the same bytes on every machine and stdlib.
std::vector<float> lcg_row(int n, float scale, uint32_t seed) {
    std::vector<float> x((size_t) n);
    uint32_t s = seed;
    for (int j = 0; j < n; ++j) {
        s = s * 1664525u + 1013904223u;
        const float u = (float) (s >> 8) / 16777216.f;   // [0, 1)
        x[(size_t) j] = (2.f * u - 1.f) * scale;
    }
    return x;
}

struct Case {
    const char* name;
    std::vector<float> x;
    bool degenerate;   // NaN/Inf rows: measured and printed, not asserted (see the header note)
};

std::vector<Case> make_cases(int n, uint32_t seed) {
    const int kQk = 256;
    std::vector<Case> cs;
    auto add = [&](const char* name, std::vector<float> x, bool degenerate = false) {
        cs.push_back({name, std::move(x), degenerate});
    };
    add("lcg-normal", lcg_row(n, 1.f, seed));
    add("lcg-scaled-1e4", lcg_row(n, 1e4f, seed + 1));
    add("lcg-scaled-1e-3", lcg_row(n, 1e-3f, seed + 2));
    add("lcg-scaled-1e30", lcg_row(n, 1e30f, seed + 3));
    add("lcg-denormal-1e-40", lcg_row(n, 1e-40f, seed + 4));
    add("all-zero", std::vector<float>((size_t) n, 0.f));
    {   // every other block zero, between random ones
        std::vector<float> x = lcg_row(n, 1.f, seed + 5);
        for (int b = 0; b < n / kQk; b += 2)
            std::fill(x.begin() + (size_t) b * kQk, x.begin() + (size_t) (b + 1) * kQk, 0.f);
        add("zero-blocks-between", std::move(x));
    }
    {   // one value a block
        std::vector<float> x((size_t) n, 0.f);
        for (int j = 0; j < n; ++j) x[(size_t) j] = (j % kQk == 77) ? 1.f : 0.f;
        add("one-hot", std::move(x));
    }
    {   // the largest magnitude twice, opposite signs: the FIRST one's sign wins, both orders
        std::vector<float> a = lcg_row(n, 1.f, seed + 6), b = lcg_row(n, 1.f, seed + 6);
        for (int j = 0; j < n; ++j) {
            const int k = j % kQk;
            if (k == 3) { a[(size_t) j] = -5.f; b[(size_t) j] = 5.f; }
            if (k == 100) { a[(size_t) j] = 5.f; b[(size_t) j] = -5.f; }
        }
        add("first-max-neg-first", std::move(a));
        add("first-max-pos-first", std::move(b));
    }
    {   // exact .5 ties: a 127 max makes iscale exactly -1 (or +1), so the other products are
        // exact k+0.5 values and the magic add's tie rule decides them
        std::vector<float> a((size_t) n), b((size_t) n);
        for (int j = 0; j < n; ++j) {
            const int k = j % kQk;
            const float tie = (float) ((k * 37) % 253 - 126) + 0.5f;
            a[(size_t) j] = (k == 0) ? 127.f : ((k & 1) ? -tie : tie);
            b[(size_t) j] = (k == 0) ? -127.f : -a[(size_t) j];
        }
        add("ties-iscale-neg1", std::move(a));
        add("ties-iscale-pos1", std::move(b));
    }
    {   // the quantization grid itself
        std::vector<float> x((size_t) n);
        for (int j = 0; j < n; ++j) x[(size_t) j] = (float) ((j % 255) - 127) / 127.f;
        add("grid-127", std::move(x));
    }
    {   // extremes beside ordinary values
        std::vector<float> x = lcg_row(n, 1.f, seed + 7);
        for (int j = 0; j < n; ++j) x[(size_t) j] = (j % kQk == 9) ? 3e38f : x[(size_t) j] * 1e30f;
        add("extreme-3e38", std::move(x));
        std::vector<float> y = lcg_row(n, 1.f, seed + 8);
        for (int j = 0; j < n; ++j) y[(size_t) j] = (j % kQk == 9) ? -3e38f : y[(size_t) j];
        add("extreme-neg-3e38", std::move(y));
    }
    {   // constant rows, both signs
        add("constant-pos", std::vector<float>((size_t) n, 2.5f));
        add("constant-neg", std::vector<float>((size_t) n, -2.5f));
    }
    {   // NaN / Inf rows: printed only (see the header note)
        std::vector<float> a = lcg_row(n, 1.f, seed + 9);
        for (int j = 0; j < n; ++j) a[(size_t) j] = (j % kQk == 5) ? std::numeric_limits<float>::quiet_NaN() : a[(size_t) j];
        add("nan-in-row", std::move(a), true);
        std::vector<float> b = lcg_row(n, 1.f, seed + 10);
        for (int j = 0; j < n; ++j) b[(size_t) j] = (j % kQk == 5) ? std::numeric_limits<float>::infinity() : b[(size_t) j];
        add("inf-in-row", std::move(b), true);
        std::vector<float> c = lcg_row(n, 1.f, seed + 11);
        for (int j = 0; j < n; ++j) c[(size_t) j] = (j % kQk == 5) ? -std::numeric_limits<float>::infinity() : c[(size_t) j];
        add("neg-inf-in-row", std::move(c), true);
    }
    return cs;
}

}  // namespace

int main() {
    using namespace hyper::cpu_quant;

    // ---- arm: exact "1" only, default off ----
    check(!kEnvCpuQuantVecDefault, "the compiled default is off (owner tolerance call pending)");
    check(!parse_armed(nullptr), "unset is off");
    check(!parse_armed(""), "empty is off");
    check(!parse_armed("0"), "0 is off");
    check(!parse_armed("on"), "on is off (exact 1 only)");
    check(!parse_armed("10"), "10 is off (exact 1 only)");
    check(!parse_armed(" 1"), "space-1 is off (exact 1 only)");
    check(parse_armed("1"), "the exact word 1 arms the kernel");

    // ---- refusals ----
    {
        float x[256] = {0.f};
        uint8_t y[292];
        std::memset(y, 0xAB, sizeof(y));
        check(!quantize_q8k_avx2(nullptr, y, 256), "null x refuses");
        check(!quantize_q8k_avx2(x, nullptr, 256), "null y refuses");
        check(!quantize_q8k_avx2(x, y, 0), "n 0 refuses");
        check(!quantize_q8k_avx2(x, y, -256), "negative n refuses");
        check(!quantize_q8k_avx2(x, y, 255), "n not a whole block refuses");
        check(!quantize_q8k_avx2(x, y, 257), "n a block and one refuses");
        bool untouched = true;
        for (uint8_t v : y) untouched = untouched && v == 0xAB;
        check(untouched, "a refusal writes nothing");
    }

    if (!supported()) {
        std::printf("qwen4_cpu_quant_test: skip code-diff sweep, no AVX2 quantizer in this build/CPU "
                    "(ggml's from_float stays)\n");
        std::printf("qwen4_cpu_quant_test: %s (%d failures)\n", failures ? "FAIL" : "SKIP", failures);
        return failures ? 1 : 0;
    }

    // ---- measured code diff against the scalar reference, bytes compared whole ----
    long long codes_total = 0, codes_differ = 0, bytes_differ = 0, d_differ = 0;
    int max_code_diff = 0;
    long long deg_codes_differ = 0, deg_bytes_differ = 0;
    int deg_max_code_diff = 0;
    const int widths[] = {256, 512, 2048};
    uint32_t seed = 11;
    for (int w : widths) {
        const size_t bytes = (size_t) (w / 256) * 292;
        for (const Case& c : make_cases(w, seed)) {
            std::vector<uint8_t> want(bytes, 0xAB), got(bytes, 0xAB);
            quantize_ref(c.x.data(), want.data(), w);
            const bool ok = quantize_q8k_avx2(c.x.data(), got.data(), w);
            check(ok, "the kernel runs on a qualified width");
            long long cdiff = 0, bdiff = 0;
            int cmax = 0;
            bool ddiff = false;
            for (int b = 0; b < w / 256; ++b) {
                const uint8_t* wb = want.data() + (size_t) b * 292;
                const uint8_t* gb = got.data() + (size_t) b * 292;
                if (std::memcmp(wb, gb, 4) != 0) ddiff = true;
                for (int j = 0; j < 256; ++j) {
                    const int wc = (int) (int8_t) wb[4 + j], gc = (int) (int8_t) gb[4 + j];
                    cmax = std::max(cmax, std::abs(wc - gc));
                    if (wc != gc) ++cdiff;
                }
                for (int j = 0; j < 292; ++j) bdiff += wb[j] != gb[j];
            }
            if (c.degenerate) {
                deg_codes_differ += cdiff;
                deg_bytes_differ += bdiff;
                deg_max_code_diff = std::max(deg_max_code_diff, cmax);
                if (bdiff)
                    std::printf("  degenerate %s (n=%d): %lld bytes differ, %lld codes differ, max code diff %d\n",
                                c.name, w, bdiff, cdiff, cmax);
                continue;
            }
            codes_total += w;
            codes_differ += cdiff;
            bytes_differ += bdiff;
            d_differ += ddiff ? 1 : 0;
            max_code_diff = std::max(max_code_diff, cmax);
            if (bdiff) {
                std::printf("  FAIL: %s (n=%d): %lld bytes differ, %lld codes differ, max code diff %d\n",
                            c.name, w, bdiff, cdiff, cmax);
                ++failures;
            }
        }
        seed += 100;
    }
    std::printf("  swept %lld codes: %lld differ, max abs code diff %d, differing d blocks %lld, "
                "%lld bytes differ in all\n",
                codes_total, codes_differ, max_code_diff, d_differ, bytes_differ);
    std::printf("  NaN/Inf rows (printed only): %lld codes differ, max abs code diff %d, %lld bytes differ\n",
                deg_codes_differ, deg_max_code_diff, deg_bytes_differ);
    std::printf("  codes bit-identical to the scalar reference on the finite rows: %s\n",
                (codes_differ == 0 && bytes_differ == 0) ? "yes" : "no");
    check(max_code_diff == 0, "no quantized code differs from the scalar reference on the finite rows");
    check(bytes_differ == 0, "whole blocks (d, qs, bsums) are byte-identical on the finite rows");

    // The zero block both ways: d = 0, qs = 0, bsums left as the caller left them (the reference).
    {
        std::vector<float> x(256, 0.f);
        std::vector<uint8_t> got(292, 0xAB);
        check(quantize_q8k_avx2(x.data(), got.data(), 256), "the all-zero row runs");
        const float zero = 0.f;
        bool ok = std::memcmp(got.data(), &zero, 4) == 0;
        for (int j = 0; j < 256; ++j) ok = ok && got[4 + (size_t) j] == 0;
        for (int j = 0; j < 32; ++j) ok = ok && got[260 + (size_t) j] == 0xAB;   // bsums unwritten, as the reference
        check(ok, "the zero block is d=0, qs=0, bsums unwritten (the reference's bytes)");
    }

    std::printf("qwen4_cpu_quant_test: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
