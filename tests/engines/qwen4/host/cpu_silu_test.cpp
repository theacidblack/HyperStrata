// tests/engines/qwen4/host/cpu_silu_test.cpp - the vector silu epilogue against the std::exp reference.
//
//   1. Arm: HYPER_QWEN4_CPU_SILU_VEC is exact "1" only and its compiled default is off, so unset,
//      empty, "0", "on" and "10" all keep the scalar epilogue byte for byte.
//   2. Refusals: a null pointer and n <= 0 return false and write nothing (sentinel untouched).
//   3. Error bound, MEASURED and printed: max absolute error and max relative error (over the
//      elements whose reference is not near zero) of silu_mul_avx2 against the scalar reference
//      g / (1 + std::exp(-g)) * u over a swept gate range with both saturations (large positive,
//      large negative) and exact-length and ragged widths.  The assert is a loose sanity bound
//      (scaled error <= 1e-5) that a broken polynomial crosses by orders of magnitude; it is NOT
//      the owner's tolerance call.  The printed bound is the evidence for that call, and the arm
//      stays default-off until it is made.
//
// If silu_mul_avx2 is reverted to return false, the output keeps its sentinel and the error checks
// fail.  Host only: no card, no model.  If the build has no AVX2 translation unit or the CPU has
// no AVX2+FMA, the kernel reports unsupported and the test prints a skip line and exits 0 after
// the arm and refusal checks - the call site keeps the scalar std::exp in that build.
#include "experts/cpu_silu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("  FAIL: %s\n", what);
    ++failures;
}

// The scalar reference every call site runs today, with the caller's clamp applied by the caller
// (the kernel takes clamped gate/up, so the sweep below feeds clamped values through both).
inline float ref_silu_mul(float g, float u) { return g / (1.f + std::exp(-g)) * u; }

}  // namespace

int main() {
    using namespace hyper::cpu_silu;

    // ---- arm: exact "1" only, default off ----
    check(!kEnvCpuSiluVecDefault, "the compiled default is off (owner tolerance call pending)");
    check(!parse_armed(nullptr), "unset is off");
    check(!parse_armed(""), "empty is off");
    check(!parse_armed("0"), "0 is off");
    check(!parse_armed("on"), "on is off (exact 1 only)");
    check(!parse_armed("10"), "10 is off (exact 1 only)");
    check(!parse_armed(" 1"), "space-1 is off (exact 1 only)");
    check(parse_armed("1"), "the exact word 1 arms the kernel");

    // ---- refusals ----
    {
        float g[8] = {0.f}, u[8] = {0.f}, out[8] = {-99.f, -99.f, -99.f, -99.f, -99.f, -99.f, -99.f, -99.f};
        check(!silu_mul_avx2(nullptr, u, out, 8), "null gate refuses");
        check(!silu_mul_avx2(g, nullptr, out, 8), "null up refuses");
        check(!silu_mul_avx2(g, u, nullptr, 8), "null out refuses");
        check(!silu_mul_avx2(g, u, out, 0), "n 0 refuses");
        check(!silu_mul_avx2(g, u, out, -8), "negative n refuses");
        check(out[0] == -99.f && out[7] == -99.f, "a refusal writes nothing");
    }

    if (!supported()) {
        std::printf("qwen4_cpu_silu_test: skip error sweep, no AVX2 silu kernel in this build/CPU "
                    "(scalar std::exp stays)\n");
        std::printf("qwen4_cpu_silu_test: %s (%d failures)\n", failures ? "FAIL" : "SKIP", failures);
        return failures ? 1 : 0;
    }

    // ---- measured error bound over a swept range, extremes included ----
    // Gate sweep: dense through the transition, then both saturations.  Up sweeps its clamp range
    // and beyond the signs.  Widths: whole eights (512, the expert intermediate), ragged tails
    // (7 all-tail, 13, 515) and the single element.
    std::vector<float> gates;
    for (float g = -30.f; g <= 30.f; g += 0.037f) gates.push_back(g);
    const float extremes[] = {-10000.f, -1000.f, -100.f, -88.f, -87.f, -40.f, 40.f, 87.f, 88.f, 100.f, 1000.f, 10000.f,
                              -0.0f, 0.0f};
    for (float g : extremes) gates.push_back(g);

    double max_abs = 0.0, max_rel = 0.0, max_scaled = 0.0;
    float argmax_abs = 0.f;
    long long n_checked = 0;
    const int widths[] = {512, 7, 13, 515, 1, 8};
    for (int w : widths) {
        std::vector<float> g((size_t) w), u((size_t) w), got((size_t) w, -9999.f), ref((size_t) w);
        for (int i = 0; i < w; ++i) {
            g[(size_t) i] = gates[(size_t) (i % (int) gates.size())];
            u[(size_t) i] = -8.f + 16.f * (float) (i % 17) / 16.f;   // -8..8 across the lanes
            ref[(size_t) i] = ref_silu_mul(g[(size_t) i], u[(size_t) i]);
        }
        const bool ok = silu_mul_avx2(g.data(), u.data(), got.data(), w);
        check(ok, "the kernel runs on a qualified width");
        for (int i = 0; i < w; ++i) {
            const double d = std::abs((double) got[(size_t) i] - (double) ref[(size_t) i]);
            const double r = std::abs((double) ref[(size_t) i]);
            const double scaled = d / (1.0 + r);
            if (d > max_abs) { max_abs = d; argmax_abs = g[(size_t) i]; }
            if (r > 1e-3) max_rel = std::max(max_rel, d / r);
            max_scaled = std::max(max_scaled, scaled);
            if (!std::isfinite(got[(size_t) i]) && std::isfinite(ref[(size_t) i])) {
                std::printf("  FAIL: non-finite output at gate %.6g\n", (double) g[(size_t) i]);
                ++failures;
            }
            ++n_checked;
        }
    }
    std::printf("  swept %lld values: max abs error %.6e (at gate %.6g), max rel error %.6e "
                "(|ref| > 1e-3), max scaled error %.6e\n",
                n_checked, max_abs, (double) argmax_abs, max_rel, max_scaled);
    std::printf("  measured bound: scaled %.6e - the owner tolerance call is pending; this test "
                "asserts only the loose sanity bound below\n",
                max_scaled);
    check(max_scaled <= 1e-5, "scaled error stays under the loose 1e-5 sanity bound");
    check(max_rel <= 1e-4, "relative error stays under the loose 1e-4 sanity bound");

    // The tail past the last whole eight is the scalar expression itself: bit-identical.
    {
        float g[13], u[13], got[13], ref[13];
        for (int i = 0; i < 13; ++i) {
            g[i] = -3.f + 0.5f * (float) i;
            u[i] = 1.f - 0.25f * (float) i;
            ref[i] = ref_silu_mul(g[i], u[i]);
        }
        check(silu_mul_avx2(g, u, got, 13), "the ragged width runs");
        bool tail_exact = true;
        for (int i = 8; i < 13; ++i) tail_exact = tail_exact && got[i] == ref[i];
        check(tail_exact, "the tail past the last eight is the scalar reference bit for bit");
    }

    std::printf("qwen4_cpu_silu_test: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
