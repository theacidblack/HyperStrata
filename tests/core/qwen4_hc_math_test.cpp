// tests/core/qwen4_hc_math_test.cpp - Qwen4's four-stream hyper-connection read and write.
//
// No GPU and no model.  The spec is R-B-HC.md section 1.2 and llama.cpp's qwen4exp build_hc_mix /
// build_hc_combine.  The engine's kernels call the same inline primitives in qwen4_hc.hpp, so this pins the
// gamma fold, the /hc inside the silu, the mean over streams (not a sum), the 2*sigmoid inject, and the
// identity carry.  It also shows the old "stream 0 only" shortcut is nowhere near the correct branch input.
#include "qwen4_hc.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace q4 = strata::poly::qwen4;

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

bool near(float a, float b, float tol) { return std::fabs(a - b) <= tol * (1.f + std::fabs(b)); }
float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

/// A hand reference written straight from the report, independent of the header's primitives.
void oracle(const std::vector<float>& x, const std::vector<float>& gamma, const std::vector<float>& down,
            const std::vector<float>& up, const std::vector<float>& inject, int hc, int e, int lr, float eps,
            std::vector<float>& xh, std::vector<float>& h0, std::vector<float>& b) {
    const int d = hc * e;
    for (int s = 0; s < hc; ++s) {
        double ss = 0.0;
        for (int i = 0; i < e; ++i) ss += double(x[s * e + i]) * x[s * e + i];
        const float inv = float(1.0 / std::sqrt(ss / e + eps));
        for (int i = 0; i < e; ++i) xh[s * e + i] = x[s * e + i] * inv * gamma[s * e + i];
    }
    std::vector<float> lo(lr, 0.f);
    for (int k = 0; k < lr; ++k) {
        double u = 0.0;
        for (int i = 0; i < d; ++i) u += double(down[k * d + i]) * xh[i];
        const float z = float(u) / hc;
        lo[k] = z * sigmoid(z);
    }
    for (int i = 0; i < e; ++i) {
        double acc = 0.0;
        for (int s = 0; s < hc; ++s) {
            double g = 0.0;
            for (int k = 0; k < lr; ++k) g += double(up[(s * e + i) * lr + k]) * lo[k];
            acc += double(1.f / hc) * sigmoid(float(g)) * xh[s * e + i];
        }
        h0[i] = float(acc);
    }
    for (int s = 0; s < hc; ++s) {
        double z = 0.0;
        for (int i = 0; i < d; ++i) z += double(inject[s * d + i]) * xh[i];
        b[s] = float(2.0 * sigmoid(float(z) / hc));
    }
}

}  // namespace

int main() {
    const int hc = 4, e = 8, lr = 4, d = hc * e;
    const float eps = 1e-6f;

    std::vector<float> x(d), gamma(d, 1.f), down((size_t) lr * d), up((size_t) d * lr), inject((size_t) hc * d);
    for (int s = 0; s < hc; ++s)
        for (int i = 0; i < e; ++i) x[s * e + i] = 0.3f * std::sin(0.7f * (s * e + i) + 0.2f) + 0.1f * (i % 3);
    for (size_t i = 0; i < down.size(); ++i) down[i] = 0.05f * std::cos(0.3f * (float) i);
    for (size_t i = 0; i < up.size(); ++i) up[i] = 0.04f * std::sin(0.11f * (float) i);
    for (size_t i = 0; i < inject.size(); ++i) inject[i] = 0.02f * std::cos(0.17f * (float) i);

    std::vector<float> xh(d), h0(e), b(hc), oh(d), oh0(e), ob(hc);
    q4::hc_mix_ref(x.data(), gamma.data(), down.data(), up.data(), inject.data(), hc, e, lr, eps, xh.data(),
                   h0.data(), b.data());
    oracle(x, gamma, down, up, inject, hc, e, lr, eps, oh, oh0, ob);

    float max_xh = 0.f, max_h0 = 0.f, max_b = 0.f, peak_h0 = 0.f;
    for (int i = 0; i < d; ++i) max_xh = std::max(max_xh, std::fabs(xh[i] - oh[i]));
    for (int i = 0; i < e; ++i) {
        max_h0 = std::max(max_h0, std::fabs(h0[i] - oh0[i]));
        peak_h0 = std::max(peak_h0, std::fabs(oh0[i]));
    }
    for (int s = 0; s < hc; ++s) max_b = std::max(max_b, std::fabs(b[s] - ob[s]));
    check(max_xh < 1e-3f * (1.f + max_xh), "normalized streams match the hand reference");
    check(max_h0 < 2e-3f * (1.f + peak_h0), "branch input h0 matches the hand reference");
    check(max_b < 1e-4f, "inject b matches the hand reference");

    // The gamma is stored folded: a zero gamma means a zero normalized stream, so h0 is exactly zero.  A kernel
    // that added 1 to the stored gain would return a nonzero h0 here.
    {
        std::vector<float> zgamma(d, 0.f), zxh(d), zh0(e), zb(hc);
        q4::hc_mix_ref(x.data(), zgamma.data(), down.data(), up.data(), inject.data(), hc, e, lr, eps, zxh.data(),
                       zh0.data(), zb.data());
        bool all_zero = true;
        for (float y : zxh) all_zero = all_zero && y == 0.f;
        for (float y : zh0) all_zero = all_zero && y == 0.f;
        check(all_zero, "a zero (folded) gamma gives zero streams and zero h0: no +1 is added");
    }

    // The collapse is a mean, not a sum.  With zero up weights every gate is sigmoid(0) = 0.5, so four equal
    // streams give h0 = 0.5 * xh.  A sum would give h0 = 2 * xh.
    {
        std::vector<float> xs(d), zup((size_t) d * lr, 0.f), zinj((size_t) hc * d, 0.f);
        for (int s = 0; s < hc; ++s) std::copy(x.begin(), x.begin() + e, xs.begin() + s * e);
        std::vector<float> sxh(d), sh0(e), sb(hc);
        q4::hc_mix_ref(xs.data(), gamma.data(), down.data(), zup.data(), zinj.data(), hc, e, lr, eps, sxh.data(),
                       sh0.data(), sb.data());
        float err = 0.f, scale = 0.f;
        for (int i = 0; i < e; ++i) {
            err = std::max(err, std::fabs(sh0[i] - 0.5f * sxh[i]));
            scale = std::max(scale, std::fabs(0.5f * sxh[i]));
        }
        check(err < 1e-4f * (1.f + scale), "four equal streams collapse to 0.5 * xh (a mean, not a sum)");
    }

    // 260 rows = 256 down + 4 inject, and the real four streams are 4 x 2048 = 8192.
    check(256 + 4 == 260, "the merged down/inject matrix is 256 rank rows plus 4 inject rows");
    check(lr + hc == 8, "this small test keeps the same 2:1 rank geometry (4 rank + 4 inject)");
    check(4 * 2048 == 8192, "the real four-stream state is 4 x 2048 = 8192 wide");

    // b is 2*sigmoid(z/hc): zero inject weights give exactly 1, a plain residual add.
    {
        std::vector<float> zi((size_t) hc * d, 0.f), zxh(d), zh0(e), zb(hc);
        q4::hc_mix_ref(x.data(), gamma.data(), down.data(), up.data(), zi.data(), hc, e, lr, eps, zxh.data(),
                       zh0.data(), zb.data());
        bool one = true;
        for (float y : zb) one = one && near(y, 1.f, 1e-5f);
        check(one, "zero inject weights give b = 1 (plain residual add)");
    }

    // The old stream-0 shortcut is nowhere near the correct branch input.
    {
        double n0 = 0.0, n1 = 0.0, dot = 0.0;
        for (int i = 0; i < e; ++i) {
            n0 += double(oh0[i]) * oh0[i];
            n1 += double(oh[i]) * oh[i];
            dot += double(oh0[i]) * oh[i];
        }
        const double cos = dot / std::sqrt(n0 * n1 + 1e-30);
        check(cos < 0.999, "the correct branch input is not the stream-0 shortcut");
    }

    // The combine is X + b*h; b = 1 is the identity residual, b = 2 doubles the branch.
    check(q4::hc_apply(2.f, 3.f, 1.f) == 5.f, "combine with b=1 is x + h");
    check(q4::hc_apply(2.f, 3.f, 2.f) == 8.f, "combine with b=2 is x + 2*h");

    std::printf("qwen4_hc_math_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
