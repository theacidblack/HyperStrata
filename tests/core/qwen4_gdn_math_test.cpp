// tests/core/qwen4_gdn_math_test.cpp - Qwen4's gated delta net at the one point it leaves Qwen3.6: the gate.
//
// No GPU and no model.  The spec is R-A-ARCH.md 2.4: the delta rule with a per-head decay, then
// out = rms_norm(o) * ssm_norm * sigmoid(z).  The engine reaches that through gdn_step() (which applies
// silu(z)) by handing it a gate of 1 and undoing silu(1) before multiplying by sigmoid(z).  This test runs a
// two-head block with a hand value for every input, then checks that the engine's composition and the spec
// agree, and that the other family's silu gate is far away, so a revert to Qwen3.6's rule cannot pass.
#include "model/qwen4_math.hpp"

#include <cmath>
#include <cstdio>
#include <string>

namespace q4 = strata::poly::qwen4;

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

constexpr int kDim = 4;      // ssm.state_size, reduced from 128
constexpr int kHeads = 2;    // value heads, reduced from 32
constexpr int kKHeads = 1;   // key heads, reduced from 16 (both value heads use key head 0)
constexpr float kEps = 1e-6f;

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

/// A hand value for index i: bounded, deterministic, and not periodic at the sizes used.
float value(int i) { return 0.5f * std::sin(0.7f * float(i) + 0.3f) + 0.05f * float(i % 3); }

float l2norm(const float* x) {
    float s = 0.f;
    for (int i = 0; i < kDim; ++i) s += x[i] * x[i];
    return 1.f / std::sqrt(s + kEps);
}

}  // namespace

int main() {
    std::printf("qwen4_gdn_math_test\n");

    // The constant the engine divides by is the factor gdn_step() applies for a gate of one.
    check(std::fabs(q4::kSiluOne - 1.f * sigmoid(1.f)) < 1e-7f, "kSiluOne is silu(1)");

    // The spec's inputs.
    float qraw[1][kDim], kraw[1][kDim], vraw[kHeads][kDim], z[kHeads][kDim], gamma[kDim];
    float decay[kHeads], beta[kHeads], state[kHeads][kDim][kDim];
    for (int i = 0; i < kDim; ++i) {
        qraw[0][i] = value(i);
        kraw[0][i] = value(10 + i);
        gamma[i] = 0.5f + 0.1f * float(i);
    }
    for (int h = 0; h < kHeads; ++h) {
        decay[h] = std::exp(-0.25f * float(h + 1));   // exp(alpha * ssm_a), ssm_a < 0
        beta[h] = sigmoid(value(20 + h));
        for (int i = 0; i < kDim; ++i) {
            vraw[h][i] = value(30 + h * kDim + i);
            z[h][i] = value(60 + h * kDim + i);
            for (int j = 0; j < kDim; ++j) state[h][i][j] = 0.1f * value(90 + h * kDim * kDim + i * kDim + j);
        }
    }

    // The spec, R-A-ARCH.md 2.4.
    float q[kDim], k[kDim];
    const float qn = l2norm(qraw[0]), kn = l2norm(kraw[0]);
    for (int i = 0; i < kDim; ++i) {
        q[i] = qraw[0][i] * qn * (1.f / std::sqrt(float(kDim)));
        k[i] = kraw[0][i] * kn;
    }
    float want[kHeads][kDim];
    for (int h = 0; h < kHeads; ++h) {
        float sk[kDim], delta[kDim];
        for (int j = 0; j < kDim; ++j) {
            float s = 0.f;
            for (int i = 0; i < kDim; ++i) s += state[h][i][j] * decay[h] * k[i];
            sk[j] = s;
            delta[j] = beta[h] * (vraw[h][j] - s);
        }
        float o[kDim];
        for (int j = 0; j < kDim; ++j) {
            o[j] = 0.f;
            for (int i = 0; i < kDim; ++i) o[j] += (state[h][i][j] * decay[h] + k[i] * delta[j]) * q[i];
        }
        float ss = 0.f;
        for (int j = 0; j < kDim; ++j) ss += o[j] * o[j];
        const float rms = 1.f / std::sqrt(ss / float(kDim) + kEps);
        for (int j = 0; j < kDim; ++j) want[h][j] = o[j] * rms * gamma[j] * sigmoid(z[h][j]);
    }

    // The engine: gdn_step() is handed a gate of 1, so it writes rms_norm(o) * gamma * kSiluOne; one axpy
    // undoes that factor and one mul_sigmoid applies sigmoid(z).
    float worst = 0.f, split = 0.f;
    for (int h = 0; h < kHeads; ++h) {
        for (int j = 0; j < kDim; ++j) {
            // the same o and rms as above: only the gate's path differs from here on
            float o[kDim];
            float sk[kDim], delta[kDim];
            for (int jj = 0; jj < kDim; ++jj) {
                float s = 0.f;
                for (int i = 0; i < kDim; ++i) s += state[h][i][jj] * decay[h] * k[i];
                sk[jj] = s;
                delta[jj] = beta[h] * (vraw[h][jj] - s);
            }
            for (int jj = 0; jj < kDim; ++jj) {
                o[jj] = 0.f;
                for (int i = 0; i < kDim; ++i) o[jj] += (state[h][i][jj] * decay[h] + k[i] * delta[jj]) * q[i];
            }
            float ss = 0.f;
            for (int jj = 0; jj < kDim; ++jj) ss += o[jj] * o[jj];
            const float rms = 1.f / std::sqrt(ss / float(kDim) + kEps);
            const float gated = o[j] * rms * gamma[j] * q4::kSiluOne;   // gdn_step() with a gate of 1
            const float got = q4::gdn_out(gated, z[h][j]);
            const float silu = q4::gdn_out_silu(gated, z[h][j]);
            worst = std::fmax(worst, std::fabs(got - want[h][j]) / std::fmax(1e-6f, std::fabs(want[h][j])));
            split = std::fmax(split, std::fabs(silu - got));
        }
    }
    check(worst < 1e-5f, "the composition is the spec's sigmoid gate");
    check(split > 0.05f, "the Qwen3.6 silu gate is materially different (a revert cannot pass)");
    check(std::fabs(q4::gdn_out(q4::kSiluOne, 0.f) - 0.5f) < 1e-6f, "a gate of 0 is a half, not zero");

    if (g_fail) {
        std::printf("qwen4_gdn_math_test: %d of %d failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("qwen4_gdn_math_test: %d checks, all passed\n", g_checks);
    return 0;
}
