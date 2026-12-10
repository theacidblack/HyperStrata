// tests/engines/qwen4/host/cpu_q4k8_q4k_test.cpp - the 8-row Q4_K host expert kernel against its scalar reference.
//
//   1. Parity: the AVX2 8-row kernel and the scalar reference on random Q4_K blocks and random Q8_K activations,
//      for 1, 2, 4 and 8 activation rows: relative L2 <= 1e-5.  The two use the same integer sub-block sums, so
//      the only difference is the order of the float additions.
//   2. Timing: 512 weight rows x 2048 values x 8 activation rows, GFLOP/s at 1 and 6 threads, so the gain over
//      ggml-cpu's one-pair vec_dot is measurable on our CPU.
//
// Host only: no card, no model, no ggml-cpu vec_dot.  If the build has no AVX2 translation unit (no /arch:AVX2)
// or the CPU has no AVX2, the kernel reports unsupported, the parity check is the scalar against itself, and the
// test prints a skip line and exits 0 - the call site keeps ggml-cpu's vec_dot in that build.
#include "experts/cpu_iq8.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace {

constexpr int kN = 2048;          // Qwen4 hidden width: 8 Q4_K blocks
constexpr int kBlockBytes = 144;  // Q4_K
constexpr int kActBytes = 292;    // Q8_K
constexpr int kNB = kN / 256;

struct Q4K {
    uint16_t d, dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct Q8K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};
static_assert(sizeof(Q4K) == kBlockBytes, "");
static_assert(sizeof(Q8K) == kActBytes, "");

uint64_t mix(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// A weight row of kN values: random bytes, an exact power-of-two super-block scale and min so the reference and
// the kernel see the same arithmetic a real row would.
void fill_row(uint8_t* p, uint64_t& seed) {
    for (int i = 0; i < kNB; ++i) {
        Q4K* b = (Q4K*) (p + (size_t) i * kBlockBytes);
        for (int k = 0; k < 12; ++k) b->scales[k] = (uint8_t) mix(seed);
        for (int k = 0; k < 128; ++k) b->qs[k] = (uint8_t) mix(seed);
        b->d = 0x2800;      // fp16 0.03125, exact
        b->dmin = 0x2000;   // fp16 0.0078125, exact
    }
}

void fill_act(uint8_t* p, uint64_t& seed) {
    for (int i = 0; i < kNB; ++i) {
        Q8K* b = (Q8K*) (p + (size_t) i * kActBytes);
        b->d = 0.002f * (float) (1 + (int) (mix(seed) % 37));   // C0: yd varies per block/row; a constant hides a dropped yd
        for (int k = 0; k < 256; ++k) b->qs[k] = (int8_t) (int) (mix(seed) & 0xff);
        std::memset(b->bsums, 0, sizeof b->bsums);
    }
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

}  // namespace

int main() {
    using namespace hyper::cpu_q4k8;
    const bool simd = supported(kTypeQ4K);
    std::printf("qwen4_cpu_q4k8_q4k_test: 8-row Q4_K kernel %s\n", simd ? "AVX2 active" : "unavailable (scalar only)");

    // ---- parity ----
    int failures = 0;
    const int kRows = 8;
    std::vector<uint8_t> w((size_t) kRows * kNB * kBlockBytes);
    uint64_t seed = 0x51ed4a4bull;
    for (int r = 0; r < kRows; ++r) fill_row(w.data() + (size_t) r * kNB * kBlockBytes, seed);

    const int kTrials = 24;
    for (const int m : {1, 2, 4, 8}) {
        double worst = 0;
        for (int trial = 0; trial < kTrials; ++trial) {
            std::vector<uint8_t> act((size_t) m * kNB * kActBytes);
            for (int k = 0; k < m; ++k) fill_act(act.data() + (size_t) k * kNB * kActBytes, seed);
            const void* ap[8];
            for (int k = 0; k < m; ++k) ap[k] = act.data() + (size_t) k * kNB * kActBytes;

            for (int r = 0; r < kRows; ++r) {
                const uint8_t* row = w.data() + (size_t) r * kNB * kBlockBytes;
                std::vector<float> got((size_t) m, 0.f), ref((size_t) m, 0.f);
                dot_rows(kTypeQ4K, kN, m, got.data(), row, ap);
                dot_rows_scalar(kTypeQ4K, kN, m, ref.data(), row, ap);
                worst = std::max(worst, rel_l2(got, ref));
            }
        }
        std::printf("  m=%d rows: worst rel L2 %.3e  %s\n", m, worst, worst <= 1e-5 ? "ok" : "FAIL");
        if (!(worst <= 1e-5)) ++failures;
    }

    // ---- timing ----
    constexpr int kBenchRows = 512;
    constexpr int kM = 8;
    constexpr int kIters = 200;
    std::vector<uint8_t> bw((size_t) kBenchRows * kNB * kBlockBytes);
    for (int r = 0; r < kBenchRows; ++r) fill_row(bw.data() + (size_t) r * kNB * kBlockBytes, seed);
    std::vector<uint8_t> bact((size_t) kM * kNB * kActBytes);
    for (int k = 0; k < kM; ++k) fill_act(bact.data() + (size_t) k * kNB * kActBytes, seed);
    const void* ap[8];
    for (int k = 0; k < kM; ++k) ap[k] = bact.data() + (size_t) k * kNB * kActBytes;

    const double flops = 2.0 * (double) kBenchRows * kM * kN;
    for (const int threads : {1, 6}) {
        auto body = [&](int tid, int nth) {
            float out[8];
            for (int it = 0; it < kIters; ++it) {
                for (int r = tid; r < kBenchRows; r += nth) {
                    dot_rows(kTypeQ4K, kN, kM, out, bw.data() + (size_t) r * kNB * kBlockBytes, ap);
                }
            }
        };
        // warm
        body(0, 1);
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> th;
        for (int t = 1; t < threads; ++t) th.emplace_back(body, t, threads);
        body(0, threads);
        for (auto& t : th) t.join();
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double gflops = flops * kIters / sec / 1e9;
        std::printf("  %d thread%s: %.2f GFLOP/s (%.2f us a call of %d rows x %d)\n", threads, threads == 1 ? "" : "s",
                    gflops, sec * 1e6 / kIters, kBenchRows, kM);
    }

    if (!simd) {
        std::printf("qwen4_cpu_q4k8_q4k_test: skip timing claim, no AVX2 8-row kernel in this build/CPU\n");
    }
    std::printf("qwen4_cpu_q4k8_q4k_test: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
