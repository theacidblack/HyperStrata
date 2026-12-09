// src/hyper/arch/qwen4/experts/iq4xs_dot_parity.cpp - the Qwen4 CPU expert's IQ4_XS (type 23) gate/up dot
// moved to hyper_kernels_cpu's iq256_rows: one randomly filled row and one Q8_K activation against ggml-cpu's
// vec_dot, and the call site's run-time dispatch predicate.  No GPU, no model.
//
//     qwen4_iq4xs_dot_parity
//         iq256_rows within rel 1e-5 of ggml.  That is the battery's bound for a same-arithmetic dot
//         (iq_avx2_parity): the integer sums are identical, the order of the float additions differs, so the
//         result is not bit-exact - IQ4_XS is not one of iq256_gu_rows_exact_one's formats.  Then
//         cpu_expert_iq4xs_dot(23, 23, 2048) must select the kernel where AVX2 is present, and must not claim
//         a format iq256_rows does not serve: if the call site reverts to ggml's vec_dot only, the predicate
//         and this test go with it.
#include "cpu_experts.hpp"

#include "hyper/kernels/cpu/expert_layout.hpp"
#include "hyper/kernels/cpu/iq_avx2.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kType = 23;   // GGML_TYPE_IQ4_XS
constexpr int kN = 2048;    // Qwen4's n_embd

uint64_t mix(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// random bytes, then a sane fp16 scale at the front of every IQ4_XS block
void fill_row(uint8_t* p, size_t bytes, uint64_t& seed) {
    for (size_t i = 0; i < bytes; i += 8) {
        const uint64_t v = mix(seed);
        std::memcpy(p + i, &v, std::min<size_t>(8, bytes - i));
    }
    const size_t bs = ggml_type_size((ggml_type) kType);
    for (size_t o = 0; o + bs <= bytes; o += bs) {
        const float d = (0.5f + (float) (mix(seed) >> 40) * (1.f / 16777216.f)) * 1e-3f;
        const ggml_fp16_t h = ggml_fp32_to_fp16(d);
        std::memcpy(p + o, &h, 2);
    }
}

double rel(const float* a, const float* b, size_t n) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        num += std::fabs((double) a[i] - b[i]);
        den += std::fabs((double) b[i]);
    }
    return num / (den + 1e-30);
}

}  // namespace

int main() {
    if (!hyper::kernels::cpu::cpu_avx2_ok()) {
        std::printf("qwen4_iq4xs_dot_parity: no AVX2 here; the call site keeps ggml's vec_dot, nothing to check\n");
        return 0;
    }
    ggml_cpu_init();
    const size_t row_bytes = ggml_row_size((ggml_type) kType, kN);
    std::vector<uint8_t> row(row_bytes);
    uint64_t seed = 0x5eed4a4bull;
    fill_row(row.data(), row_bytes, seed);

    std::vector<float> x((size_t) kN);
    std::mt19937 rng(12345u);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    const ggml_type_traits_cpu* wt = ggml_get_type_traits_cpu((ggml_type) kType);
    const int act_type = (int) wt->vec_dot_type;
    std::vector<uint8_t> act(ggml_row_size((ggml_type) act_type, kN));
    ggml_get_type_traits_cpu((ggml_type) act_type)->from_float(x.data(), act.data(), kN);

    float ref = 0.f;
    wt->vec_dot(kN, &ref, 0, row.data(), 0, act.data(), 0, 1);

    float got = 0.f;
    const void* ap[1] = {act.data()};
    float* outs[1] = {&got};
    hyper::kernels::cpu::iq256_rows(kType, row.data(), row_bytes, kN, ap, 1, outs, 0, 1);

    int failures = 0;
    const double r = rel(&got, &ref, 1);
    std::printf("  IQ4_XS row vs ggml vec_dot: %.9g vs %.9g, rel %.2e\n", got, ref, r);
    if (!(r <= 1e-5)) {
        std::printf("  MISMATCH against ggml\n");
        ++failures;
    }

    const bool native = hyper::cpu_expert_iq4xs_dot(kType, kType, kN);
    const bool other = hyper::cpu_expert_iq4xs_dot(12, 12, kN);
    std::printf("  call site selects iq256_rows for IQ4_XS: %d (Q4_K: %d)\n", native ? 1 : 0, other ? 1 : 0);
    if (!native) {
        std::printf("  the call site fell back to ggml only\n");
        ++failures;
    }
    if (other) {
        std::printf("  the dispatch claims a format iq256_rows does not serve\n");
        ++failures;
    }
    if (failures == 0) std::printf("qwen4_iq4xs_dot_parity: ok\n");
    return failures == 0 ? 0 : 1;
}
