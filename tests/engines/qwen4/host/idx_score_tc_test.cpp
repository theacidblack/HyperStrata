// tests/engines/qwen4/host/idx_score_tc_test.cpp - the tensor-core QSA indexer score against the control.
//
// HYPER_QWEN4_IDX_TC puts the rectified head score on the mma unit (wmma m16n16k16, fp32 accumulate).  It is an
// arm, off by default, and its ordering is NOT the control's: the control reduces each head's dot with
// __fmul_rn/__fadd_rn and shfl_down steps 16..1 (two rounds a product plus sum), the mma unit rounds once a
// product and sums in its own k-tree.  This test pins the stated tolerance and, above all, that the SELECTION
// rule is preserved: the same top-512 blocks in the same ascending order with the same tie-break, and the same
// -INFINITY sentinel past a row's complete count.
//
// The paths are forced through qsa_score_tc_force so one process compares both orderings; the env arm is not
// needed.  A card is required (wmma and the packed read), so it skips 77 without one.
#include "attention/qwen4_qsa.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace q4 = hyper::qwen4;

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    std::printf("  %-92s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

/// IEEE 754 binary16 -> binary32, so the host reference needs no CUDA.
float half_to_float(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f = 0;
    if (e == 0) {
        if (m == 0) return s == 0 ? 0.f : -0.f;
        e = 127 - 15 + 1;
        while ((m & 0x400u) == 0) {
            m <<= 1;
            --e;
        }
        m &= 0x3FFu;
        f = s | (e << 23) | (m << 13);
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e - 15 + 127) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof out);
    return out;
}

uint32_t g_seed = 0x13579bdfu;
float rnd(float lo, float hi) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return lo + (hi - lo) * (float) (g_seed >> 8) / 16777216.f;
}

/// A finite, small-magnitude half scale: exponent 0..29, random sign and mantissa (no inf, no NaN).
uint16_t rnd_half_scale() {
    uint16_t bits = (uint16_t) (rnd(0.f, 1.f) * 65535.f);
    return (uint16_t) ((bits & 0x8000u) | (((bits >> 11) % 30u) << 10) | (bits & 0x03FFu));
}

/// One q4_0 scale bit pattern, finite and small.  (A key is built inline below.)

}  // namespace
int main() {
    std::printf("idx_score_tc_test\n");
    // The arm-state check at the end needs no override in the environment, so the test owns the flag it reads.
#if defined(_WIN32)
    _putenv_s("HYPER_QWEN4_IDX_TC", "");
#else
    unsetenv("HYPER_QWEN4_IDX_TC");
#endif
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev < 1) {
        std::printf("idx_score_tc_test: no CUDA device, skipped\n");
        return 77;
    }
    cudaFree(nullptr);
    int cc = 0;
    if (cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || cc < 8) {
        std::printf("idx_score_tc_test: tensor cores need sm_80 or newer, card is sm_%d0, skipped\n", cc);
        return 77;
    }

    const int rows = 16;          // more than a decode window, so the arm is eligible
    const int n_blocks = 300;
    const int64_t pos0 = 996;     // (pos+row+1)/4 runs 249..253 over the rows, so the padding is exercised
    const float scale = 1.f / std::sqrt((float) q4::kQsaDim);

    std::vector<float> q((size_t) rows * q4::kQsaHeads * q4::kQsaDim);
    for (float& v : q) v = rnd(-1.5f, 1.5f);

    const size_t kb = (size_t) q4::qsa_key_bytes(q4::kQsaDim, q4::QsaCacheFmt::kQ4_0);
    std::vector<uint8_t> keys((size_t) n_blocks * kb);
    uint32_t st = 0x2468ace1u;
    for (int b = 0; b < n_blocks; ++b) {
        uint8_t* key = keys.data() + (size_t) b * kb;
        for (int i = 0; i < q4::kQsaDim / 2; ++i) {
            st = st * 1664525u + 1013904223u;
            key[i] = (uint8_t) (st >> 13);
        }
        __half* sc = reinterpret_cast<__half*>(key + q4::kQsaDim / 2);
        for (int i = 0; i < q4::kQsaDim / 32; ++i) {
            const uint16_t bits = rnd_half_scale();
            float v = half_to_float(bits);
            sc[i] = __float2half(v);
        }
    }

    float* d_q = nullptr;
    uint8_t* d_keys = nullptr;
    float* d_ctl = nullptr;
    float* d_tc = nullptr;
    const size_t score_elems = (size_t) rows * (size_t) n_blocks;
    if (cudaMalloc(&d_q, q.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_keys, keys.size()) != cudaSuccess ||
        cudaMalloc(&d_ctl, score_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_tc, score_elems * sizeof(float)) != cudaSuccess) {
        std::printf("idx_score_tc_test: device allocation failed\n");
        return 1;
    }
    cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_keys, keys.data(), keys.size(), cudaMemcpyHostToDevice);
    cudaMemset(d_ctl, 0, score_elems * sizeof(float));
    cudaMemset(d_tc, 0, score_elems * sizeof(float));

    // Control, then the tensor-core path, on the same inputs.  The arm is forced, so the process's env does not
    // matter and a revert that drops the forced path fails here.
    q4::qsa_score_tc_force(0);
    q4::qsa_score_fmt(d_q, d_keys, d_ctl, n_blocks, rows, pos0, n_blocks, scale, nullptr, nullptr,
                      q4::QsaCacheFmt::kQ4_0);
    if (q4::qsa_score_tc_last_path() != 0) {
        std::printf("idx_score_tc_test: the forced control did not take the control path\n");
        return 1;
    }
    q4::qsa_score_tc_force(1);
    q4::qsa_score_fmt(d_q, d_keys, d_tc, n_blocks, rows, pos0, n_blocks, scale, nullptr, nullptr,
                      q4::QsaCacheFmt::kQ4_0);
    if (q4::qsa_score_tc_last_path() != 1) {
        std::printf("idx_score_tc_test: the forced tensor-core arm did not take the tensor-core path\n");
        return 1;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("idx_score_tc_test: the score kernel failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    std::vector<float> ctl(score_elems), tc(score_elems);
    cudaMemcpy(ctl.data(), d_ctl, score_elems * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(tc.data(), d_tc, score_elems * sizeof(float), cudaMemcpyDeviceToHost);

    // 1. The sentinel: a block past a row's complete count is -INFINITY in both, and nowhere else.
    int pad_bad = 0;
    for (int r = 0; r < rows; ++r) {
        const int nc = (int) ((pos0 + r + 1) / q4::kQsaRatio);
        for (int b = 0; b < n_blocks; ++b) {
            const float a = ctl[(size_t) r * n_blocks + b], c = tc[(size_t) r * n_blocks + b];
            const bool aw = std::isinf(a) && a < 0.f, cw = std::isinf(c) && c < 0.f;
            if (b >= nc ? !(aw && cw) : (aw || cw)) ++pad_bad;
        }
    }
    check(pad_bad == 0, "the same -INFINITY sentinel, and only past a row's complete count");

    // 2. The value: every finite score is within the stated band.  The mma unit stages fp16 and sums in its own
    //    k-tree, so a bit-for-bit match is not promised; 2e-3 relative (with a floor a hair above fp16 epsilon)
    //    is the tolerance the arm accepts, and a reordered head sum or a dropped ReLU lands far outside it.
    int value_bad = 0;
    float worst = 0.f;
    for (size_t i = 0; i < score_elems; ++i) {
        if (std::isinf(ctl[i])) continue;
        const float d = std::fabs(tc[i] - ctl[i]);
        const float rel = d / (1.f + std::fabs(ctl[i]));
        if (rel > worst) worst = rel;
        if (rel > 2e-3f) ++value_bad;
    }
    if (value_bad)
        std::printf("      %d scores outside 2e-3 relative, worst %.3e\n", value_bad, (double) worst);
    check(value_bad == 0, "every finite score agrees with the control inside 2e-3 relative");

    // 3. The ordering that matters: the selection is the control's, block for block.  Ties break by the lower
    //    index in both, so a same-set outcome is the rule and not a coincidence of one field.
    int sel_bad = 0;
    for (int r = 0; r < rows; ++r) {
        const int64_t pos = pos0 + r;
        const int nc = (int) q4::qsa_complete_blocks(pos);
        q4::QsaSelection a, c;
        if (!q4::qsa_select(ctl.data() + (size_t) r * n_blocks, nc, pos, &a) ||
            !q4::qsa_select(tc.data() + (size_t) r * n_blocks, nc, pos, &c)) {
            ++sel_bad;
            continue;
        }
        if (a.n_block != c.n_block || a.tail_first != c.tail_first || a.tail_last != c.tail_last) {
            ++sel_bad;
            continue;
        }
        for (int i = 0; i < a.n_block; ++i)
            if (a.block[i] != c.block[i]) ++sel_bad;
    }
    check(sel_bad == 0, "the top-512 selection and the tie-break are the control's, row for row");

    // 4. The arm is off in a plain process: unset HYPER_QWEN4_IDX_TC must report control, so a revert that makes
    //    tensor cores the default fails here.  This reads the arm's own decision, not a kernel launch.
    q4::qsa_score_tc_force(-1);
    check(!q4::qsa_score_tc_arm(), "the arm follows HYPER_QWEN4_IDX_TC and is off when it is unset");
    check(q4::qsa_score_tc_allowed(q4::QsaCacheFmt::kQ4_0, 86), "sm_86 is allowed");
    check(q4::qsa_score_tc_allowed(q4::QsaCacheFmt::kQ8_0, 90), "sm_90 is allowed");
    check(!q4::qsa_score_tc_allowed(q4::QsaCacheFmt::kQ4_0, 75), "sm_75 falls through to the control");

    cudaFree(d_q);
    cudaFree(d_keys);
    cudaFree(d_ctl);
    cudaFree(d_tc);
    std::printf("idx_score_tc_test: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
