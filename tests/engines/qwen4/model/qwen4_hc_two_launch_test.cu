// tests/engines/qwen4/model/qwen4_hc_two_launch_test.cu - the two launch-saving arms of Qwen4's hyper-connection
// read, held to the default path bit for bit.
//
// The read is hc_read_fused (hyper_connections/qwen4_hc.cu): the grouped RMSNorm, the down product with its
// SiLU/inject epilogues, then the up product folded into the gated mean.  Two arms sit beside it:
//
//   HYPER_QWEN4_HC_TWO_LAUNCH=1  the norm moves inside the down launch and the read is two launches, not three.
//   HYPER_QWEN4_HC_RPW1=1        four down rows a block instead of eight at a decode call, and the four up dots
//                                issued before the ordered fold.
//
// This file is the law that neither arm may move a bit, and that the two-launch arm issues one launch fewer:
//
//   (a) T = 1, 4 and 64 rows, hc 4, D 2048, rank 256, four streams: the default path and each arm produce the
//       same xh, lo, b, h0 and h0's Q8_1 image, byte for byte;
//   (b) the default path issues 3 launches and the two-launch arm 2 (hc_read_launch_count, one int a launch);
//       the RPW1 arm issues 3 on its own and 2 composed with the two-launch arm;
//   (c) the negative control: the same comparison on a gamma that adds the folded 1 again must fail, so a broken
//       copy of trait 4 (the stored value is 1 + w, never w) cannot pass this file by agreeing with itself.
//
// Needs a card; skips (77) with a printed reason without one.
//
// usage: qwen4_hc_two_launch_test   (exit 0: every arm bit-identical; exit 77: no card)
#include "check.hpp"
#include "hyper_connections/qwen4_hc.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace q4 = hyper::qwen4;

// The shape this engine pins (AGENTS.md section 9): four streams, hidden 2048, low rank 256.  The down/inject
// matrix is rank + hc rows.
constexpr int kHc = 4;
constexpr int kE = 2048;
constexpr int kLr = 256;
constexpr int kLrStored = kLr + kHc;
constexpr int kD = kHc * kE;
constexpr int kQ8BlockBytes = 34;
constexpr int kQ8BlockValues = 32;
constexpr int kQ8_1Bytes = 36;
constexpr float kEps = 1e-6f;

std::vector<float> draw(size_t n, uint32_t seed, float sd) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, sd);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = nd(rng);
    return v;
}

// Q8_0 bytes in the engine's convention: one fp16 scale then 32 int8 codes a block, value j = code[j] * d.
std::vector<unsigned char> q8_0_rows(const std::vector<float>& w) {
    const size_t n = w.size();
    std::vector<unsigned char> out(n / kQ8BlockValues * kQ8BlockBytes, 0);
    for (size_t b = 0; b < n / kQ8BlockValues; ++b) {
        const float* src = w.data() + b * kQ8BlockValues;
        float amax = 0.f;
        for (int j = 0; j < kQ8BlockValues; ++j) amax = fmaxf(amax, fabsf(src[j]));
        const float d = amax > 0.f ? amax / 127.f : 0.f;
        unsigned char* blk = out.data() + b * kQ8BlockBytes;
        const unsigned short dh = __half_as_ushort(__float2half(d));
        blk[0] = (unsigned char) (dh & 0xFFu);
        blk[1] = (unsigned char) (dh >> 8);
        for (int j = 0; j < kQ8BlockValues; ++j) {
            int q = d > 0.f ? (int) std::lround(src[j] / d) : 0;
            q = q > 127 ? 127 : (q < -127 ? -127 : q);
            blk[2 + j] = (unsigned char) (signed char) q;
        }
    }
    return out;
}

struct Inputs {
    std::vector<float> resid;   // rows * hc * e
    std::vector<float> gamma;   // hc * e, stored folded (1 + w)
    std::vector<unsigned char> down;   // lr_stored rows of hc*e Q8_0 values
    std::vector<unsigned char> up;     // hc*e rows of lr Q8_0 values
};

struct Out {
    std::vector<float> xh, lo, b, h0;
    std::vector<unsigned char> h0_q8;
};

Inputs make_inputs(int rows, uint32_t seed) {
    Inputs in;
    in.resid = draw((size_t) rows * kD, seed, 1.0f);
    // A folded gamma around 1, as the file's blocks have (blk.0.hc_attn_norm mean 0.9396).
    in.gamma = draw((size_t) kHc * kE, seed + 1u, 0.25f);
    for (float& g : in.gamma) g += 1.0f;
    in.down = q8_0_rows(draw((size_t) kLrStored * kD, seed + 2u, 0.05f));
    in.up = q8_0_rows(draw((size_t) kD * kLr, seed + 3u, 0.05f));
    return in;
}

void check(bool ok, const char* what) { hyper::test::check(ok, what); }

bool same_bytes(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

bool same_bytes(const std::vector<unsigned char>& a, const std::vector<unsigned char>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size()) == 0;
}

template <typename T>
T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    if (cudaMalloc(&d, v.size() * sizeof(T)) != cudaSuccess) return nullptr;
    if (cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d);
        return nullptr;
    }
    return d;
}

/// One read through hc_read_fused with the arms forced, and every output copied back.
bool run_read(const Inputs& in, int rows, int two_launch, int rpw1, Out& out, int& launches, const char* what) {
    const size_t n_xh = (size_t) rows * kD, n_lo = (size_t) rows * kLr, n_b = (size_t) rows * kHc,
                 n_h0 = (size_t) rows * kE, n_q8 = (size_t) rows * kE / kQ8BlockValues * kQ8_1Bytes;
    float* d_resid = upload(in.resid);
    float* d_gamma = upload(in.gamma);
    float* d_xh = nullptr, *d_lo = nullptr, *d_b = nullptr, *d_h0 = nullptr;
    void* d_down = nullptr;
    void* d_up = nullptr;
    void* d_q8 = nullptr;
    bool ok = d_resid != nullptr && d_gamma != nullptr && cudaMalloc(&d_xh, n_xh * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_lo, n_lo * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_b, n_b * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_h0, n_h0 * sizeof(float)) == cudaSuccess && cudaMalloc(&d_down, in.down.size()) == cudaSuccess &&
              cudaMalloc(&d_up, in.up.size()) == cudaSuccess && cudaMalloc(&d_q8, n_q8) == cudaSuccess;
    if (ok) {
        ok = cudaMemcpy(d_down, in.down.data(), in.down.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d_up, in.up.data(), in.up.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemset(d_xh, 0xFF, n_xh * sizeof(float)) == cudaSuccess &&
             cudaMemset(d_lo, 0xFF, n_lo * sizeof(float)) == cudaSuccess &&
             cudaMemset(d_b, 0xFF, n_b * sizeof(float)) == cudaSuccess &&
             cudaMemset(d_h0, 0xFF, n_h0 * sizeof(float)) == cudaSuccess && cudaMemset(d_q8, 0xFF, n_q8) == cudaSuccess;
    }
    if (!ok) {
        std::printf("FAIL %s: device setup: %s\n", what, cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    q4::hc_arm_override(two_launch, rpw1);
    q4::hc_read_fused(d_resid, d_gamma, d_down, d_up, d_xh, d_lo, d_b, d_h0, d_q8, kHc, kE, kLrStored, rows, kEps,
                      nullptr);
    launches = q4::hc_read_launch_count();
    const cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::printf("FAIL %s: %s\n", what, cudaGetErrorString(err));
        return false;
    }
    out.xh.assign(n_xh, 0.f);
    out.lo.assign(n_lo, 0.f);
    out.b.assign(n_b, 0.f);
    out.h0.assign(n_h0, 0.f);
    out.h0_q8.assign(n_q8, 0);
    ok = cudaMemcpy(out.xh.data(), d_xh, n_xh * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(out.lo.data(), d_lo, n_lo * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(out.b.data(), d_b, n_b * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(out.h0.data(), d_h0, n_h0 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
         cudaMemcpy(out.h0_q8.data(), d_q8, n_q8, cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaFree(d_resid);
    cudaFree(d_gamma);
    cudaFree(d_xh);
    cudaFree(d_lo);
    cudaFree(d_b);
    cudaFree(d_h0);
    cudaFree(d_down);
    cudaFree(d_up);
    cudaFree(d_q8);
    if (!ok) std::printf("FAIL %s: copy back\n", what);
    return ok;
}

/// Every output of one arm against the default path, byte for byte.
void check_arm(const Inputs& in, int rows, int two_launch, int rpw1, int want_launches, const char* label) {
    Out ref, arm;
    int ref_launches = -1, arm_launches = -1;
    char what[256];
    std::snprintf(what, sizeof(what), "%s: default read on %d rows", label, rows);
    if (!run_read(in, rows, 0, 0, ref, ref_launches, what)) {
        check(false, what);
        return;
    }
    std::snprintf(what, sizeof(what), "%s: arm read on %d rows", label, rows);
    if (!run_read(in, rows, two_launch, rpw1, arm, arm_launches, what)) {
        check(false, what);
        return;
    }
    std::snprintf(what, sizeof(what), "%s: default read issues 3 launches at %d rows", label, rows);
    check(ref_launches == 3, what);
    std::snprintf(what, sizeof(what), "%s: arm read issues %d launches at %d rows", label, want_launches, rows);
    check(arm_launches == want_launches, what);
    std::snprintf(what, sizeof(what), "%s: xh bit-identical at %d rows", label, rows);
    check(same_bytes(ref.xh, arm.xh), what);
    std::snprintf(what, sizeof(what), "%s: lo bit-identical at %d rows", label, rows);
    check(same_bytes(ref.lo, arm.lo), what);
    std::snprintf(what, sizeof(what), "%s: b bit-identical at %d rows", label, rows);
    check(same_bytes(ref.b, arm.b), what);
    std::snprintf(what, sizeof(what), "%s: h0 bit-identical at %d rows", label, rows);
    check(same_bytes(ref.h0, arm.h0), what);
    std::snprintf(what, sizeof(what), "%s: h0 Q8_1 image bit-identical at %d rows", label, rows);
    check(same_bytes(ref.h0_q8, arm.h0_q8), what);
}

int run() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards < 1) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }
    int smem = 0;
    if (cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlock, 0) != cudaSuccess ||
        smem < kD * (int) sizeof(float)) {
        std::printf("skip: this card has %d bytes of shared memory a block, the two-launch arm needs %d\n", smem,
                    kD * (int) sizeof(float));
        return 77;
    }
    const int rows_list[] = {1, 4, 64};
    for (int rows : rows_list) {
        const Inputs in = make_inputs(rows, 0x51u + (uint32_t) rows);
        check_arm(in, rows, 1, 0, 2, "two-launch");
        check_arm(in, rows, 0, 1, 3, "rpw1");
        check_arm(in, rows, 1, 1, 2, "rpw1+two-launch");
    }

    // The negative control: the folded gamma with 1 added again (trait 4 read wrongly).  Both arms still agree with
    // each other on that input, and the same comparison against the correct gamma must fail, so this file cannot
    // pass on a copy that adds 1 twice.
    {
        Inputs in = make_inputs(1, 0x77u);
        for (float& g : in.gamma) g += 1.0f;   // "1 + w" applied a second time
        Out broken_ref, broken_arm;
        int l0 = -1, l1 = -1;
        const bool ok0 = run_read(in, 1, 0, 0, broken_ref, l0, "broken gamma: default read");
        const bool ok1 = run_read(in, 1, 1, 0, broken_arm, l1, "broken gamma: two-launch read");
        check(ok0 && ok1, "broken gamma: both reads ran");
        check(same_bytes(broken_ref.h0, broken_arm.h0), "broken gamma: the two arms still agree with each other");
        Inputs good = make_inputs(1, 0x77u);
        Out good_ref;
        int l2 = -1;
        check(run_read(good, 1, 0, 0, good_ref, l2, "correct gamma: default read"), "correct gamma: default read runs");
        check(!same_bytes(broken_ref.h0, good_ref.h0), "negative control: adding 1 to the folded gamma changes h0");
        check(!same_bytes(broken_ref.xh, good_ref.xh), "negative control: adding 1 to the folded gamma changes xh");
        check(!same_bytes(broken_ref.b, good_ref.b), "negative control: adding 1 to the folded gamma changes b");
    }

    q4::hc_arm_override(-1, -1);   // leave the process on its environment arms
    return hyper::test::report("qwen4_hc_two_launch_test");
}

}  // namespace

int main() { return run(); }
